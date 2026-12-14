"""RGB-aligned scene encoding and late joint-state conditioning."""

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.agents.layers import StateEncoder
from dexmani_policy.common.camera import project_points_to_grid

from .pointcloud.transformer import PointPatchEncoder, SpatialTransformer, split_point_config
from .rgb import build_rgb_encoder


class RGBPointFusion(nn.Module):
    out_dim = 192

    def __init__(self, image_channels: int, geometry_channels: int):
        super().__init__()
        self.rgb_norm = nn.LayerNorm(image_channels)
        self.semantic_projection = nn.Linear(image_channels, geometry_channels)
        self.geometry_norm = nn.LayerNorm(geometry_channels)
        self.fusion_projection = nn.Linear(2 * geometry_channels, self.out_dim)

    def forward(
        self, geometry_tokens: torch.Tensor, rgb_grid: torch.Tensor,
        grid_xy: torch.Tensor, valid: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device_type=rgb_grid.device.type, enabled=False):
            sampled = F.grid_sample(
                rgb_grid.permute(0, 3, 1, 2).float(), grid_xy.unsqueeze(2),
                mode="bilinear", padding_mode="border", align_corners=False,
            ).squeeze(-1).transpose(1, 2)
        semantic = self.semantic_projection(self.rgb_norm(sampled))
        # Mask after the projection so its bias cannot fill unsupported patches.
        semantic = torch.where(valid.unsqueeze(-1), semantic, 0.0)
        geometry = self.geometry_norm(geometry_tokens)
        return self.fusion_projection(torch.cat((geometry, semantic.to(geometry.dtype)), dim=-1))


class RGBPointEncoder(nn.Module):
    state_encoder_class: type[nn.Module] = StateEncoder

    def __init__(
        self, pc_dim: int, state_dim: int, num_points: int, n_obs_steps: int,
        pc_encoder_config: dict, fps_random_start: bool, *,
        rgb_backbone_config: dict, rgb_backbone_name: str, state_key: str,
    ) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key

        patch_config, spatial_config = split_point_config(pc_encoder_config)
        self.patch_encoder = PointPatchEncoder(
            input_channels=pc_dim, fps_random_start=fps_random_start, num_points=num_points, **patch_config,
        )
        self.rgb_encoder, self.image_processor = build_rgb_encoder(
            rgb_backbone_name, rgb_backbone_config,
        )
        height, width = self.image_processor.image_size
        patch_size = self.rgb_encoder.patch_size
        if height % patch_size or width % patch_size:
            raise ValueError("RGB input height and width must be divisible by the encoder patch_size")
        self.patch_grid = (height // patch_size, width // patch_size)
        self.rgb_fusion = RGBPointFusion(self.rgb_encoder.out_dim, self.patch_encoder.out_dim)
        self.spatial_encoder = SpatialTransformer(
            channels=self.rgb_fusion.out_dim, **spatial_config,
        )
        self.out_dim = self.spatial_encoder.out_dim
        self.joint_encoder = self.state_encoder_class(state_dim, self.out_dim)
        self.token_type_embedding = nn.Parameter(torch.empty(1, 2, self.out_dim))
        nn.init.normal_(self.token_type_embedding, std=0.02)
        self.token_norm = nn.LayerNorm(self.out_dim)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        geometry, centers = self.patch_encoder(obs["point_cloud"])
        input_hw = obs["rgb"].shape[-2:]
        resizing = input_hw != self.image_processor.image_size
        if resizing and self.image_processor.interpolation not in ("bilinear", "bicubic"):
            raise ValueError("RGB-point alignment requires half-pixel resizing")
        rgb = self.image_processor(obs["rgb"])
        grid_xy, valid = project_points_to_grid(
            centers,
            obs["camera_intrinsic"].unflatten(-1, (3, 3)),
            obs["camera_extrinsic"].unflatten(-1, (3, 4)),
            input_hw,
            self.image_processor.image_size,
        )
        rgb_grid = self.rgb_encoder(rgb, return_patches=True).unflatten(1, self.patch_grid)
        tokens = self.rgb_fusion(geometry, rgb_grid, grid_xy, valid)
        spatial = self.spatial_encoder(tokens, centers)
        joint = self.joint_encoder(obs[self.state_key]).unsqueeze(1)
        spatial = spatial + self.token_type_embedding[:, :1].to(spatial.dtype)
        joint = joint + self.token_type_embedding[:, 1:].to(joint.dtype)
        frames = self.token_norm(torch.cat((spatial, joint), dim=1))
        return frames.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)
