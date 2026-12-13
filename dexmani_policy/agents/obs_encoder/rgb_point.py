"""RGB-aligned scene encoding and late joint-state conditioning."""

from __future__ import annotations

import torch
from torch import nn

from .pointcloud.camera_projection import project_to_image
from .pointcloud.point_transformer import (
    LocalPatchEncoder,
    SpatialContextEncoder,
    split_point_config,
)
from .pointcloud.rgb_patch_fusion import RGBPatchFusion
from .proprio import StateEncoder
from .rgb.build import build_rgb_encoder


class RGBPointObservationEncoder(nn.Module):
    state_encoder_cls: type[nn.Module] = StateEncoder

    def __init__(
        self,
        pc_dim: int,
        state_dim: int,
        num_points: int,
        n_obs_steps: int,
        pc_encoder_config: dict,
        fps_random_start: bool,
        *,
        rgb_backbone_config: dict,
        rgb_backbone_name: str,
        state_key: str,
    ) -> None:
        super().__init__()
        if rgb_backbone_name not in ("dino", "dinov3", "siglip"):
            raise ValueError("rgb_backbone_name must be 'dino', 'dinov3' or 'siglip'")
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key

        patch_config, spatial_config = split_point_config(pc_encoder_config)
        self.patch_encoder = LocalPatchEncoder(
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
        self.rgb_fusion = RGBPatchFusion(self.rgb_encoder.out_dim, self.patch_encoder.out_dim)
        self.spatial_encoder = SpatialContextEncoder(
            channels=self.rgb_fusion.out_dim, **spatial_config,
        )
        self.out_dim = self.spatial_encoder.out_dim
        self.joint_encoder = self.state_encoder_cls(state_dim, self.out_dim)
        self.token_type_embedding = nn.Parameter(torch.empty(1, 2, self.out_dim))
        nn.init.normal_(self.token_type_embedding, std=0.02)
        self.token_norm = nn.LayerNorm(self.out_dim)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        geometry, centers = self.patch_encoder(obs["point_cloud"])
        input_hw = obs["rgb"].shape[-2:]
        if self.image_processor.interpolation == "nearest" and input_hw != self.image_processor.image_size:
            raise ValueError("RGB-point alignment requires half-pixel resizing")
        rgb = self.image_processor(obs["rgb"])
        grid_xy, valid = project_to_image(
            centers,
            obs["camera_intrinsic"].unflatten(-1, (3, 3)),
            obs["camera_extrinsic"].unflatten(-1, (3, 4)),
            input_hw, rgb.shape[-2:],
        )
        rgb_grid = self.rgb_encoder(rgb, return_patches=True).unflatten(1, self.patch_grid)
        tokens = self.rgb_fusion(geometry, rgb_grid, grid_xy, valid)
        spatial = self.spatial_encoder(tokens, centers)
        joint = self.joint_encoder(obs[self.state_key]).unsqueeze(1)
        spatial = spatial + self.token_type_embedding[:, :1].to(spatial.dtype)
        joint = joint + self.token_type_embedding[:, 1:].to(joint.dtype)
        frames = self.token_norm(torch.cat((spatial, joint), dim=1))
        return frames.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)
