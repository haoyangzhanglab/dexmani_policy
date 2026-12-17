"""Spatially aligned semantic point encoding and late joint-state conditioning."""

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.common.camera import project_points_to_grid
from dexmani_policy.models.layers import StateEncoder
from dexmani_policy.models.obs.pointcloud.transformer import PointPatchTokenizer, SpatialTransformer
from dexmani_policy.models.obs.rgb.base import build_rgb_encoder


class SemanticPointFusion(nn.Module):
    """Inject spatially sampled visual semantics without overwriting geometry."""

    def __init__(self, image_channels: int, geometry_channels: int):
        super().__init__()
        self.out_dim = geometry_channels
        self.rgb_norm = nn.LayerNorm(image_channels)
        self.semantic_projection = nn.Linear(image_channels, geometry_channels)
        self.semantic_gain = nn.Parameter(torch.full((geometry_channels,), 0.1))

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
        semantic = self.semantic_gain.to(semantic.dtype) * semantic
        # Mask after the projection so invalid points retain their geometry exactly.
        semantic = torch.where(valid.unsqueeze(-1), semantic, 0.0)
        return geometry_tokens + semantic.to(geometry_tokens.dtype)


class SemanticPointObsEncoder(nn.Module):
    """Return semantic point tokens and one robot state token per observation frame."""

    state_encoder_class: type[nn.Module] = StateEncoder

    def __init__(
        self, pc_dim: int, state_dim: int, n_obs_steps: int, *,
        patch: dict, spatial: dict, rgb: dict, state_key: str,
    ) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.state_key = state_key

        if rgb["name"] == "resnet":
            raise ValueError("Semantic point fusion needs image patches. Use vision=dinov2 or vision=dinov3.")
        self.patch_encoder = PointPatchTokenizer(input_channels=pc_dim, **patch)
        self.rgb_encoder = build_rgb_encoder(**rgb)
        height, width = self.rgb_encoder.image_size
        patch_size = self.rgb_encoder.patch_size
        if height % patch_size or width % patch_size:
            raise ValueError("RGB input height and width must be divisible by the encoder patch_size")
        self.patch_grid = (height // patch_size, width // patch_size)
        self.semantic_fusion = SemanticPointFusion(self.rgb_encoder.out_dim, self.patch_encoder.out_dim)
        self.spatial_encoder = SpatialTransformer(channels=self.semantic_fusion.out_dim, **spatial)
        self.out_dim = self.spatial_encoder.out_dim
        self.joint_encoder = self.state_encoder_class(state_dim, self.out_dim)
        self.token_type_embedding = nn.Parameter(torch.empty(1, 2, self.out_dim))
        nn.init.normal_(self.token_type_embedding, std=0.02)
        self.token_norm = nn.LayerNorm(self.out_dim)

    def encode_frames(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Keep [batch, history, tokens, channels] until the policy adds its frame context."""
        geometry, centers = self.patch_encoder(obs["point_cloud"])
        input_hw = obs["rgb"].shape[-2:]
        image_hw = self.rgb_encoder.image_size
        if input_hw != image_hw and self.rgb_encoder.interpolation not in ("bilinear", "bicubic"):
            raise ValueError("Semantic point alignment requires half-pixel resizing")
        grid_xy, valid = project_points_to_grid(
            centers,
            obs["camera_intrinsic"].unflatten(-1, (3, 3)),
            obs["camera_extrinsic"].unflatten(-1, (3, 4)),
            input_hw,
        )
        rgb_grid = self.rgb_encoder(obs["rgb"], return_patches=True).unflatten(1, self.patch_grid)
        fused_tokens = self.semantic_fusion(geometry, rgb_grid, grid_xy, valid)
        scene_tokens = self.spatial_encoder(fused_tokens, centers)
        state_token = self.joint_encoder(obs[self.state_key]).unsqueeze(1)
        scene_tokens = scene_tokens + self.token_type_embedding[:, :1].to(scene_tokens.dtype)
        state_token = state_token + self.token_type_embedding[:, 1:].to(state_token.dtype)
        obs_tokens = self.token_norm(torch.cat((scene_tokens, state_token), dim=1))
        return obs_tokens.unflatten(0, (-1, self.n_obs_steps))

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encode_frames(obs).flatten(1, 2)
