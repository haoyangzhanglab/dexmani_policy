"""Sample image features at projected patch centers and fuse them with geometry."""

import torch
import torch.nn.functional as F
from torch import nn


class RGBPatchFusion(nn.Module):
    out_dim = 192

    def __init__(self, image_channels: int, geometry_channels: int):
        super().__init__()
        self.rgb_norm = nn.LayerNorm(image_channels)
        self.semantic_projection = nn.Linear(image_channels, geometry_channels)
        self.geometry_norm = nn.LayerNorm(geometry_channels)
        self.fusion_projection = nn.Linear(2 * geometry_channels, self.out_dim)

    def forward(
        self,
        geometry_tokens: torch.Tensor,
        rgb_grid: torch.Tensor,
        grid_xy: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device_type=rgb_grid.device.type, enabled=False):
            sampled = F.grid_sample(
                rgb_grid.permute(0, 3, 1, 2).float(), grid_xy.unsqueeze(2),
                mode="bilinear", padding_mode="border", align_corners=False,
            ).squeeze(-1).transpose(1, 2)
        semantic = self.semantic_projection(
            self.rgb_norm(sampled.to(self.rgb_norm.weight.dtype)),
        )
        # Mask after the projection so its bias cannot fill unsupported patches.
        semantic = torch.where(valid.unsqueeze(-1), semantic, 0.0)
        geometry = self.geometry_norm(geometry_tokens)
        return self.fusion_projection(torch.cat((geometry, semantic.to(geometry.dtype)), dim=-1))
