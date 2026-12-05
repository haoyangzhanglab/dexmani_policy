"""Project RGB features onto point patches and fuse them with geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch import nn

from .camera_projection import ImageProjection, project_to_image
from .ops import index_points

if TYPE_CHECKING:
    from ..rgb.image_processor import ImageProcessor
    from ..rgb.vit import ViTEncoder


def project_rgb_patches(
    obs: dict[str, torch.Tensor], points: torch.Tensor, patches: dict[str, torch.Tensor],
    *, image_processor: ImageProcessor, rgb_encoder: ViTEncoder,
    sampling: Literal["center", "group_mean"],
) -> tuple[torch.Tensor, ImageProjection]:
    """Build the RGB feature grid and its projection for point-patch sampling."""
    rgb, image_transform = image_processor.process_images(obs["rgb"], return_transform=True)
    height, width = rgb.shape[-2:]
    patch_size = rgb_encoder.patch_size
    # Sampling coordinates assume the patch grid covers the whole processed image.
    if height % patch_size or width % patch_size:
        raise ValueError("RGB input height and width must be divisible by the encoder patch_size")
    patch_grid = (height // patch_size, width // patch_size)
    intrinsics = obs["camera_intrinsic"]
    extrinsics = obs["camera_extrinsic"]
    projection = project_to_image(
        points=points[..., :3] if sampling == "group_mean" else patches["xyz"],
        intrinsics=intrinsics.unflatten(-1, (3, 3)) if intrinsics.ndim == 2 else intrinsics,
        extrinsics=extrinsics.unflatten(-1, (3, 4)) if extrinsics.ndim == 2 else extrinsics,
        image_transform=image_transform,
        image_hw=(height, width),
    )
    image_grid = rgb_encoder(rgb)["patch_tokens"].unflatten(1, patch_grid)
    if sampling == "group_mean":
        # Overlapping neighborhoods share projected points, including their validity.
        neighbors = patches["neighbor_idx"]
        return image_grid, ImageProjection(
            index_points(projection.grid_xy, neighbors), index_points(projection.valid, neighbors),
        )
    return image_grid, ImageProjection(projection.grid_xy.unsqueeze(2), projection.valid.unsqueeze(2))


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
        projection: ImageProjection,
    ) -> torch.Tensor:
        grid, valid = projection
        with torch.autocast(device_type=rgb_grid.device.type, enabled=False):
            rgb_input = rgb_grid.permute(0, 3, 1, 2).float()
            if valid.shape[2] == 1:
                sampled = F.grid_sample(
                    rgb_input, grid,
                    mode="bilinear", padding_mode="border", align_corners=False,
                ).squeeze(-1).transpose(1, 2)
                group_valid = valid.squeeze(2)
            else:
                counts = valid.sum(dim=2)
                group_valid = counts > 0
                sampled_groups = []
                # Bound temporary FP32 samples while retaining every KNN neighbor.
                for start in range(0, grid.shape[1], 8):
                    neighbor_valid = valid[:, start : start + 8]
                    sampled = F.grid_sample(
                        rgb_input, grid[:, start : start + 8],
                        mode="bilinear", padding_mode="border", align_corners=False,
                    ).permute(0, 2, 3, 1)
                    sampled = torch.where(neighbor_valid.unsqueeze(-1), sampled, 0.0).sum(dim=2)
                    sampled_groups.append(sampled)
                sampled = torch.cat(sampled_groups, dim=1).div_(counts.clamp_min(1).unsqueeze(-1))
        semantic = self.semantic_projection(
            self.rgb_norm(sampled.to(self.rgb_norm.weight.dtype)),
        )
        # Mask after the projection so its bias cannot fill unsupported patches.
        semantic = torch.where(group_valid.unsqueeze(-1), semantic, 0.0)
        geometry = self.geometry_norm(geometry_tokens)
        return self.fusion_projection(torch.cat((geometry, semantic.to(geometry.dtype)), dim=-1))
