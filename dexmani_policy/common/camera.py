"""Full-frame RGB resizing and projection of 3D points onto image feature grids."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def prepare_rgb(frames: torch.Tensor, resize: dict | None, color_aug, seeds) -> torch.Tensor:
    """Convert BTHWC to BTCHW and keep padding out of the color statistics."""
    rgb = frames.movedim(-1, 2)
    dh = dw = 0
    if resize is not None:
        height, width = resize["image_size"]
        h, w = rgb.shape[-2:]
        scale = min(height / h, width / w)
        size = max(1, round(h * scale)), max(1, round(w * scale))
        if size != (h, w):
            rgb = F.interpolate(
                rgb.flatten(0, 1), size=size, mode=resize["interpolation"],
                align_corners=False, antialias=resize["antialias"],
            ).unflatten(0, rgb.shape[:2])
        dh, dw = height - size[0], width - size[1]
    if color_aug is not None and seeds is not None:
        color_aug(rgb, seeds)
    if dh or dw:
        top, left = dh // 2, dw // 2
        rgb = F.pad(rgb, (left, dw - left, top, dh - top))
    return rgb


@torch.no_grad()
def project_points_to_grid(
    points: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor,
    input_hw: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project XYZ to grid_sample coordinates and return the camera frustum mask."""
    height, width = input_hw
    with torch.autocast(device_type=points.device.type, enabled=False):
        points = points.float()
        transform = extrinsics.float()
        # Explicit FP32 products avoid TF32 rounding at image boundaries.
        camera = (points[:, :, None, :] * transform[..., None, :3, :3]).sum(-1)
        camera.add_(transform[..., None, :3, 3])

        # The last row of K is [0, 0, 1], so the denominator is camera depth.
        depth = camera[..., 2]
        pixels = (camera[..., None, :] * intrinsics.float()[..., None, :2, :]).sum(-1)
        pixels.div_(depth.clamp_min(1e-6).unsqueeze(-1))
        u, v = pixels.unbind(-1)
        valid = (depth > 1e-6) & (u >= -0.5) & (u < width - 0.5) & (v >= -0.5) & (v < height - 0.5)

        # With align_corners=False, (u + 0.5) / width is invariant to resizing.
        grid = pixels.add_(0.5)
        grid[..., 0].mul_(2 / width)
        grid[..., 1].mul_(2 / height)
        return torch.where(valid[..., None], grid.sub_(1), 0.0), valid
