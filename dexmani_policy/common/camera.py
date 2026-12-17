"""Calibrated RGB preprocessing and projection of 3D points onto image feature grids."""

from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F


def resize_affine_xy(input_hw, output_hw):
    """Scale and shift of integer pixel centers for align_corners=False."""
    sy, sx = (dst / src for src, dst in zip(input_hw, output_hw))
    return (sx, sy), ((sx - 1) / 2, (sy - 1) / 2)


def preprocess_rgb(
    obs: dict[str, torch.Tensor], *,
    resize_hw: Sequence[int] | None = None, resize_with_pad: bool = False,
    crop_hw: Sequence[int] | float | None = None,
    seeds: Sequence[int | None] | None = None,
    color_augmentation: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Resize BTHWC together. Training passes one augmentation seed per window."""
    if resize_with_pad and "camera_intrinsic" in obs:
        raise ValueError("Calibrated RGB requires rgb_resize_with_pad=false to preserve the camera frustum")

    rgb = obs["rgb"].movedim(-1, 2)
    batch, steps = rgb.shape[:2]
    input_hw = rgb.shape[-2:]
    if resize_hw is not None:
        height, width = resize_hw
        scaled_h, scaled_w = height, width
        if resize_with_pad:
            scale = min(height / input_hw[0], width / input_hw[1])
            scaled_h, scaled_w = round(input_hw[0] * scale), round(input_hw[1] * scale)
        if (scaled_h, scaled_w) != input_hw:
            rgb = F.interpolate(
                rgb.flatten(0, 1), size=(scaled_h, scaled_w), mode="bilinear", align_corners=False, antialias=True,
            ).unflatten(0, (batch, steps))
        dh, dw = height - scaled_h, width - scaled_w
        if dh or dw:
            pad_top, pad_left = dh // 2, dw // 2
            rgb = F.pad(rgb, (pad_left, dw - pad_left, pad_top, dh - pad_top))
    height, width = rgb.shape[-2:]
    # Ratios augment training only. Fixed pixel crops also center-crop at inference.
    if isinstance(crop_hw, (int, float)):
        if not 0 < crop_hw <= 1:
            raise ValueError("RGB crop ratio must be in (0, 1]")
        crop_hw = (int(height * crop_hw), int(width * crop_hw)) if seeds is not None else None
    if crop_hw is not None:
        crop_h, crop_w = crop_hw
        if not (0 < crop_h <= height and 0 < crop_w <= width):
            raise ValueError(f"RGB crop {tuple(crop_hw)} must fit within image {(height, width)}")

    offsets = []
    if seeds is None:
        if crop_hw is not None:
            top, left = round((height - crop_h) / 2), round((width - crop_w) / 2)
            offsets.append((left, top))
            rgb = rgb[..., top:top + crop_h, left:left + crop_w]
    elif crop_hw is not None or color_augmentation is not None:
        windows = []
        # Each history shares one crop and color transform. Restore the CPU RNG once per batch.
        with torch.random.fork_rng(devices=[], enabled=seeds[0] is not None):
            for window, seed in zip(rgb, seeds):
                if seed is not None:
                    torch.default_generator.manual_seed(seed)
                if crop_hw is not None:
                    top = int(torch.randint(height - crop_h + 1, ()))
                    left = int(torch.randint(width - crop_w + 1, ()))
                    offsets.append((left, top))
                    window = window[..., top:top + crop_h, left:left + crop_w]
                windows.append(color_augmentation(window) if color_augmentation is not None else window)
        rgb = torch.stack(windows)
    # Keep the HWC storage when no crop or augmentation materialized a new batch.
    # Pinning and device transfer can use this view without a full CPU transpose.
    obs["rgb"] = rgb

    if "camera_intrinsic" in obs and (input_hw != (height, width) or offsets):
        intrinsic = obs["camera_intrinsic"].unflatten(-1, (3, 3))
        (sx, sy), (dx, dy) = resize_affine_xy(input_hw, (height, width))
        affine = intrinsic.new_tensor(((sx, 0, dx), (0, sy, dy), (0, 0, 1))).repeat(batch, 1, 1)
        if offsets:
            affine[:, :2, 2] -= affine.new_tensor(offsets)
        with torch.autocast(device_type=intrinsic.device.type, enabled=False):
            obs["camera_intrinsic"] = (affine[:, None] @ intrinsic).flatten(-2)


@torch.no_grad()
def project_points_to_grid(
    points: torch.Tensor, intrinsics: torch.Tensor, extrinsics: torch.Tensor,
    input_hw: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map metric XYZ to grid_sample coordinates and mask points outside the camera frustum."""
    height, width = input_hw
    with torch.autocast(device_type=points.device.type, enabled=False):
        points = points.float()
        transform = extrinsics.float()
        camera_intrinsics = intrinsics.float()
        # Explicit FP32 products avoid TF32 rounding at image boundaries.
        camera = (points[:, :, None, :] * transform[..., None, :3, :3]).sum(-1)
        camera.add_(transform[..., None, :3, 3])

        homogeneous = (camera[..., None, :] * camera_intrinsics[..., None, :, :]).sum(-1)
        depth = camera[..., 2]
        denominator = homogeneous[..., 2:3]
        valid = (
            torch.isfinite(homogeneous).all(-1)
            & (depth > 1e-6)
            & (denominator[..., 0].abs() > 1e-6)
        )
        pixels = homogeneous[..., :2] / torch.where(valid[..., None], denominator, 1)
        # With align_corners=False, (u + 0.5) / width is invariant to resizing.
        # Test the original pixel bounds before rounding the normalized coordinates.
        u, v = pixels.unbind(-1)
        valid &= (u >= -0.5) & (u < width - 0.5) & (v >= -0.5) & (v < height - 0.5)
        grid = pixels.add_(0.5)
        grid[..., 0].mul_(2 / width)
        grid[..., 1].mul_(2 / height)
        # A valid pixel just inside the right edge can round to exactly +1.
        grid.sub_(1).clamp_(-1, 1 - torch.finfo(torch.float32).eps / 2)
        return torch.where(valid[..., None], grid, 0.0), valid
