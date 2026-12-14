from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F


def resize_affine_xy(input_hw, output_hw):
    """Scale and shift of integer pixel centers for align_corners=False."""
    sy, sx = (dst / src for src, dst in zip(input_hw, output_hw))
    return (sx, sy), ((sx - 1) / 2, (sy - 1) / 2)


def preprocess_rgb(
    obs: dict[str, torch.Tensor],
    *,
    resize_hw: Sequence[int] | None = None,
    crop_hw: Sequence[int] | None = None,
    seeds: Sequence[int | None] | None = None,
    color_augmentation: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Resize BTHWC together. Training passes one augmentation seed per window."""
    rgb = obs["rgb"].movedim(-1, 2)
    batch, steps = rgb.shape[:2]
    input_hw = rgb.shape[-2:]
    if resize_hw is not None and tuple(resize_hw) != input_hw:
        rgb = F.interpolate(
            rgb.flatten(0, 1), size=tuple(resize_hw), mode="bilinear", align_corners=False, antialias=True,
        ).unflatten(0, (batch, steps))
    height, width = rgb.shape[-2:]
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
    obs["rgb"] = rgb.contiguous() if seeds is not None else rgb

    if "camera_intrinsic" in obs and (input_hw != (height, width) or offsets):
        intrinsic = obs["camera_intrinsic"].unflatten(-1, (3, 3))
        (sx, sy), (dx, dy) = resize_affine_xy(input_hw, (height, width))
        affine = intrinsic.new_tensor(((sx, 0, dx), (0, sy, dy), (0, 0, 1))).repeat(batch, 1, 1)
        if offsets:
            affine[:, :2, 2] -= affine.new_tensor(offsets)
        obs["camera_intrinsic"] = (affine[:, None] @ intrinsic).flatten(-2)
