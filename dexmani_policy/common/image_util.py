from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def rgb_preprocessing_kwargs(dataset_config):
    return {
        "resize_hw": dataset_config.get("rgb_preprocess_size"),
        "crop_hw": dataset_config.get("rgb_random_crop_size"),
    }


def resize_image_transform(input_hw, output_hw, *, device=None) -> torch.Tensor:
    """FP32 resize affine for integer pixel centers and align_corners=False."""
    import torch

    sy, sx = (dst / src for src, dst in zip(input_hw, output_hw))
    return torch.tensor(
        ((sx, 0, (sx - 1) / 2), (0, sy, (sy - 1) / 2), (0, 0, 1)),
        dtype=torch.float32,
        device=device,
    )


def preprocess_rgb(
    obs: dict[str, torch.Tensor],
    *,
    resize_hw: Sequence[int] | None = None,
    crop_hw: Sequence[int] | None = None,
    training: bool = False,
    color_augmentation: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Prepare one THWC window and keep its per-frame intrinsics in RGB pixel coordinates."""
    import torch
    import torch.nn.functional as F

    rgb = obs["rgb"].permute(0, 3, 1, 2)
    input_hw = rgb.shape[-2:]
    if resize_hw is not None and tuple(resize_hw) != input_hw:
        rgb = F.interpolate(rgb, size=tuple(resize_hw), mode="bilinear", align_corners=False, antialias=True)
    height, width = rgb.shape[-2:]
    top = left = 0
    if crop_hw is not None:
        crop_h, crop_w = crop_hw
        if not (0 < crop_h <= height and 0 < crop_w <= width):
            raise ValueError(f"RGB crop {tuple(crop_hw)} must fit within image {(height, width)}")
        if training:
            top = int(torch.randint(height - crop_h + 1, ()))
            left = int(torch.randint(width - crop_w + 1, ()))
        else:
            top = round((height - crop_h) / 2)
            left = round((width - crop_w) / 2)
        rgb = rgb[..., top:top + crop_h, left:left + crop_w]

    if training and color_augmentation is not None:
        rgb = color_augmentation(rgb)
    obs["rgb"] = rgb

    if "camera_intrinsic" in obs and (input_hw != (height, width) or top or left):
        intrinsic = obs["camera_intrinsic"].reshape(-1, 3, 3).float()
        affine = resize_image_transform(input_hw, (height, width), device=intrinsic.device)
        affine[0, 2] -= left
        affine[1, 2] -= top
        obs["camera_intrinsic"] = (affine @ intrinsic).flatten(1)
