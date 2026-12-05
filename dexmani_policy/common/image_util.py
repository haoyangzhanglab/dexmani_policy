from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch


def rgb_preprocessing_kwargs(dataset_config):
    return {
        "resize_hw": dataset_config.get("rgb_preprocess_size"),
        "center_crop_hw": dataset_config.get("rgb_random_crop_size"),
        "float_spatial_before_uint8": dataset_config.get("rgb_color_aug") is not None,
    }


def validate_rgb_preprocessing(resize_hw, crop_hw, color_augmentation=None):
    if resize_hw is None and (crop_hw is not None or color_augmentation is not None):
        raise ValueError("RGB crop and color augmentation require rgb_preprocess_size")
    if crop_hw is not None:
        crop_h, crop_w = crop_hw
        resize_h, resize_w = resize_hw
        if not (0 < crop_h <= resize_h and 0 < crop_w <= resize_w):
            raise ValueError("RGB crop must fit within the resize dimensions")


def resize_image_transform(input_hw, output_hw, *, device=None) -> torch.Tensor:
    """FP32 resize affine for integer pixel centers and align_corners=False."""
    import torch

    sy, sx = (dst / src for src, dst in zip(input_hw, output_hw))
    return torch.tensor(
        ((sx, 0, (sx - 1) / 2), (0, sy, (sy - 1) / 2), (0, 0, 1)),
        dtype=torch.float32,
        device=device,
    )


def _resize_rgb(frames: torch.Tensor, resize_hw: tuple[int, int] | None, *, use_float: bool) -> torch.Tensor:
    import torch

    value = frames.permute(0, 3, 1, 2)
    if use_float:
        value = value.to(dtype=torch.float32, memory_format=torch.contiguous_format).div_(255.0)
    if resize_hw is not None:
        from torchvision.transforms.functional import resize

        value = resize(value.contiguous(), list(resize_hw), antialias=True)
    return value


def _convert_rgb_output(value: torch.Tensor) -> torch.Tensor:
    """Finalize CPU quantization; floating-point spatial paths are already scaled to [0,1]."""
    import torch

    if value.dtype.is_floating_point:
        # Grayscale may broadcast one channel across RGB; quantize into owned storage.
        value = value.clamp(0, 1).mul_(255).round_()
        return value.to(dtype=torch.uint8, memory_format=torch.contiguous_format)
    return value.contiguous()


def preprocess_rgb_train(
    rgb: np.ndarray | torch.Tensor,
    *,
    resize_hw: tuple[int, int],
    random_crop_hw: tuple[int, int] | None,
    color_augmentation: Callable | None = None,
) -> torch.Tensor:
    import torch

    value = _resize_rgb(torch.as_tensor(rgb), resize_hw, use_float=color_augmentation is not None)

    if random_crop_hw is not None:
        # Share crop coordinates across the observation window.
        height, width = random_crop_hw
        top = torch.randint(0, value.shape[-2] - height + 1, (1,)).item()
        left = torch.randint(0, value.shape[-1] - width + 1, (1,)).item()
        value = value[..., top:top + height, left:left + width]
    if color_augmentation is not None:
        value = color_augmentation(value)
    return _convert_rgb_output(value)


def preprocess_rgb_eval(
    rgb: np.ndarray | torch.Tensor,
    *,
    resize_hw: tuple[int, int] | None,
    center_crop_hw: tuple[int, int] | None,
    float_spatial_before_uint8: bool = False,
) -> torch.Tensor:
    import torch

    value = torch.as_tensor(rgb)
    leading_shape = value.shape[:-3]
    value = _resize_rgb(value.reshape(-1, *value.shape[-3:]), resize_hw, use_float=float_spatial_before_uint8)
    if center_crop_hw is not None:
        from torchvision.transforms.functional import center_crop

        value = center_crop(value, list(center_crop_hw))
    value = _convert_rgb_output(value)
    return value.reshape(*leading_shape, *value.shape[-3:])
