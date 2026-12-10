from collections.abc import Sequence
from typing import Literal, overload

import torch
import torch.nn.functional as F

from dexmani_policy.common.image_util import resize_image_transform


class ImageProcessor(torch.nn.Module):
    """Convert CHW uint8 or float32 [0,1] RGB batches, then resize and normalize."""

    def __init__(
        self,
        *,
        image_size: int | Sequence[int],
        image_mean: Sequence[float],
        image_std: Sequence[float],
        interpolation: str,
    ):
        super().__init__()
        height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
        self.image_size = (int(height), int(width))
        self.register_buffer("image_mean", torch.tensor(image_mean, dtype=torch.float32), persistent=False)
        self.register_buffer("image_std", torch.tensor(image_std, dtype=torch.float32), persistent=False)
        for name, value in (
            ("image_mean", self.image_mean),
            ("image_std", self.image_std),
        ):
            if value.shape != (3,) or not torch.isfinite(value).all():
                raise ValueError(f"{name} requires three finite values")
        if (self.image_std <= 0).any():
            raise ValueError("image_std must be positive")

        self.interpolation = interpolation.lower()
        if self.interpolation not in ("nearest", "bilinear", "bicubic"):
            raise ValueError(f"Unsupported interpolation: {interpolation}")

    @overload
    def process_images(
        self, images: torch.Tensor, *, return_transform: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def process_images(
        self, images: torch.Tensor, *, return_transform: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def process_images(
        self,
        images: torch.Tensor,
        *,
        return_transform: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Consume [BT,3,H,W]; transforms use half-pixel resizing."""
        if images.dtype == torch.uint8:
            images = images.to(torch.float32).div_(255.0)
        if return_transform:
            if self.interpolation == "nearest" and self.image_size != images.shape[-2:]:
                raise ValueError("tracked nearest resize does not use the half-pixel convention")
            transform = resize_image_transform(images.shape[-2:], self.image_size, device=images.device)
            transform = torch.broadcast_to(transform, (images.shape[0], 3, 3))

        if self.image_size != images.shape[-2:]:
            images = F.interpolate(
                images,
                size=self.image_size,
                mode=self.interpolation,
                align_corners=None if self.interpolation == "nearest" else False,
            )
        images = images.sub(self.image_mean.view(1, 3, 1, 1)).div_(self.image_std.view(1, 3, 1, 1))
        if return_transform:
            return images, transform
        return images
