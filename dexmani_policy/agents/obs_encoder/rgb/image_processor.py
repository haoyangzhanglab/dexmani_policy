from collections.abc import Sequence

import torch
import torch.nn.functional as F


class ImageProcessor(torch.nn.Module):
    """Convert CHW uint8 or float32 [0,1] RGB batches, then resize and normalize."""

    def __init__(
        self,
        *,
        image_size: Sequence[int],
        image_mean: Sequence[float],
        image_std: Sequence[float],
        interpolation: str,
    ):
        super().__init__()
        self.image_size = tuple(image_size)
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

        if interpolation not in ("nearest", "bilinear", "bicubic"):
            raise ValueError(f"Unsupported interpolation: {interpolation}")
        self.interpolation = interpolation

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.dtype == torch.uint8:
            images = images.to(torch.float32).div_(255.0)
        if self.image_size != images.shape[-2:]:
            images = F.interpolate(
                images,
                size=self.image_size,
                mode=self.interpolation,
            )
        return images.sub(self.image_mean[:, None, None]).div_(self.image_std[:, None, None])
