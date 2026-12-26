"""Shared image preprocessing and fine-tuning for RGB backbones."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class RGBEncoder(nn.Module):
    """Normalize uint8 images and preserve frozen backbone statistics during training."""

    backbone: nn.Module
    tune_mode: str
    out_dim: int

    def __init__(self, image_mean: Sequence[float], image_std: Sequence[float]) -> None:
        super().__init__()
        mean = torch.tensor(image_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(image_std, dtype=torch.float32).view(3, 1, 1)
        if not (mean.isfinite() & std.isfinite() & (std > 0)).all():
            raise ValueError("Image statistics must be finite with positive standard deviations")
        self.register_buffer("image_mean", mean, persistent=False)
        self.register_buffer("image_std", std, persistent=False)

    def prepare_for_inference(self) -> None:
        """Merge a trained adapter once, after restoring all weights in FP32."""
        if self.tune_mode == "lora":
            self.backbone = self.backbone.merge_and_unload(safe_merge=True)

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        if images.dtype != torch.uint8:
            raise ValueError("RGB inputs must be uint8 before scaling")
        return images.float().div_(255).sub_(self.image_mean).div_(self.image_std)

    def set_tune_mode(self, tune_mode: str) -> None:
        trainable = {"freeze": False, "full": True}[tune_mode]
        self.tune_mode = tune_mode
        self.backbone.requires_grad_(trainable).train(trainable)

    def train(self, mode: bool = True) -> RGBEncoder:
        super().train(mode)
        if self.tune_mode == "freeze":
            self.backbone.eval()
        return self
