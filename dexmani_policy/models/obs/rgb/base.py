"""Shared image preprocessing and fine-tuning for RGB backbones."""

from __future__ import annotations

from collections.abc import Sequence
from os.path import expanduser
from typing import Any, Literal

import torch
from torch import nn


def resolve_rgb_architecture(rgb: dict[str, Any], source: str | None) -> None:
    """Record the backbone architecture for checkpoint loading without the original weights."""
    if source is None and rgb["tune_mode"] != "full":
        raise ValueError("Frozen and LoRA backbones require initialization.rgb")
    if rgb["name"] == "dinov2":
        architecture = rgb.get("architecture", source)
        if architecture is None:
            raise ValueError("Set initialization.rgb or provide a DINOv2 architecture to train from scratch")
        if isinstance(architecture, str):
            from transformers import AutoConfig

            rgb["architecture"] = AutoConfig.from_pretrained(expanduser(architecture)).to_diff_dict()


class RGBEncoder(nn.Module):
    """Normalize uint8 images and preserve frozen backbone statistics during training."""

    backbone: nn.Module
    tune_mode: str
    out_dim: int

    def __init__(self, image_size: Sequence[int], image_mean: Sequence[float], image_std: Sequence[float]) -> None:
        super().__init__()
        self.image_size = tuple(image_size)
        mean = torch.tensor(image_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(image_std, dtype=torch.float32).view(3, 1, 1)
        if not (mean.isfinite() & std.isfinite() & (std > 0)).all():
            raise ValueError("Image statistics must be finite with positive standard deviations")
        self.register_buffer("image_mean", mean, persistent=False)
        self.register_buffer("image_std", std, persistent=False)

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


def build_rgb_encoder(name: Literal["resnet", "dinov2", "dinov3"], **config: Any) -> RGBEncoder:
    # The observation loader resizes uint8 frames before color augmentation.
    del config["interpolation"], config["antialias"]
    if name == "resnet":
        from .resnet import ResNetEncoder

        return ResNetEncoder(**config)
    from .vit import ViTEncoder

    return ViTEncoder(name, **config)
