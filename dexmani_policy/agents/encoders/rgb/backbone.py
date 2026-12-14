"""RGB fine-tuning modes and image preprocessing."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

IMAGE_DEFAULTS = {
    "image_size": (224, 224),
    "image_mean": (0.485, 0.456, 0.406),
    "image_std": (0.229, 0.224, 0.225),
    "interpolation": "bilinear",
}


def resolve_rgb_config(name, config, source):
    """Resolve the architecture and input transform once, before saving the training recipe."""
    config = dict(config or {})
    if name in ("dino", "siglip") and config.get("architecture") is None:
        if source is None:
            raise ValueError("Fresh HF RGB requires initialization.rgb or an explicit architecture")
        from transformers import AutoConfig, SiglipVisionConfig

        config_class = SiglipVisionConfig if name == "siglip" else AutoConfig
        config["architecture"] = config_class.from_pretrained(source).to_diff_dict()
    if name == "dinov3":
        config["architecture"] = {
            "model_name": "vit_small_patch16_dinov3", **(config.get("architecture") or {}),
        }
    if name in ("dinov3", "siglip") and config.get("image_size") is None:
        architecture = config.get("architecture") or {}
        size_key = "img_size" if name == "dinov3" else "image_size"
        config["image_size"] = architecture.get(size_key)
    preset = (
        dict(IMAGE_DEFAULTS, image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5))
        if name == "siglip" else IMAGE_DEFAULTS
    )
    for key, default in preset.items():
        if config.get(key) is None:
            config[key] = list(default) if isinstance(default, tuple) else default
    size = config["image_size"]
    height, width = (size, size) if isinstance(size, int) else size
    config["image_size"] = [int(height), int(width)]
    config["interpolation"] = config["interpolation"].lower()
    return config


class RGBEncoder(nn.Module):
    """A frozen backbone stays in evaluation mode while its projection is trained."""

    backbone: nn.Module

    def set_tune_mode(self, tune_mode: str):
        trainable = {"freeze": False, "full": True}[tune_mode]
        self.tune_mode = tune_mode
        self.backbone.requires_grad_(trainable).train(trainable)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.tune_mode == "freeze":
            self.backbone.eval()
        return self


class RGBPreprocessor(nn.Module):
    """Convert CHW uint8 or float32 [0,1] RGB batches, then resize and normalize."""

    def __init__(
        self, *, image_size: Sequence[int],
        image_mean: Sequence[float], image_std: Sequence[float],
        interpolation: str,
    ):
        super().__init__()
        self.image_size = tuple(image_size)
        mean = torch.tensor(image_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(image_std, dtype=torch.float32).view(3, 1, 1)
        if not (mean.isfinite() & std.isfinite() & (std > 0)).all():
            raise ValueError("Image statistics must be finite with positive standard deviations")
        self.register_buffer("image_mean", mean, persistent=False)
        self.register_buffer("image_std", std, persistent=False)
        self.interpolation = interpolation

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.dtype == torch.uint8:
            images = images.to(torch.float32).div_(255.0)
        if self.image_size != images.shape[-2:]:
            images = F.interpolate(images, size=self.image_size, mode=self.interpolation)
        return images.sub(self.image_mean).div_(self.image_std)
