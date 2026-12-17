"""Shared image preprocessing and fine-tuning for RGB backbones."""

import torch
import torch.nn.functional as F
from torch import nn


def resolve_rgb_architecture(rgb, source):
    """Record the backbone architecture for checkpoint loading without the original weights."""
    if source is None and rgb["tune_mode"] != "full":
        raise ValueError("Frozen and LoRA backbones require initialization.rgb")
    if rgb["name"] == "dinov2" and "architecture" not in rgb:
        from transformers import AutoConfig

        rgb["architecture"] = AutoConfig.from_pretrained(source).to_diff_dict()


class RGBEncoder(nn.Module):
    backbone: nn.Module
    tune_mode: str

    def __init__(self, image_size, image_mean, image_std, interpolation):
        super().__init__()
        self.image_size = tuple(image_size)
        self.interpolation = interpolation
        mean = torch.tensor(image_mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(image_std, dtype=torch.float32).view(3, 1, 1)
        if not (mean.isfinite() & std.isfinite() & (std > 0)).all():
            raise ValueError("Image statistics must be finite with positive standard deviations")
        self.register_buffer("image_mean", mean, persistent=False)
        self.register_buffer("image_std", std, persistent=False)

    def preprocess(self, images: torch.Tensor) -> torch.Tensor:
        """Convert CHW uint8 or float32 [0, 1] images to normalized backbone inputs."""
        resize = images.shape[-2:] != self.image_size
        if images.dtype == torch.uint8:
            images = images.float().div_(255.0)
        elif not resize:
            # Only this path still aliases the caller's input.
            return images.sub(self.image_mean).div_(self.image_std)
        if resize:
            images = F.interpolate(images, size=self.image_size, mode=self.interpolation)
        return images.sub_(self.image_mean).div_(self.image_std)

    def set_tune_mode(self, tune_mode: str):
        trainable = {"freeze": False, "full": True}[tune_mode]
        self.tune_mode = tune_mode
        self.backbone.requires_grad_(trainable).train(trainable)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.tune_mode == "freeze":
            self.backbone.eval()
        return self


def build_rgb_encoder(name, **config):
    if name == "resnet":
        from .resnet import ResNetEncoder

        return ResNetEncoder(**config)

    from .vit import ViTEncoder

    return ViTEncoder(name, **config)
