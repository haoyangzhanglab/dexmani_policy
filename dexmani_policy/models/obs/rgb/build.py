"""Resolve and build the RGB backbone selected by a vision recipe."""

from collections.abc import Sequence
from os.path import expanduser
from typing import Any, Literal

from .base import RGBEncoder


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


def build_rgb_encoder(
    name: Literal["resnet", "dinov2", "dinov3"], image_size: Sequence[int], **config: Any
) -> RGBEncoder:
    # The observation loader resizes uint8 frames before color augmentation.
    del config["interpolation"], config["antialias"]
    if name == "resnet":
        from .resnet import ResNetEncoder

        return ResNetEncoder(**config)
    from .vit import ViTEncoder

    return ViTEncoder(name, image_size=image_size, **config)
