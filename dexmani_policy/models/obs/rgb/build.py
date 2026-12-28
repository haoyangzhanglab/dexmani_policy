"""Resolve pretrained RGB architectures and build image encoders."""

from collections.abc import Sequence
from os.path import expanduser
from typing import Any, Literal

from dexmani_policy.models.obs.rgb.base import RGBEncoder


def resolve_rgb_architecture(rgb: dict[str, Any], source: str | None) -> None:
    """Record the backbone architecture for checkpoint loading without the original weights."""
    if source is None and rgb["tune_mode"] != "full":
        raise ValueError("Frozen and LoRA backbones require initialization.rgb")

    if rgb["name"] == "dinov2" and rgb["architecture"] is None:
        if source is None:
            raise ValueError("Set initialization.rgb or provide a DINOv2 architecture to train from scratch")

        from transformers import AutoConfig

        rgb["architecture"] = AutoConfig.from_pretrained(expanduser(source)).to_diff_dict()


def build_rgb_encoder(
    name: Literal["resnet", "dinov2", "dinov3"], architecture: dict[str, Any], image_size: Sequence[int], **config: Any
) -> RGBEncoder:
    # The observation loader resizes uint8 frames before color augmentation.
    del config["interpolation"], config["antialias"]

    if name == "resnet":
        from dexmani_policy.models.obs.rgb.resnet import ResNetEncoder

        return ResNetEncoder(**architecture, **config)

    from dexmani_policy.models.obs.rgb.vit import ViTEncoder

    return ViTEncoder(name, architecture=architecture, image_size=image_size, **config)
