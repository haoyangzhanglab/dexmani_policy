from __future__ import annotations

from typing import TYPE_CHECKING, Literal, overload

from .image_processor import ImageProcessor

if TYPE_CHECKING:
    from .resnet import ResNetEncoder
    from .vit import ViTEncoder


IMAGE_DEFAULTS = {
    "image_size": (224, 224),
    "image_mean": (0.485, 0.456, 0.406),
    "image_std": (0.229, 0.224, 0.225),
    "interpolation": "bilinear",
}


def resolve_rgb_config(name: str, config: dict | None = None) -> dict:
    config = dict(config or {})
    if name != "resnet" and config.get("spatial_softmax_keypoints") is None:
        config.pop("spatial_softmax_keypoints", None)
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
            config[key] = default
    size = config["image_size"]
    config["image_size"] = (size, size) if isinstance(size, int) else tuple(size)
    config["interpolation"] = config["interpolation"].lower()
    return config


@overload
def build_rgb_encoder(
    name: Literal["resnet"], config: dict | None = None,
) -> tuple[ResNetEncoder, ImageProcessor]: ...


@overload
def build_rgb_encoder(
    name: Literal["dino", "dinov3", "siglip"], config: dict | None = None,
) -> tuple[ViTEncoder, ImageProcessor]: ...


def build_rgb_encoder(
    name: Literal["resnet", "dino", "dinov3", "siglip"], config: dict | None = None
) -> tuple[ResNetEncoder | ViTEncoder, ImageProcessor]:
    encoder_config = resolve_rgb_config(name, config)
    processor = ImageProcessor(**{key: encoder_config.pop(key) for key in IMAGE_DEFAULTS})

    if name == "resnet":
        from .resnet import ResNetEncoder

        return ResNetEncoder(**encoder_config), processor

    from .vit import ViTEncoder

    return ViTEncoder(name, **encoder_config), processor
