from .image_processor import ImageProcessor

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
        config["architecture"] = config_class.from_pretrained(source).to_dict()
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
    height, width = (size, size) if isinstance(size, int) else size
    config["image_size"] = (int(height), int(width))
    config["interpolation"] = config["interpolation"].lower()
    return config


def build_rgb_encoder(name: str, config: dict):
    """Build from the resolved training or checkpoint configuration."""
    encoder_config = dict(config)
    processor = ImageProcessor(**{key: encoder_config.pop(key) for key in IMAGE_DEFAULTS})

    if name == "resnet":
        from .resnet import ResNetEncoder

        return ResNetEncoder(**encoder_config), processor

    from .vit import ViTEncoder

    return ViTEncoder(name, **encoder_config), processor
