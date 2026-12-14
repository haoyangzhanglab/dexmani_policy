"""RGB backbones and their input transforms."""

from .backbone import IMAGE_DEFAULTS, RGBPreprocessor


def build_rgb_encoder(name: str, config: dict):
    """Build from the resolved training or checkpoint configuration."""
    encoder_config = dict(config)
    processor = RGBPreprocessor(**{key: encoder_config.pop(key) for key in IMAGE_DEFAULTS})

    if name == "resnet":
        from .resnet import ResNetEncoder

        return ResNetEncoder(**encoder_config), processor

    from .vit import ViTEncoder

    return ViTEncoder(name, **encoder_config), processor
