"""Train observation and action representations and initialize policies from their weights."""

from typing import Any


def pretraining_config(cfg: dict[str, Any], **settings: Any) -> dict[str, Any]:
    """Carry the upstream objective and training budget alongside a pretrained component."""
    return {
        "training": cfg["training"],
        "optimizer": cfg["optimizer"],
        "batch_size": cfg["dataloader"]["batch_size"],
        **settings,
    }
