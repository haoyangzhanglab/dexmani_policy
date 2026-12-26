"""Initialize a new policy from training demonstrations and optional pretrained components."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from dexmani_policy.policies.build import build_policy

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


def initialize_policy(
    cfg: dict[str, Any], dataset: DemoDataset, *, inherited: Mapping[str, Mapping[str, torch.Tensor]] | None = None
) -> torch.nn.Module:
    """Fit new fields on the training split, preserving the coordinates of any prior."""
    source = None
    if "rgb" in dataset.sensor_modalities:
        from dexmani_policy.models.obs.rgb.build import resolve_rgb_architecture

        source = cfg["initialization"]["rgb"]
        resolve_rgb_architecture(cfg["policy"]["encoder"]["rgb"], source)

    model = build_policy(cfg)
    if source is not None:
        model.obs_encoder.rgb_encoder.load_pretrained(source)
    dataset.fit_normalizer(model.normalizer, inherited=inherited, center_rotvec=model.center_rotvec)
    return model.to(device=cfg["training"]["device"], dtype=torch.float32)
