"""Initialize a new policy from training demonstrations and optional pretrained components."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from dexmani_policy.policies.build import build_policy

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


def initialize_policy(
    cfg: dict[str, Any], dataset: DemoDataset, *, inherited: Mapping[str, Mapping[str, Tensor]] | None = None
) -> nn.Module:
    """Fit new fields on the training split, preserving the coordinates of any prior."""
    model = build_policy(cfg)
    dataset.fit_normalizer(model.normalizer, inherited=inherited, center_rotvec=model.center_rotvec)
    return model.to(device=cfg["training"]["device"], dtype=torch.float32)
