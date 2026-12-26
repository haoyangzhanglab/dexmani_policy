"""Initialize a new policy from training demonstrations and optional pretrained components."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, Any

import torch

from dexmani_policy.policies.build import build_policy

if TYPE_CHECKING:
    from dexmani_policy.datasets.demonstrations import DemonstrationDataset


def weights_sha256(*states: Mapping[str, torch.Tensor]) -> str:
    """Identify the loaded CPU tensors once, even if the source path is reused."""
    digest = sha256()
    for state in states:
        for name, tensor in sorted(state.items()):
            digest.update(repr((name, tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.detach().contiguous().numpy().data)
    return digest.hexdigest()


def initialize_policy(
    cfg: dict[str, Any],
    dataset: DemonstrationDataset,
    *,
    inherited: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
) -> torch.nn.Module:
    """Fit new fields on the training split, preserving the coordinates of any prior."""
    source = cfg["initialization"].get("rgb")
    if "rgb" in cfg["initialization"]:
        from dexmani_policy.models.obs.rgb.build import resolve_rgb_architecture

        resolve_rgb_architecture(cfg["policy"]["encoder"]["rgb"], source)

    model = build_policy(cfg)
    if source is not None:
        model.load_pretrained_rgb(source)
    dataset.fit_normalizer(model.normalizer, inherited=inherited, center_rotvec=model.center_rotvec)
    return model.to(device=cfg["training"]["device"], dtype=torch.float32)
