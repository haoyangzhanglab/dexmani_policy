"""PC1-ordered hand states with scalar policy ranks in [-1, 1]."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from dexmani_policy.common.config import positive_int

DQ_RISE_EXPORT = "equal_weight_pc1_radians"
XHAND_EXPORT = "xhand_learned_rvq_pc1"


def validate_codebook_export(name: str) -> str:
    if name not in (DQ_RISE_EXPORT, XHAND_EXPORT):
        raise ValueError(f"Unsupported DQ-RISE codebook export {name!r}")
    return name


def codebook_distances(values: Tensor, prototypes: Tensor) -> Tensor:
    """Direct FP32 distances preserve nearest indices for nearly coincident poses."""
    with torch.autocast(device_type=values.device.type, enabled=False):
        return torch.cdist(
            values.float(), prototypes.float(), compute_mode="donot_use_mm_for_euclid_dist",
        )


class HandStateCodebook(nn.Module):
    """Store ordered prototypes in the units of the policy's hand normalizer."""

    def __init__(self, hand_dim: int, num_codes: int) -> None:
        super().__init__()
        self.hand_dim = positive_int(hand_dim, "hand_dim")
        self.num_codes = positive_int(num_codes, "num_codes")
        self.register_buffer("hand_prototypes", torch.empty(self.num_codes, self.hand_dim, dtype=torch.float32))

    @torch.no_grad()
    def encode(self, hand: Tensor) -> Tensor:
        """Choose the nearest full hand pose, then encode its ordered rank."""
        distances = codebook_distances(hand.reshape(-1, self.hand_dim), self.hand_prototypes)
        indices = distances.argmin(-1).reshape(hand.shape[:-1])
        continuous = indices.float() / max(self.num_codes - 1, 1) * 2.0 - 1.0
        return continuous.unsqueeze(-1)

    def decode(self, continuous: Tensor) -> Tensor:
        """Round scalar ranks half-up and return their hand poses."""
        if not torch.isfinite(continuous).all():
            raise ValueError("Continuous hand indices must be finite before quantization")
        scaled = (continuous.float().clamp(-1.0, 1.0) + 1.0) * 0.5 * (self.num_codes - 1)
        indices = torch.floor(scaled + 0.5).long()
        return self.hand_prototypes[indices]

    def extra_repr(self) -> str:
        return f"hand_dim={self.hand_dim}, num_codes={self.num_codes}"


def load_codebook(
    path: str | Path, *, task_name: str | None = None, training_data=None,
) -> tuple[HandStateCodebook, dict[str, Tensor]]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        validate_codebook_export(data["codebook_export"].item())
        if "hand_prototypes" not in data.files:
            raise ValueError(f"{path}: missing hand_prototypes. Retrain the VQ-VAE and export its codebook.")
        poses = torch.from_numpy(data["hand_prototypes"])
        affine = {
            key: torch.from_numpy(data[f"hand_normalizer_{key}"])
            for key in ("scale", "offset")
        }
        if task_name is not None:
            logger = logging.getLogger(__name__)
            prior_task = data["task_name"].item()
            if prior_task != task_name:
                logger.warning("Using %s VQ codebook for policy task %s", prior_task, task_name)
            elif training_data is not None:
                train = set(training_data["train_source_episodes"])
                val = set(training_data["val_source_episodes"])
                extra_fit = set(data["train_source_episodes"].tolist()) - train
                extra_val = set(data["val_source_episodes"].tolist()) - (train | val)
                if extra_fit or extra_val:
                    logger.warning(
                        "VQ training used %d sources outside policy training, "
                        "VQ validation used %d outside policy training/validation",
                        len(extra_fit), len(extra_val),
                    )
    if poses.ndim != 2 or poses.shape[1] != 12:
        raise ValueError("Hand codebook requires hand_prototypes shape [K,12]")
    if any(value.is_complex() or value.dtype == torch.bool for value in (poses, *affine.values())):
        raise ValueError("Hand codebook requires real numeric values")
    poses = poses.float()
    for key, values in affine.items():
        if values.shape != (poses.shape[1],):
            raise ValueError(f"Hand normalizer {key} requires {poses.shape[1]} values")
        affine[key] = values.float()
    if not all(torch.isfinite(value).all() for value in (poses, *affine.values())) or (affine["scale"] == 0).any():
        raise ValueError("Hand poses and affine parameters must be finite with nonzero joint scales")
    codebook = HandStateCodebook(hand_dim=poses.shape[1], num_codes=poses.shape[0])
    codebook.hand_prototypes.copy_(poses)
    return codebook, affine
