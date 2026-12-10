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
        nearest, indices = distances.min(-1)
        continuous = indices.float() / max(self.num_codes - 1, 1) * 2.0 - 1.0
        # Keep invalid poses visible to the trainer's finite-loss check.
        return continuous.masked_fill_(~nearest.isfinite(), torch.nan).reshape(*hand.shape[:-1], 1)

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
    path: str | Path, *, hand_dim: int, task_name: str, train_sources, val_sources,
) -> tuple[Tensor, Tensor, Tensor]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        poses = torch.from_numpy(data["hand_prototypes"])
        scale = torch.from_numpy(data["hand_normalizer_scale"])
        offset = torch.from_numpy(data["hand_normalizer_offset"])
        logger = logging.getLogger(__name__)
        prior_task = data["task_name"].item()
        if prior_task != task_name:
            logger.warning("Using %s VQ codebook for policy task %s", prior_task, task_name)
        else:
            fit_sources = set(data["train_source_episodes"].tolist())
            validation_sources = set(data["val_source_episodes"].tolist())
            held_out = fit_sources & val_sources
            if data["codebook_export"].item() == XHAND_EXPORT:
                # XHand selects its exported checkpoint by validation MAE.
                held_out.update(validation_sources & val_sources)
            if held_out:
                raise ValueError(f"VQ fitting or table-selection split overlaps {len(held_out)} held-out policy sources")
            extra_fit = fit_sources - train_sources
            extra_val = validation_sources - (train_sources | val_sources)
            if extra_fit or extra_val:
                logger.warning(
                    "VQ training used %d sources outside policy training, "
                    "VQ validation used %d outside policy training/validation",
                    len(extra_fit), len(extra_val),
                )
    if poses.ndim != 2 or poses.shape[1] != hand_dim or len(poses) == 0:
        raise ValueError(f"Hand codebook requires hand_prototypes shape [K>0,{hand_dim}]")
    if scale.shape != (hand_dim,) or offset.shape != (hand_dim,):
        raise ValueError(f"Hand normalizer requires {hand_dim} scales and offsets")
    if any(value.is_complex() or value.dtype == torch.bool for value in (poses, scale, offset)):
        raise ValueError("Hand codebook requires real numeric values")
    poses, scale, offset = poses.float(), scale.float(), offset.float()
    if not all(torch.isfinite(value).all() for value in (poses, scale, offset)) or (scale == 0).any():
        raise ValueError("Hand poses and affine parameters must be finite with nonzero joint scales")
    return poses, scale, offset
