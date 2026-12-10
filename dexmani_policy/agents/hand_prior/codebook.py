"""PC1-ordered hand states with scalar policy ranks in [-1, 1]."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from dexmani_policy.common.config import positive_int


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
