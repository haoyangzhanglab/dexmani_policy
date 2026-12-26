"""Train a temporal action VAE on normalized action windows."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.models.action.base import ActionModel
from dexmani_policy.models.action.representations.temporal_vae import TemporalVAE


class CoLAVAEPretraining(ActionModel):
    """Train segment posteriors with reconstruction, KL and optional temporal losses."""

    supported_action_keys = ("action_rotvec",)

    def __init__(
        self,
        horizon: int,
        action_dim: int,
        vae: dict[str, Any],
        kl_weight: float,
        smooth_weight: float,
        delta_weight: float,
        center_rotvec: bool,
    ) -> None:
        super().__init__(center_rotvec=center_rotvec)
        if action_dim != 22:
            raise ValueError("Temporal VAE requires single-arm DexJoCo actions (22 dimensions)")
        self.action_decoder = TemporalVAE(action_dim, horizon=horizon, **vae)
        self.kl_weight = kl_weight
        self.smooth_weight = smooth_weight if self.action_decoder.num_segments > 1 else 0.0
        self.delta_weight = delta_weight if horizon > 1 else 0.0

    def compile_backbone(self, *, mode: str) -> None:
        self.compile(mode=mode)

    def forward(self, batch: PolicyBatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        normalized_actions = self.encode_actions(batch["action"])
        mu, logvar = self.action_decoder.encode(normalized_actions)
        latents = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        reconstruction = self.action_decoder.decode(latents)

        logvar = logvar.float()
        kl = 0.5 * (logvar.expm1() - logvar + mu.float().square()).mean()
        losses = {"recon": F.mse_loss(reconstruction, normalized_actions), "kl": kl}
        loss = losses["recon"] + self.kl_weight * losses["kl"]
        if self.smooth_weight:
            losses["smooth"] = mu.diff(dim=1).square().mean()
            loss = loss + self.smooth_weight * losses["smooth"]
        if self.delta_weight:
            # Match demonstrated changes across the whole window, including segment boundaries.
            losses["delta"] = F.mse_loss(reconstruction.diff(dim=1), normalized_actions.diff(dim=1))
            loss = loss + self.delta_weight * losses["delta"]
        return loss, losses
