"""CoLA-inspired action segments with rectified flow on frozen VAE latents."""

from __future__ import annotations

from typing import Any

import torch

from dexmani_policy.common.actions import validate_single_arm_dexjoco
from dexmani_policy.common.normalizer import FieldNormalizer
from dexmani_policy.models.action.representations.temporal_vae import TemporalActionVAE
from dexmani_policy.models.obs.point_token import PointTokenObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy
from dexmani_policy.policies.components import build_dit_flow


class CoLAFlowPolicy(DenoisingPolicy):
    """Match velocity in normalized posterior means and decode with the frozen action VAE."""

    supported_action_keys = ("action_rotvec",)

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
        vae: dict[str, Any],
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        validate_single_arm_dexjoco(action_dim, state_key=encoder["state_key"], state_dim=encoder["state_dim"])

        self.obs_encoder = PointTokenObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_vae = TemporalActionVAE(action_dim=action_dim, horizon=horizon, **vae)
        self.action_decoder = build_dit_flow(
            backbone,
            decoder,
            horizon=action_vae.num_segments,
            action_dim=action_vae.latent_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
        )
        self.action_vae = action_vae.requires_grad_(False).eval()
        self.latent_normalizer = FieldNormalizer(torch.ones(action_vae.latent_dim), torch.zeros(action_vae.latent_dim))

    def train(self, mode: bool = True) -> CoLAFlowPolicy:
        super().train(mode)
        self.action_vae.eval()
        return self

    @torch.no_grad()
    def posterior_mean(self, actions: torch.Tensor) -> torch.Tensor:
        # Fit the latent normalizer and form training targets with the same FP32 posterior.
        with torch.autocast(device_type=actions.device.type, enabled=False):
            mu, _ = self.action_vae.encode(super().encode_actions(actions))
        return mu

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return self.latent_normalizer.normalize(self.posterior_mean(actions))

    def decode_actions(self, latents: torch.Tensor) -> torch.Tensor:
        """Expand the full sequence of segments before the policy drops the observation prefix."""
        latents = self.latent_normalizer.unnormalize(latents)
        return super().decode_actions(self.action_vae.decode(latents))
