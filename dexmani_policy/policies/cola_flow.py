"""CoLA-inspired action segments with rectified flow on frozen VAE latents."""

import torch

from dexmani_policy.common.actions import validate_single_arm_dexjoco
from dexmani_policy.common.normalizer import FieldNormalizer
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.models.action.backbones.ditx import DiTX
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.action.hand_codec.temporal_vae import TemporalActionVAE
from dexmani_policy.models.obs.fusion.semantic_point import SemanticPointObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class CoLAFlowPolicy(DenoisingPolicy):
    supported_action_keys = ("action_rotvec",)
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, vae: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        validate_single_arm_dexjoco(action_dim, encoder)

        self.obs_encoder = SemanticPointObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_vae = TemporalActionVAE(action_dim=action_dim, horizon=horizon, **vae)
        action_backbone = DiTX(
            horizon=action_vae.num_segments, action_dim=action_vae.latent_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = RectifiedFlow(action_backbone, **decoder)
        self.action_vae = action_vae.requires_grad_(False).eval()
        self.vae_encoder: torch.nn.Module | None = None  # LDP supplies a frozen point and state encoder.
        self.latent_normalizer = FieldNormalizer(torch.ones(action_vae.latent_dim), torch.zeros(action_vae.latent_dim))

    def train(self, mode: bool = True):
        super().train(mode)
        self.action_vae.eval()
        if self.vae_encoder is not None:
            # Reuse the same FPS centers as when fitting the latent normalizer.
            self.vae_encoder.eval()
        return self

    @torch.no_grad()
    def posterior_mean(self, actions: torch.Tensor, frames: dict | None = None) -> torch.Tensor:
        # Fit the latent normalizer and form training targets with the same FP32 posterior.
        with torch.autocast(device_type=actions.device.type, enabled=False):
            cond = self.vae_encoder(frames) if self.vae_encoder is not None else None
            mu, _ = self.action_vae.encode(self.normalize_actions(actions), cond)
        return mu

    def encode_actions(self, actions: torch.Tensor, frames: dict | None = None) -> torch.Tensor:
        return self.latent_normalizer.normalize(self.posterior_mean(actions, frames))

    def decode_actions(self, latents: torch.Tensor) -> torch.Tensor:
        latents = self.latent_normalizer.unnormalize(latents)
        return self.unnormalize_actions(self.action_vae.decode(latents))
