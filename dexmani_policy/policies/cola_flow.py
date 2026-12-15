"""CoLA-Flow predicts the latents of a frozen, unconditional action VAE."""

import torch

from dexmani_policy.common.actions import validate_single_arm_dexjoco
from dexmani_policy.common.normalizer import FieldNormalizer
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.models.action.backbones.ditx import DiTX
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.action.hand_codec.temporal_vae import TemporalActionVAE
from dexmani_policy.models.obs.fusion.rgb_point import RGBPointObsEncoder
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

        self.obs_encoder = RGBPointObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_vae = TemporalActionVAE(action_dim=action_dim, horizon=horizon, **vae)
        action_backbone = DiTX(
            horizon=action_vae.num_segments, action_dim=action_vae.latent_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = RectifiedFlow(action_backbone, **decoder)
        self.action_vae = action_vae.requires_grad_(False)
        self.latent_normalizer = FieldNormalizer(torch.ones(action_vae.latent_dim), torch.zeros(action_vae.latent_dim))

    @torch.no_grad()
    def posterior_mean(self, actions: torch.Tensor) -> torch.Tensor:
        # Match the FP32 posterior used to fit the latent normalizer.
        with torch.autocast(device_type=actions.device.type, enabled=False):
            mu, _ = self.action_vae.encode(self.normalize_actions(actions))
        return mu

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return self.latent_normalizer.normalize(self.posterior_mean(actions))

    def decode_actions(self, latents: torch.Tensor) -> torch.Tensor:
        latents = self.latent_normalizer.unnormalize(latents)
        return self.unnormalize_actions(self.action_vae.decode(latents))

    def compute_loss(self, batch: dict):
        cond = self.encode_obs(batch["obs"])
        latents = self.encode_actions(batch["action"])
        return self.action_decoder.compute_loss(cond, latents)
