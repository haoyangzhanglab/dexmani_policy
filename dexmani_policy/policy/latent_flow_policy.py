"""CoLA and LDP action representations with the FlowMatch observation and flow networks."""

import torch

from dexmani_policy.common.actions import validate_single_arm_dexjoco
from dexmani_policy.common.normalizer import FieldNormalizer
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.model.action.temporal_vae import TemporalActionVAE
from dexmani_policy.model.ditx import DiTX
from dexmani_policy.model.flow_matching import build_ditx_flow
from dexmani_policy.model.vision.pointnet import DP3Encoder
from dexmani_policy.model.vision.rgb_point_encoder import RGBPointEncoder
from dexmani_policy.policy.base_policy import BasePolicy


class CoLAFlowPolicy(BasePolicy):
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    supported_action_keys = ("action_rotvec",)

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, vae: dict, center_rotvec: bool = False,
    ) -> None:
        validate_single_arm_dexjoco(action_dim, encoder)
        if backbone["factorized"]:
            raise ValueError("Latent channels cannot be split into arm and hand actions")
        obs_encoder = RGBPointEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_vae = TemporalActionVAE(action_dim=action_dim, horizon=horizon, **vae)
        action_decoder = build_ditx_flow(
            DiTX, obs_encoder, action_vae.num_segments, action_vae.latent_dim, backbone, decoder,
        )
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.action_vae = action_vae.requires_grad_(False)
        self.vae_encoder: DP3Encoder | None = None
        self.latent_normalizer = FieldNormalizer(torch.ones(action_vae.latent_dim), torch.zeros(action_vae.latent_dim))

    @torch.no_grad()
    def posterior_mean(self, actions: torch.Tensor, frames: dict | None = None) -> torch.Tensor:
        condition = self.vae_encoder(frames) if self.vae_encoder is not None else None
        mu, _ = self.action_vae.encode(super().encode_actions(actions), condition)
        return mu

    def encode_actions(self, actions: torch.Tensor, frames: dict | None = None) -> torch.Tensor:
        return self.latent_normalizer.normalize(self.posterior_mean(actions, frames))

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        latent = self.latent_normalizer.unnormalize(prediction)
        return super().decode_actions(self.action_vae.decode(latent))


class LDPFlowPolicy(CoLAFlowPolicy):
    def __init__(self, n_obs_steps: int, encoder: dict, vae: dict, vae_encoder: dict, **kwargs):
        pointnet = DP3Encoder(n_obs_steps=n_obs_steps, state_dim=encoder["state_dim"], **vae_encoder)
        vae = dict(vae, condition_dim=pointnet.out_dim)
        super().__init__(n_obs_steps=n_obs_steps, encoder=encoder, vae=vae, **kwargs)
        self.vae_encoder = pointnet.requires_grad_(False)

    def compute_loss(self, batch: dict):
        frames = self.preprocess_obs(batch["obs"])
        target = self.encode_actions(batch["action"], frames)
        condition = self.obs_encoder(frames)
        return self.action_decoder.compute_loss(condition, target)
