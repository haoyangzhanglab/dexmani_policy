"""CoLA and LDP action representations with the FlowMatch observation and flow networks."""

import torch

from dexmani_policy.agents.action_decoders.flow import build_ditx_flow
from dexmani_policy.agents.action_repr.temporal_vae import TemporalActionVAE
from dexmani_policy.agents.obs_encoder.rgb_point import RGBPointObservationEncoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.agents.policies.dp3 import DP3Encoder
from dexmani_policy.common.config import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.common.normalizer import FieldNormalizer


class CoLAFlow(Policy):
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    supported_action_keys = ("action_rotvec",)

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, vae: dict, center_rotvec: bool = False,
    ) -> None:
        if action_dim != 22 or encoder["state_key"] != "proprio" or encoder["state_dim"] != 23:
            raise ValueError("Latent actions require single-arm DexJoCo action_rotvec (22) and proprio (23)")
        if backbone.get("factorized"):
            raise ValueError("Latent channels cannot be split into arm and hand actions")
        obs_encoder = RGBPointObservationEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_vae = TemporalActionVAE(action_dim=action_dim, horizon=horizon, **vae)
        action_decoder = build_ditx_flow(
            horizon=action_vae.num_segments, action_dim=action_vae.latent_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=obs_encoder.out_dim, backbone=backbone, decoder=decoder,
        )
        super().__init__(
            obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim, center_rotvec=center_rotvec,
        )
        self.action_vae = action_vae.requires_grad_(False)
        self.vae_encoder: DP3Encoder | None = None
        self.latent_normalizer = FieldNormalizer(torch.ones(action_vae.latent_dim), torch.zeros(action_vae.latent_dim))

    @property
    def decoder_horizon(self) -> int:
        return self.action_vae.num_segments

    @property
    def decoder_action_dim(self) -> int:
        return self.action_vae.latent_dim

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


class LDPFlow(CoLAFlow):
    def __init__(self, n_obs_steps: int, vae: dict, vae_encoder: dict, **kwargs):
        pointnet = DP3Encoder(n_obs_steps=n_obs_steps, **vae_encoder)
        super().__init__(n_obs_steps=n_obs_steps, vae={**vae, "condition_dim": pointnet.out_dim}, **kwargs)
        self.vae_encoder = pointnet.requires_grad_(False)

    def forward(self, batch: dict, *, log_metrics: bool = True, ema_agent: Policy | None = None):
        frames = self.preprocess_obs(batch["obs"])
        target = self.encode_actions(batch["action"], frames)
        condition = self.obs_encoder(frames)
        return self.action_decoder.compute_loss(condition, target, log_metrics=log_metrics)
