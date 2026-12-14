"""Train the temporal action VAE on the policy's padded demonstration windows."""

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.agents.action_repr.temporal_vae import TemporalActionVAE
from dexmani_policy.agents.encoders.pointcloud.pointnet import DP3Encoder
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.datasets.demonstration import DemonstrationDataset


class ActionWindowDataset(DemonstrationDataset):
    def get_batch(self, indices):
        batch, _, _ = self.read(indices)
        return {"action": torch.from_numpy(batch[self.action_key])}


class CoLAPretrain(Policy):
    supported_action_keys = ("action_rotvec",)
    conditional = False

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        vae: dict, kl_weight: float, smooth_weight: float, delta_weight: float,
        center_rotvec: bool = False, encoder: dict | None = None,
    ):
        if self.conditional:
            obs_encoder = DP3Encoder(n_obs_steps=n_obs_steps, **(encoder or {}))
            condition_dim = obs_encoder.out_dim
        else:
            obs_encoder, condition_dim = nn.Identity(), 0
        codec = TemporalActionVAE(action_dim, horizon=horizon, condition_dim=condition_dim, **vae)
        super().__init__(obs_encoder, codec, horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.kl_weight = kl_weight
        self.smooth_weight = smooth_weight if codec.num_segments > 1 else 0.0
        self.delta_weight = delta_weight if horizon > 1 else 0.0

    def compile_backbone(self, **compile_kwargs):
        self.compile(**compile_kwargs)

    def kl_loss(self, mu, logvar, condition):
        return 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean()

    def forward(self, batch: dict, *, log_metrics: bool = True):
        actions = self.encode_actions(batch["action"])
        condition = self.encode_obs(batch["obs"]) if self.conditional else None
        mu, logvar = self.action_decoder.encode(actions, condition)
        latent = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        reconstruction = self.action_decoder.decode(latent)

        losses = {"recon": F.mse_loss(reconstruction, actions), "kl": self.kl_loss(mu, logvar, condition)}
        loss = losses["recon"] + self.kl_weight * losses["kl"]
        if self.smooth_weight:
            losses["smooth"] = mu.diff(dim=1).square().mean()
            loss = loss + self.smooth_weight * losses["smooth"]
        if self.delta_weight:
            # Match demonstrated changes across the whole window, including segment boundaries.
            losses["delta"] = F.mse_loss(reconstruction.diff(dim=1), actions.diff(dim=1))
            loss = loss + self.delta_weight * losses["delta"]
        losses["loss"] = loss
        return loss, {key: value.detach() for key, value in losses.items()} if log_metrics else {}


class LDPPretrain(CoLAPretrain):
    required_identity_fields = frozenset({"point_cloud"})
    conditional = True

    def kl_loss(self, mu, logvar, condition):
        # Diagonal KL(q(z | a,c) || p(z | c)), averaged per latent scalar as in CoLA.
        prior = self.action_decoder.prior(condition).float().reshape(*mu.shape[:2], -1)
        prior_mu, prior_logvar = prior.chunk(2, dim=-1)
        diff = logvar.float() - prior_logvar
        location = (mu.float() - prior_mu).square() * (-prior_logvar).exp()
        return 0.5 * (diff.expm1() - diff + location).mean()
