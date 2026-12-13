"""Train the temporal action VAE on the policy's padded demonstration windows."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.agents.action_repr.temporal_vae import TemporalActionVAE
from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.agents.policies.dp3 import DP3Encoder
from dexmani_policy.datasets.demonstration import DemonstrationDataset


def vae_batches(dataset: DemonstrationDataset, obs_keys, device):
    """Read all training windows for latent statistics without loading the policy's RGB."""
    batch_size = 256 if obs_keys else 1024
    keys = [dataset.action_key, *obs_keys]
    for start in range(0, len(dataset), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset)))
        batch, _, _ = dataset.sampler.sample_batch(indices, keys)
        actions = torch.as_tensor(batch[dataset.action_key], device=device)
        obs = {key: torch.as_tensor(batch[key], device=device) for key in obs_keys}
        yield actions, obs


class ActionWindowDataset(DemonstrationDataset):
    def __getitems__(self, indices):
        batch, _, _ = self.sampler.sample_batch(indices)
        return [{"action": action} for action in torch.from_numpy(batch[self.action_key])]


class CoLAPretrain(Policy):
    supported_action_keys = ("action_rotvec",)

    def build_encoder(self, n_obs_steps, encoder):
        return nn.Identity(), 0

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        vae: dict, kl_weight: float, smooth_weight: float, delta_weight: float,
        center_rotvec: bool = False, encoder: dict | None = None,
    ):
        obs_encoder, condition_dim = self.build_encoder(n_obs_steps, encoder)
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
        condition = self.encode_obs(batch["obs"]) if "obs" in batch else None
        mu, logvar = self.action_decoder.encode(actions, condition)
        latent = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        reconstruction = self.action_decoder.decode(latent)

        recon = F.mse_loss(reconstruction, actions)
        kl = self.kl_loss(mu, logvar, condition)
        loss = recon + self.kl_weight * kl
        if self.smooth_weight:
            smooth = mu.diff(dim=1).square().mean()
            loss = loss + self.smooth_weight * smooth
        if self.delta_weight:
            # Match demonstrated changes across the whole window, including segment boundaries.
            delta = F.mse_loss(reconstruction.diff(dim=1), actions.diff(dim=1))
            loss = loss + self.delta_weight * delta
        if not log_metrics:
            return loss, {}
        metrics = {"loss": loss.detach(), "recon": recon.detach(), "kl": kl.detach()}
        if self.smooth_weight:
            metrics["smooth"] = smooth.detach()
        if self.delta_weight:
            metrics["delta"] = delta.detach()
        return loss, metrics


class LDPPretrain(CoLAPretrain):
    required_identity_fields = frozenset({"point_cloud"})

    def build_encoder(self, n_obs_steps, encoder):
        pointnet = DP3Encoder(n_obs_steps=n_obs_steps, **encoder)
        return pointnet, pointnet.out_dim

    def kl_loss(self, mu, logvar, condition):
        # Diagonal KL(q(z | a,c) || p(z | c)), averaged per latent scalar as in CoLA.
        prior = self.action_decoder.prior(condition).float().reshape(*mu.shape[:2], -1)
        prior_mu, prior_logvar = prior.chunk(2, dim=-1)
        diff = logvar.float() - prior_logvar
        location = (mu.float() - prior_mu).square() * (-prior_logvar).exp()
        return 0.5 * (diff.expm1() - diff + location).mean()
