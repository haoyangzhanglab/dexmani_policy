"""Train the temporal action VAE on the policy's padded demonstration windows."""

from functools import cached_property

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
    read = dataset.episode_store.read_rows_by_chunk
    for start in range(0, len(dataset), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset)))
        rows, _ = dataset.sampler.window_rows(indices)
        actions = torch.as_tensor(read(dataset.action_key, rows), device=device)
        obs = {}
        for key in obs_keys:
            columns, steps = dataset.sampler.fields[key]
            values = read(key, rows[:, :steps], columns=columns)
            obs[key] = torch.as_tensor(values, device=device)
        yield actions, obs


class ActionWindowDataset(DemonstrationDataset):
    """Cache training actions once per frame and gather only the requested windows."""

    @cached_property
    def action_frames(self):
        store = self.episode_store
        lengths = store.episode_lengths * self.train_mask
        return store.read_action_frames(self.action_key, self.train_mask), lengths.cumsum() - lengths

    def __getitems__(self, indices):
        frames, starts = self.action_frames
        rows, valid = self.sampler.window_rows(indices, episode_starts=starts)
        actions = torch.from_numpy(frames[rows])
        return [
            {"obs": {}, "action": action, "action_valid": mask}
            for action, mask in zip(actions, torch.from_numpy(valid))
        ]


class CoLAPretrain(Policy):
    supported_action_keys = ("action_rotvec",)

    def build_encoder(self, n_obs_steps, encoder):
        return nn.Identity(), 0

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        vae: dict, kl_weight: float, smooth_weight: float, delta_weight: float,
        center_rotvec: bool = False, encoder: dict | None = None,
    ):
        obs_encoder, condition_dim = self.build_encoder(n_obs_steps, encoder)
        codec = TemporalActionVAE(action_dim, horizon=horizon, condition_dim=condition_dim, **vae)
        super().__init__(
            obs_encoder, codec, horizon, n_obs_steps, n_action_steps, action_dim, center_rotvec=center_rotvec,
        )
        self.kl_weight = kl_weight
        self.smooth_weight = smooth_weight if codec.num_segments > 1 else 0.0
        self.delta_weight = delta_weight if horizon > 1 else 0.0

    def compile_backbone(self, **compile_kwargs):
        self.compile(**compile_kwargs)

    def kl_loss(self, mu, logvar, condition):
        return 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean()

    def forward(self, batch: dict, *, log_metrics: bool = True, ema_agent: Policy | None = None):
        actions = self.encode_actions(batch["action"])
        condition = self.encode_obs(batch["obs"]) if batch["obs"] else None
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
