"""Train a temporal action VAE and initialize CoLA-Flow from its posterior."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.io import load_checkpoint, module_state
from dexmani_policy.common.normalizer import FieldNormalizer, fit_mean_std
from dexmani_policy.models.action.hand_codec.temporal_vae import TemporalActionVAE
from dexmani_policy.policies.base import BasePolicy
from dexmani_policy.training.initialization import bind_pretraining, initialize_policy, normalizer_states


class CoLAVAEPretraining(BasePolicy):
    supported_action_keys = ("action_rotvec",)

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        vae: dict, kl_weight: float, smooth_weight: float, delta_weight: float,
        encoder: dict, center_rotvec: bool = False,
    ):
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        if action_dim != 22:
            raise ValueError("Temporal VAE requires single-arm DexJoCo actions (22 dimensions)")
        self.obs_encoder = nn.Identity()
        self.action_decoder = TemporalActionVAE(action_dim, horizon=horizon, **vae)
        self.kl_weight = kl_weight
        self.smooth_weight = smooth_weight if self.action_decoder.num_segments > 1 else 0.0
        self.delta_weight = delta_weight if horizon > 1 else 0.0

    def compile_backbone(self, **compile_kwargs):
        self.compile(**compile_kwargs)

    def forward(self, batch: dict):
        normalized_actions = self.normalize_actions(batch["action"])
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


def iter_posterior_means(model, dataset):
    """Encode only the actions of each training window for latent scaling."""
    device = model.normalizer["action"].scale.device
    batch_size = 1024
    for start in range(0, len(dataset), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset)))
        batch, _ = dataset.read_windows(indices, [dataset.action_key])
        actions = torch.as_tensor(batch[dataset.action_key], device=device)
        yield model.posterior_mean(actions).flatten(0, 1)


def initialize_latent_flow(cfg, dataset):
    checkpoint = load_checkpoint(cfg["initialization"]["action_vae"])
    saved = checkpoint["effective_config"]
    for key in (
        "task_name", "train_group", "training_windows", "action_key",
        "control_dt_s", "horizon", "n_obs_steps", "n_action_steps",
    ):
        if cfg[key] != saved[key]:
            raise ValueError(f"Action VAE and policy differ in {key}")
    # Matching windows above already establish that the two stages used the same source demonstrations.
    state = checkpoint["model_state"]
    bind_pretraining(cfg, dataset, saved["policy_name"], saved["task_name"],
                     dataset.sources["train_episode_ids"], state)
    policy_cfg = cfg["policy"]
    if policy_cfg["center_rotvec"] != saved["policy"]["center_rotvec"]:
        raise ValueError("Action VAE and policy use different rotation references")
    policy_cfg["vae"] = saved["policy"]["vae"]
    cfg["normalization"]["action"] = saved["normalization"]["action"]

    inherited = normalizer_states(module_state(state, "normalizer"), saved["shape_meta"])
    model = initialize_policy(cfg, dataset, inherited=inherited)
    model.action_vae.load_state_dict(module_state(state, "action_decoder"))
    model.latent_normalizer = FieldNormalizer(*fit_mean_std(iter_posterior_means(model, dataset)))
    model.latent_normalizer.validate("latent")
    return model
