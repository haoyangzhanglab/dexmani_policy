"""Train a temporal action VAE and initialize CoLA-Flow or LDP-Flow from its posterior."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.io import load_checkpoint, module_state
from dexmani_policy.common.normalizer import FieldNormalizer, fit_mean_std
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.models.action.hand_codec.temporal_vae import TemporalActionVAE
from dexmani_policy.models.obs.fusion.point_state import PointStateObsEncoder
from dexmani_policy.policies.base import BasePolicy
from dexmani_policy.training.initialization import bind_pretraining, initialize_policy, normalizer_states


class TemporalVAEPretraining(BasePolicy):
    supported_action_keys = ("action_rotvec",)
    encoder_class: type[nn.Module] | None

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        vae: dict, kl_weight: float, smooth_weight: float, delta_weight: float,
        encoder: dict, center_rotvec: bool = False,
    ):
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        if action_dim != 22:
            raise ValueError("Temporal VAE requires single-arm DexJoCo actions (22 dimensions)")
        if self.encoder_class is not None:
            self.obs_encoder = self.encoder_class(n_obs_steps=n_obs_steps, **encoder)
            condition_dim = self.obs_encoder.out_dim
        else:
            self.obs_encoder = nn.Identity()
            condition_dim = 0
        self.action_decoder = TemporalActionVAE(action_dim, horizon=horizon, condition_dim=condition_dim, **vae)
        self.kl_weight = kl_weight
        self.smooth_weight = smooth_weight if self.action_decoder.num_segments > 1 else 0.0
        self.delta_weight = delta_weight if horizon > 1 else 0.0

    def compile_backbone(self, **compile_kwargs):
        self.compile(**compile_kwargs)

    def forward(self, batch: dict):
        normalized_actions = self.normalize_actions(batch["action"])
        cond = self.encode_obs(batch["obs"]) if self.encoder_class is not None else None
        mu, logvar = self.action_decoder.encode(normalized_actions, cond)
        latents = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        reconstruction = self.action_decoder.decode(latents)

        losses = {"recon": F.mse_loss(reconstruction, normalized_actions), "kl": self.kl_loss(mu, logvar, cond)}
        loss = losses["recon"] + self.kl_weight * losses["kl"]
        if self.smooth_weight:
            losses["smooth"] = mu.diff(dim=1).square().mean()
            loss = loss + self.smooth_weight * losses["smooth"]
        if self.delta_weight:
            # Match demonstrated changes across the whole window, including segment boundaries.
            losses["delta"] = F.mse_loss(reconstruction.diff(dim=1), normalized_actions.diff(dim=1))
            loss = loss + self.delta_weight * losses["delta"]
        return loss, losses


class CoLAVAEPretraining(TemporalVAEPretraining):
    encoder_class = None

    @staticmethod
    def kl_loss(mu, logvar, _):
        logvar = logvar.float()
        return 0.5 * (logvar.expm1() - logvar + mu.float().square()).mean()


class LDPVAEPretraining(TemporalVAEPretraining):
    required_identity_fields = frozenset({"point_cloud"})
    encoder_class = PointStateObsEncoder

    def kl_loss(self, mu, logvar, condition):
        # Diagonal KL(q(z | a,c) || p(z | c)), averaged per latent scalar as in CoLA.
        prior = self.action_decoder.prior(condition).float().reshape(*mu.shape[:2], -1)
        prior_mu, prior_logvar = prior.chunk(2, dim=-1)
        diff = logvar.float() - prior_logvar
        location = (mu.float() - prior_mu).square() * (-prior_logvar).exp()
        return 0.5 * (diff.expm1() - diff + location).mean()


def iter_posterior_means(model, dataset, obs_keys):
    """Encode every training window for latent scaling, reading only the VAE inputs."""
    device = model.normalizer["action"].scale.device
    batch_size = 256 if obs_keys else 1024
    keys = [dataset.action_key, *obs_keys]
    for start in range(0, len(dataset), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset)))
        batch, _, _ = dataset.read_windows(indices, keys)
        actions = torch.as_tensor(batch[dataset.action_key], device=device)
        obs = {key: torch.as_tensor(batch[key], device=device) for key in obs_keys}
        frames = model.preprocess_obs(obs) if obs else None
        yield model.posterior_mean(actions, frames).flatten(0, 1)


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
    obs_keys = saved["dataset"]["sensor_modalities"]
    policy_cfg["vae"] = saved["policy"]["vae"]
    if obs_keys:
        policy_cfg["vae_encoder"] = saved["policy"]["encoder"]
        if dexjoco_observation_processing(cfg["data_processing"], obs_keys) != saved["data_processing"]:
            raise ValueError("Action VAE and policy use different observation processing")
        if policy_cfg["encoder"]["pc_dim"] < policy_cfg["vae_encoder"]["pc_dim"]:
            raise ValueError("XYZRGB action VAE requires policy.encoder.pc_dim=6 in the policy")
        cfg["normalization"]["proprio"] = saved["normalization"]["proprio"]
    cfg["normalization"]["action"] = saved["normalization"]["action"]

    inherited = normalizer_states(module_state(state, "normalizer"), saved["shape_meta"])
    model = initialize_policy(cfg, dataset, inherited=inherited)
    if obs_keys:
        model.vae_encoder.load_state_dict(module_state(state, "obs_encoder"))
    model.action_vae.load_state_dict(module_state(state, "action_decoder"))
    means = iter_posterior_means(model, dataset, obs_keys)
    model.latent_normalizer = FieldNormalizer(*fit_mean_std(means))
    model.latent_normalizer.validate("latent")
    return model
