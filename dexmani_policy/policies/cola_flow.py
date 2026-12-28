"""CoLA-inspired action segments with rectified flow on frozen VAE latents."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch import Tensor

from dexmani_policy.common.actions import validate_single_arm_dexjoco
from dexmani_policy.common.io import load_checkpoint, module_state
from dexmani_policy.common.normalizer import FieldNormalizer, fit_mean_std
from dexmani_policy.models.action.backbones.ditx import DiTX
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.action.representations.temporal_vae import TemporalVAE
from dexmani_policy.models.obs.point_tokens import PointTokenizer
from dexmani_policy.policies.base import DenoisingPolicy
from dexmani_policy.training.initialization import initialize_policy
from dexmani_policy.training.pretrain import pretraining_config

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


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
        center_rotvec: bool,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        validate_single_arm_dexjoco(action_dim, state_key=encoder["state_key"], state_dim=encoder["state_dim"])

        self.obs_encoder = PointTokenizer(n_obs_steps=n_obs_steps, **encoder)
        action_vae = TemporalVAE(action_dim=action_dim, horizon=horizon, **vae)

        # Each flow token predicts one VAE segment in latent coordinates.
        model = DiTX(
            horizon=action_vae.num_segments,
            action_dim=action_vae.latent_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
            **backbone,
        )
        self.action_decoder = RectifiedFlow(model, **decoder)
        self.action_vae = action_vae.requires_grad_(False).eval()
        self.latent_normalizer = FieldNormalizer(torch.ones(action_vae.latent_dim), torch.zeros(action_vae.latent_dim))

    def train(self, mode: bool = True) -> CoLAFlowPolicy:
        super().train(mode)
        self.action_vae.eval()
        return self

    @torch.no_grad()
    def posterior_mean(self, actions: Tensor) -> Tensor:
        # Fit the latent normalizer and form training targets with the same FP32 posterior.
        with torch.autocast(device_type=actions.device.type, enabled=False):
            normalized = super().encode_actions(actions)
            mu, _ = self.action_vae.encode(normalized)
        return mu

    def encode_actions(self, actions: Tensor) -> Tensor:
        return self.latent_normalizer.normalize(self.posterior_mean(actions))

    def decode_actions(self, latents: Tensor) -> Tensor:
        """Expand the full sequence of segments before the policy drops the observation prefix."""
        latents = self.latent_normalizer.unnormalize(latents)
        return super().decode_actions(self.action_vae.decode(latents))


def iter_posterior_means(model: CoLAFlowPolicy, dataset: DemoDataset) -> Iterator[Tensor]:
    """Encode only the actions of each training window for latent scaling."""
    device = model.normalizer["action"].scale.device
    batch_size = 1024
    for start in range(0, len(dataset), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset)))
        batch, _, _ = dataset.read_sequences(indices, [dataset.action_key])
        actions = torch.as_tensor(batch[dataset.action_key], device=device)
        yield model.posterior_mean(actions).flatten(0, 1)


def check_vae_data(cfg: dict[str, Any], saved: dict[str, Any]) -> None:
    """Require matching action coordinates, timing and demonstration windows."""
    for key in (
        "task_name",
        "train_group",
        "training_windows",
        "action_key",
        "control_dt_s",
        "horizon",
        "n_obs_steps",
        "n_action_steps",
    ):
        if cfg[key] != saved[key]:
            raise ValueError(f"Action VAE and policy differ in {key}")
    if cfg["policy"]["center_rotvec"] != saved["policy"]["center_rotvec"]:
        raise ValueError("Action VAE and policy use different rotation references")


def initialize_latent_flow(cfg: dict[str, Any], dataset: DemoDataset) -> CoLAFlowPolicy:
    """Load the frozen VAE before fitting the posterior means used for flow matching."""
    checkpoint = load_checkpoint(cfg["initialization"]["action_vae"])
    saved = checkpoint["effective_config"]
    if checkpoint["global_step"] != saved["training"]["total_steps"]:
        raise ValueError("CoLA-Flow requires a completed action VAE checkpoint")
    check_vae_data(cfg, saved)

    state = checkpoint["model_state"]
    cfg["pretraining"] = pretraining_config(
        saved, model={key: saved["policy"][key] for key in ("kl_weight", "smooth_weight", "delta_weight")}
    )
    cfg["policy"]["vae"] = saved["policy"]["vae"]
    cfg["normalization"]["action"] = saved["normalization"]["action"]

    inherited = {"action": module_state(state, "normalizer.action")}
    model = cast(CoLAFlowPolicy, initialize_policy(cfg, dataset, inherited=inherited))
    model.action_vae.load_state_dict(module_state(state, "action_decoder"))

    model.latent_normalizer = FieldNormalizer(*fit_mean_std(iter_posterior_means(model, dataset)))
    model.latent_normalizer.validate("latent")
    return model
