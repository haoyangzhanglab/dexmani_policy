"""Diffusion Policy with RGB and proprioception."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import torch
from einops import rearrange
from torch import nn

from dexmani_policy.models.action.backbones.unet1d import ConditionalUnet1D
from dexmani_policy.models.action.denoising.diffusion import DiffusionDecoder
from dexmani_policy.models.obs.proprio import StateEncoder
from dexmani_policy.models.obs.rgb.build import build_rgb_encoder, resolve_rgb_architecture
from dexmani_policy.policies.base import DenoisingPolicy
from dexmani_policy.training.initialization import initialize_policy

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


class RGBStateEncoder(nn.Module):
    """Concatenate RGB and state within each frame, then stack the history for the U-Net."""

    def __init__(
        self,
        rgb: dict[str, Any],
        state_dim: int,
        state_key: str,
        n_obs_steps: int,
        state_out_dim: int,
        state_dropout_prob: float,
    ) -> None:
        super().__init__()
        self.rgb_encoder = build_rgb_encoder(**rgb)
        self.state_encoder = StateEncoder(state_dim, state_out_dim, n_obs_steps, state_dropout_prob)
        self.state_key = state_key
        self.n_obs_steps = n_obs_steps
        self.out_dim = n_obs_steps * (self.rgb_encoder.out_dim + self.state_encoder.out_dim)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        rgb_features = self.rgb_encoder(obs["rgb"])
        state_features = self.state_encoder(obs[self.state_key])
        return rearrange(torch.cat((rgb_features, state_features), dim=-1), "(b t) d -> b (t d)", t=self.n_obs_steps)


class DiffusionPolicy(DenoisingPolicy):
    """Condition action diffusion on RGB and proprioceptive history."""

    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.obs_encoder = RGBStateEncoder(n_obs_steps=n_obs_steps, **encoder)
        model = ConditionalUnet1D(
            horizon=horizon, input_dim=action_dim, context_dim=self.obs_encoder.out_dim, **backbone
        )
        self.action_decoder = DiffusionDecoder(model, **decoder)

    def prepare_for_inference(self) -> None:
        self.obs_encoder.rgb_encoder.prepare_for_inference()


def initialize_dp(cfg: dict[str, Any], dataset: DemoDataset) -> nn.Module:
    """Save the RGB architecture so restoring a policy needs no external vision weights."""
    # Hydra has resolved the chosen backbone. Unused options must not affect experiment comparisons.
    del cfg["vision_options"]
    rgb_weights = cfg["initialization"]["rgb"]
    rgb = cfg["policy"]["encoder"]["rgb"]
    resolve_rgb_architecture(rgb, rgb_weights)

    if rgb_weights is not None and rgb["name"] != "resnet":
        # Only a fresh DINO run reads external weights. Keep them out of the saved architecture.
        policy_cfg = deepcopy(cfg["policy"])
        policy_cfg["encoder"]["rgb"]["weights"] = rgb_weights
        return initialize_policy(dict(cfg, policy=policy_cfg), dataset)

    # Building the pretrained torchvision model consumes RNG. Keep it after U-Net initialization.
    model = initialize_policy(cfg, dataset)
    if rgb_weights is not None:
        model.obs_encoder.rgb_encoder.load_pretrained(rgb_weights)
    return model
