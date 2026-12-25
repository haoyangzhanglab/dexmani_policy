"""Diffusion Policy with RGB and proprioception."""

from typing import Any

import torch
from torch import nn

from dexmani_policy.models.action.backbones.unet1d import ConditionalUnet1D
from dexmani_policy.models.action.denoising.diffusion import DiffusionDecoder
from dexmani_policy.models.obs.proprio import StateEncoder
from dexmani_policy.models.obs.rgb.base import build_rgb_encoder
from dexmani_policy.policies.base import DenoisingPolicy


class RGBStateObsEncoder(nn.Module):
    """Flatten RGB and proprioceptive features into a global condition [B, T*D]."""

    def __init__(
        self, rgb: dict[str, Any], state_dim: int, state_key: str, n_obs_steps: int, state_out_dim: int
    ) -> None:
        super().__init__()
        self.rgb_encoder = build_rgb_encoder(**rgb)
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.state_key = state_key
        self.n_obs_steps = n_obs_steps
        self.out_dim = n_obs_steps * (self.rgb_encoder.out_dim + self.state_encoder.out_dim)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        obs_features = torch.cat((self.rgb_encoder(obs["rgb"]), self.state_encoder(obs[self.state_key])), dim=-1)
        return obs_features.unflatten(0, (-1, self.n_obs_steps)).flatten(1)


class DiffusionPolicy(DenoisingPolicy):
    """Condition action diffusion on a global feature vector from the full observation history."""

    encoder_class: type[nn.Module] = RGBStateObsEncoder
    supported_action_keys: tuple[str, ...] = ("action", "action_ee", "action_rotvec")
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
        self.obs_encoder = self.encoder_class(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = ConditionalUnet1D(
            horizon=horizon, input_dim=action_dim, context_dim=self.obs_encoder.out_dim, **backbone
        )
        self.action_decoder = DiffusionDecoder(action_backbone, **decoder)
