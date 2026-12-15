"""Diffusion policies with global RGB or point-cloud conditioning."""

import torch
from torch import nn

from dexmani_policy.model.conditional_unet1d import ConditionalUnet1D
from dexmani_policy.model.ddim import DDIMDecoder
from dexmani_policy.model.layers import StateEncoder
from dexmani_policy.model.vision.cordvip_encoder import CordViPEncoder
from dexmani_policy.model.vision.pointnet import DP3Encoder
from dexmani_policy.model.vision.rgb_encoder import build_rgb_encoder
from dexmani_policy.policy.base_policy import BasePolicy


class RGBStateEncoder(nn.Module):
    """Flatten RGB and proprioceptive features into a global condition [B, T*D]."""

    def __init__(
        self, rgb: dict, state_dim: int, state_key: str, n_obs_steps: int, state_out_dim: int,
    ) -> None:
        super().__init__()
        self.rgb_encoder = build_rgb_encoder(**rgb)
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.state_key = state_key
        self.n_obs_steps = n_obs_steps
        self.out_dim = n_obs_steps * (self.rgb_encoder.out_dim + self.state_encoder.out_dim)

    def forward(self, obs: dict) -> torch.Tensor:
        features = torch.cat((self.rgb_encoder(obs["rgb"]), self.state_encoder(obs[self.state_key])), dim=-1)
        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1)


class DiffusionPolicy(BasePolicy):
    encoder_class: type[nn.Module] = RGBStateEncoder
    supports_rtc = True
    supported_action_keys: tuple[str, ...] = ("action", "action_ee", "action_rotvec")

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        obs_encoder = self.encoder_class(n_obs_steps=n_obs_steps, **encoder)
        model = ConditionalUnet1D(horizon=horizon, input_dim=action_dim, context_dim=obs_encoder.out_dim, **backbone)
        action_decoder = DDIMDecoder(model, **decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)


class DP3Policy(DiffusionPolicy):
    encoder_class = DP3Encoder


class CordViPPolicy(DiffusionPolicy):
    encoder_class = CordViPEncoder
    supported_action_keys = ("action",)
    decay_all_encoder_params = True
    decay_all_decoder_params = True

    def __init__(self, *, action_dim: int, encoder: dict, **kwargs):
        if action_dim != 19 or encoder["pc_dim"] != 3:
            raise ValueError("CordViP uses XYZ and arm7+hand12 state/actions")
        super().__init__(action_dim=action_dim, encoder=encoder, **kwargs)
