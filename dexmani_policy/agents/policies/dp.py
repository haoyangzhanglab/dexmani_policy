from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.unet1d import ConditionalUNet1D
from dexmani_policy.agents.action_decoders.diffusion import Diffusion
from dexmani_policy.agents.obs_encoder.proprio import StateEncoder
from dexmani_policy.agents.obs_encoder.rgb.build import build_rgb_encoder
from dexmani_policy.agents.policies.base import Policy

if TYPE_CHECKING:
    from dexmani_policy.agents.obs_encoder.rgb.resnet import ResNetEncoder
    from dexmani_policy.agents.obs_encoder.rgb.vit import ViTEncoder


class DPEncoder(nn.Module):
    def __init__(
        self,
        rgb_backbone_name: Literal["resnet", "dino", "dinov3", "siglip"],
        state_dim: int,
        state_key: str,
        n_obs_steps: int,
        state_out_dim: int,
        rgb_backbone_config: dict,
    ) -> None:
        super().__init__()
        self.rgb_encoder: ResNetEncoder | ViTEncoder
        self.rgb_encoder, self.image_processor = build_rgb_encoder(
            rgb_backbone_name, config=rgb_backbone_config
        )
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.state_key = state_key
        self.n_obs_steps = n_obs_steps
        self.out_dim = n_obs_steps * (self.rgb_encoder.out_dim + self.state_encoder.out_dim)

    def forward(self, obs: dict) -> torch.Tensor:
        rgb = self.image_processor.process_images(obs["rgb"])

        features = torch.cat(
            [
                self.rgb_encoder(rgb),
                self.state_encoder(obs[self.state_key]),
            ],
            dim=-1,
        )
        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1)


class DP(Policy):
    encoder_class: type[nn.Module] = DPEncoder
    supports_rtc = True
    supported_action_keys: tuple[str, ...] = ("action", "action_ee", "action_rotvec")

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        obs_encoder = self.encoder_class(n_obs_steps=n_obs_steps, **encoder)
        model = ConditionalUNet1D(horizon=horizon, input_dim=action_dim, context_dim=obs_encoder.out_dim, **backbone)
        action_decoder = Diffusion(model, **decoder)
        super().__init__(
            obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim, center_rotvec=center_rotvec,
        )
