from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.unet1d import ConditionalUNet1D
from dexmani_policy.agents.action_decoders.diffusion import Diffusion
from dexmani_policy.agents.obs_encoder.proprio import StateEncoder
from dexmani_policy.agents.obs_encoder.rgb.build import build_rgb_encoder
from dexmani_policy.agents.policies.diffusion import DiffusionPolicy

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
        state_out_dim: int = 64,
        rgb_backbone_config: dict | None = None,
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

    @property
    def effective_config(self):
        return {"rgb_backbone_config": {
            **self.rgb_encoder.effective_config, **self.image_processor.config,
        }}

    def forward(self, obs: dict) -> torch.Tensor:
        rgb = self.image_processor.process_images(obs["rgb"])

        features = torch.cat(
            [
                self.rgb_encoder(rgb)["global_token"],
                self.state_encoder(obs[self.state_key]),
            ],
            dim=-1,
        )
        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1)


class DP(DiffusionPolicy):
    supports_rtc = True
    supported_action_keys = ("action", "action_ee", "action_rotvec")

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        action_dim: int,
        rgb_backbone_name: Literal["resnet", "dino", "dinov3", "siglip"],
        state_dim: int,
        state_key: str,
        state_out_dim: int = 64,
        rgb_backbone_config: dict | None = None,
        diffusion_step_embed_dim: int = 256,
        down_dims: tuple[int, ...] = (256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
        num_training_steps: int = 100,
        num_inference_steps: int = 10,
        prediction_type: str = "sample",
        cond_predict_scale: bool = True,
        clip_sample: bool = True,
        center_rotvec: bool = False,
        action_repeat: int = 1,
    ) -> None:
        obs_encoder = DPEncoder(
            rgb_backbone_name,
            state_dim,
            state_key,
            n_obs_steps,
            state_out_dim,
            rgb_backbone_config=rgb_backbone_config,
        )

        backbone = ConditionalUNet1D(
            horizon=horizon,
            input_dim=action_dim,
            context_dim=obs_encoder.out_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale,
        )

        action_decoder = Diffusion(
            backbone,
            num_training_steps,
            num_inference_steps,
            prediction_type,
            clip_sample=clip_sample,
            action_repeat=action_repeat,
        )

        super().__init__(
            obs_encoder,
            action_decoder,
            horizon,
            n_obs_steps,
            n_action_steps,
            action_dim,
            center_rotvec=center_rotvec,
        )
