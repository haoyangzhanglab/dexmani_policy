from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import open_dict
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.unet1d import ConditionalUNet1D
from dexmani_policy.agents.action_decoders.diffusion import Diffusion
from dexmani_policy.agents.obs_encoder.interaction.correspondence import (
    ContactCoordinationEncoder,
)
from dexmani_policy.agents.policies.base import Policy, module_parameter_group


class CordViPEncoder(nn.Module):
    def __init__(self, n_obs_steps):
        super().__init__()
        self.interaction_encoder = ContactCoordinationEncoder()
        self.n_obs_steps = n_obs_steps

    @property
    def out_dim(self) -> int:
        return self.n_obs_steps * self.interaction_encoder.out_dim

    def forward(self, obs):
        sequence = {
            key: value.unflatten(0, (-1, self.n_obs_steps))
            for key, value in obs.items()
        }
        return torch.cat(self.interaction_encoder(sequence), dim=-1).flatten(1)


class CordViP(Policy):
    supports_rtc = True
    supported_action_keys = ("action",)

    @classmethod
    def build_for_training(cls, cfg, dataset, field_dims):
        from dexmani_policy.training.initialization import (
            create_policy,
            initialize_policy,
        )

        model = create_policy(cfg)
        source = cfg.initialization.encoder
        if source is None:
            return initialize_policy(model, cfg, dataset, field_dims)

        prior = torch.load(Path(source).expanduser(), map_location="cpu", weights_only=True)
        model.obs_encoder.interaction_encoder.load_state_dict(prior["encoder_state"], strict=True)
        state = prior["normalizer_state"]
        affines = {}
        # Reuse the normalization coordinate system in which the encoder was trained.
        with open_dict(cfg.normalization):
            for key in ("hand_pointcloud", "object_pointcloud", "joint_state"):
                mode = prior["normalization"][key]
                cfg.normalization[key] = mode
                if mode != "identity":
                    affines[key] = {name: state[f"fields.{key}.{name}"] for name in ("scale", "offset")}
        return initialize_policy(model, cfg, dataset, field_dims, inherited_affines=affines)

    def __init__(
        self,
        horizon: int = 16,
        n_obs_steps: int = 3,
        n_action_steps: int = 8,
        action_dim: int = 19,
        down_dims: tuple[int, ...] = (512, 1024, 2048),
        diffusion_step_embed_dim: int = 64,
        kernel_size: int = 5,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
        num_training_steps: int = 100,
        num_inference_steps: int = 10,
        prediction_type: str = "sample",
        clip_sample: bool = True,
        action_repeat: int = 1,
    ) -> None:
        if action_dim != 19:
            raise ValueError("CordViP uses XYZ and arm7+hand12 state/actions")

        obs_encoder = CordViPEncoder(n_obs_steps)

        backbone = ConditionalUNet1D(
            action_dim, obs_encoder.out_dim, diffusion_step_embed_dim,
            down_dims, kernel_size, n_groups, cond_predict_scale, horizon=horizon,
        )

        decoder = Diffusion(
            backbone, num_training_steps, num_inference_steps, prediction_type, clip_sample,
            action_repeat=action_repeat,
        )

        super().__init__(obs_encoder, decoder, horizon, n_obs_steps, n_action_steps, action_dim)

    def optimizer_groups(self, lr, obs_lr, weight_decay, obs_weight_decay):
        return [
            module_parameter_group(self.action_decoder, lr=lr, weight_decay=weight_decay),
            module_parameter_group(self.obs_encoder, lr=obs_lr, weight_decay=obs_weight_decay),
        ]
