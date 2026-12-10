from __future__ import annotations

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.unet1d import ConditionalUNet1D
from dexmani_policy.agents.action_decoders.diffusion import Diffusion
from dexmani_policy.agents.obs_encoder.pointcloud.ops import preprocess_point_cloud
from dexmani_policy.agents.obs_encoder.pointcloud.pointnet import (
    MultiStagePointNet,
    PointNet,
)
from dexmani_policy.agents.obs_encoder.proprio import StateEncoder
from dexmani_policy.agents.policies.base import Policy


class DP3Encoder(nn.Module):
    def __init__(
        self,
        encoder_type: str,
        pc_dim: int,
        pc_out_dim: int,
        state_dim: int,
        state_key: str,
        num_points: int,
        n_obs_steps: int,
        state_out_dim: int,
        fps_random_config: dict | None,
    ) -> None:
        super().__init__()
        self.pc_encoder: PointNet | MultiStagePointNet
        if encoder_type == "dp3":
            self.pc_encoder = PointNet(input_channels=pc_dim, output_channels=pc_out_dim)
        elif encoder_type == "idp3":
            self.pc_encoder = MultiStagePointNet(input_channels=pc_dim, output_channels=pc_out_dim)
        else:
            raise ValueError(f"encoder_type must be 'dp3' or 'idp3', got {encoder_type!r}")
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.state_key = state_key
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_config = fps_random_config or {}
        self.out_dim = n_obs_steps * (self.pc_encoder.out_dim + self.state_encoder.out_dim)

    def forward(self, obs: dict) -> torch.Tensor:
        pc = preprocess_point_cloud(
            obs["point_cloud"],
            self.num_points,
            self.fps_random_config,
            training=self.training,
        )
        features = torch.cat(
            [
                self.pc_encoder(pc),
                self.state_encoder(obs[self.state_key]),
            ],
            dim=-1,
        )
        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1)


class DP3(Policy):
    supports_rtc = True
    supported_action_keys = ("action", "action_ee", "action_rotvec")

    def __init__(
        self, horizon: int, n_obs_steps: int, n_action_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        obs_encoder = DP3Encoder(n_obs_steps=n_obs_steps, **encoder)
        model = ConditionalUNet1D(horizon=horizon, input_dim=action_dim, context_dim=obs_encoder.out_dim, **backbone)
        action_decoder = Diffusion(model, **decoder)
        super().__init__(
            obs_encoder, action_decoder, horizon, n_obs_steps, n_action_steps, action_dim, center_rotvec=center_rotvec,
        )
