from __future__ import annotations

import torch
from torch import nn

from dexmani_policy.agents.obs_encoder.pointcloud.ops import preprocess_point_cloud
from dexmani_policy.agents.obs_encoder.pointcloud.pointnet import (
    MultiStagePointNet,
    PointNet,
)
from dexmani_policy.agents.obs_encoder.proprio import StateEncoder
from dexmani_policy.agents.policies.dp import DP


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
        fps_random_start: bool,
    ) -> None:
        super().__init__()
        pointnet = {"dp3": PointNet, "idp3": MultiStagePointNet}[encoder_type]
        self.pc_encoder = pointnet(input_channels=pc_dim, output_channels=pc_out_dim)
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.state_key = state_key
        self.pc_dim = pc_dim
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_start = fps_random_start
        self.out_dim = n_obs_steps * (self.pc_encoder.out_dim + self.state_encoder.out_dim)

    def forward(self, obs: dict) -> torch.Tensor:
        pc = preprocess_point_cloud(
            obs["point_cloud"][..., :self.pc_dim],
            self.num_points,
            random_start=self.training and self.fps_random_start,
        )
        features = torch.cat((self.pc_encoder(pc), self.state_encoder(obs[self.state_key])), dim=-1)
        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1)


class DP3(DP):
    encoder_class = DP3Encoder
