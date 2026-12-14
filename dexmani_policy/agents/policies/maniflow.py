from __future__ import annotations

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.ditx import ConsistencyDiTX
from dexmani_policy.agents.action_decoders.flow import ConsistencyFlow
from dexmani_policy.agents.obs_encoder.pointcloud.ops import preprocess_point_cloud
from dexmani_policy.agents.obs_encoder.pointcloud.pointnet import PointNetDense
from dexmani_policy.agents.obs_encoder.proprio import StateEncoder
from dexmani_policy.agents.policies.base import Policy


class ManiFlowEncoder(nn.Module):
    """Dense XYZRGB and state tokens in frame-major order [B,T*N,D]."""

    def __init__(
        self,
        pc_dim: int,
        state_dim: int,
        num_points: int,
        n_obs_steps: int,
        state_out_dim: int,
        pc_encoder_config: dict | None,
        fps_random_start: bool,
        state_key: str,
    ) -> None:
        super().__init__()
        self.pc_encoder = PointNetDense(input_channels=pc_dim, **(pc_encoder_config or {}))
        self.state_key = state_key
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_start = fps_random_start

        self.out_dim = self.pc_encoder.out_dim + self.state_encoder.out_dim

    def forward(self, obs: dict) -> torch.Tensor:
        pc = preprocess_point_cloud(
            obs["point_cloud"], self.num_points, random_start=self.training and self.fps_random_start,
        )

        pc_features = self.pc_encoder(pc)

        state_features = self.state_encoder(obs[self.state_key])
        state_features = state_features.unsqueeze(1).expand(-1, pc_features.size(1), -1)
        features = torch.cat([pc_features, state_features], dim=-1)

        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


class ManiFlow(Policy):
    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True
    requires_ema_for_loss = True

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        obs_encoder = ManiFlowEncoder(n_obs_steps=n_obs_steps, **encoder)
        model = ConsistencyDiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_encoder.out_dim,
            **backbone,
        )
        action_decoder = ConsistencyFlow(model, **decoder)
        super().__init__(obs_encoder, action_decoder, horizon, n_obs_steps, center_rotvec=center_rotvec)

    def forward(self, batch: dict, *, log_metrics: bool = True, ema_decoder: ConsistencyFlow | None = None):
        return self.action_decoder.compute_loss(
            self.encode_obs(batch["obs"]), self.encode_actions(batch["action"]),
            ema_decoder=ema_decoder, log_metrics=log_metrics,
        )
