"""ManiFlow with a two-time velocity field and an EMA teacher."""

import torch
from torch import nn

from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency_flow import ConsistencyFlow
from dexmani_policy.models.layers import StateEncoder
from dexmani_policy.models.obs.pointcloud.pointnet import PointNetTokenEncoder
from dexmani_policy.models.obs.pointcloud.sampling import subsample_points
from dexmani_policy.policies.base import DenoisingPolicy


class PointTokenObsEncoder(nn.Module):
    """Condition each point on its frame state, preserving [B, T*N, D] tokens."""

    def __init__(
        self, pc_dim: int, state_dim: int, num_points: int, n_obs_steps: int,
        state_out_dim: int, pc_out_dim: int,
        fps_random_start: bool, state_key: str,
    ) -> None:
        super().__init__()
        self.pc_encoder = PointNetTokenEncoder(pc_dim, pc_out_dim)
        self.state_key = state_key
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_start = fps_random_start

        self.out_dim = self.pc_encoder.out_dim + self.state_encoder.out_dim

    def forward(self, obs: dict) -> torch.Tensor:
        pc = subsample_points(
            obs["point_cloud"], self.num_points, random_start=self.training and self.fps_random_start,
        )

        point_tokens = self.pc_encoder(pc)
        state = self.state_encoder(obs[self.state_key]).unsqueeze(1)
        obs_tokens = torch.cat((point_tokens, state.expand(-1, point_tokens.shape[1], -1)), dim=-1)
        return obs_tokens.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


class ManiFlowPolicy(DenoisingPolicy):
    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True
    requires_ema_for_loss = True  # ConsistencyFlow uses the EMA decoder as its teacher.

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.obs_encoder = PointTokenObsEncoder(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = ConsistencyDiTX(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim, **backbone,
        )
        self.action_decoder = ConsistencyFlow(action_backbone, **decoder)

    def compute_loss(self, batch: dict, *, ema_model: "ManiFlowPolicy"):
        cond = self.encode_obs(batch["obs"])
        normalized_actions = self.normalize_actions(batch["action"])
        return self.action_decoder.compute_loss(cond, normalized_actions, ema_decoder=ema_model.action_decoder)
