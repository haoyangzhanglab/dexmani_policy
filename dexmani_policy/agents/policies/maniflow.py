import torch
from torch import nn

from dexmani_policy.agents.backbones.ditx import ConsistencyDiTX
from dexmani_policy.agents.decoders.consistency import ConsistencyFlow
from dexmani_policy.agents.encoders.pointcloud.pointnet import DensePointNet
from dexmani_policy.agents.encoders.pointcloud.sampling import subsample_points
from dexmani_policy.agents.layers import StateEncoder
from dexmani_policy.agents.policies.base import Policy


class ManiFlowEncoder(nn.Module):
    """Condition each point on its frame state, preserving [B, T*N, D] tokens."""

    def __init__(
        self, pc_dim: int, state_dim: int, num_points: int, n_obs_steps: int,
        state_out_dim: int, pc_encoder_config: dict | None,
        fps_random_start: bool, state_key: str,
    ) -> None:
        super().__init__()
        self.pc_encoder = DensePointNet(input_channels=pc_dim, **(pc_encoder_config or {}))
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
        features = torch.cat((point_tokens, state.expand(-1, point_tokens.shape[1], -1)), dim=-1)
        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


class ManiFlow(Policy):
    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True
    requires_ema_for_loss = True  # ConsistencyFlow uses the EMA decoder as its teacher.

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
        condition = self.encode_obs(batch["obs"])
        target = self.encode_actions(batch["action"])
        return self.action_decoder.compute_loss(condition, target, ema_decoder=ema_decoder, log_metrics=log_metrics)
