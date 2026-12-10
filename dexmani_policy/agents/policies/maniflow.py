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
        fps_random_config: dict | None,
    ) -> None:
        super().__init__()
        self.pc_encoder = PointNetDense(input_channels=pc_dim, **(pc_encoder_config or {}))
        self.state_encoder = StateEncoder(state_dim, state_out_dim)
        self.num_points = num_points
        self.n_obs_steps = n_obs_steps
        self.fps_random_config = fps_random_config or {}

        self.out_dim = self.pc_encoder.out_dim + self.state_encoder.out_dim

    def forward(self, obs: dict) -> torch.Tensor:
        pc = preprocess_point_cloud(
            obs["point_cloud"],
            self.num_points,
            self.fps_random_config,
            training=self.training,
        )

        pc_features = self.pc_encoder(pc)

        state_features = self.state_encoder(obs["joint_state"])
        state_features = state_features.unsqueeze(1).expand(-1, pc_features.size(1), -1)
        features = torch.cat([pc_features, state_features], dim=-1)

        return features.unflatten(0, (-1, self.n_obs_steps)).flatten(1, 2)


class ManiFlow(Policy):
    supports_rtc = True

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        action_dim: int,
        pc_dim: int,
        state_dim: int,
        num_points: int,
        state_out_dim: int,
        pc_encoder_config: dict | None,
        fps_random_config: dict | None,
        timestep_embed_dim: int,
        target_t_embed_dim: int,
        n_layers: int,
        hidden_dim: int,
        n_head: int,
        mlp_ratio: float,
        p_drop_attn: float,
        qkv_bias: bool,
        qk_norm: bool,
        num_inference_steps: int,
        denoise_timesteps: int,
        flow_batch_ratio: float,
        t_sample_mode_for_flow: str,
        t_sample_mode_for_consistency: str,
        dt_sample_mode_for_consistency: str,
        target_t_sample_mode: str,
        action_repeat: int,
    ) -> None:

        obs_encoder = ManiFlowEncoder(
            pc_dim=pc_dim,
            state_dim=state_dim,
            num_points=num_points,
            n_obs_steps=n_obs_steps,
            state_out_dim=state_out_dim,
            pc_encoder_config=pc_encoder_config,
            fps_random_config=fps_random_config,
        )

        backbone = ConsistencyDiTX(
            horizon=horizon,
            action_dim=action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=obs_encoder.out_dim,
            timestep_embed_dim=timestep_embed_dim,
            target_t_embed_dim=target_t_embed_dim,
            n_layers=n_layers,
            hidden_dim=hidden_dim,
            n_head=n_head,
            mlp_ratio=mlp_ratio,
            p_drop_attn=p_drop_attn,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
        )

        action_decoder = ConsistencyFlow(
            model=backbone,
            num_inference_steps=num_inference_steps,
            action_repeat=action_repeat,
            denoise_timesteps=denoise_timesteps,
            flow_batch_ratio=flow_batch_ratio,
            t_sample_mode_for_flow=t_sample_mode_for_flow,
            t_sample_mode_for_consistency=t_sample_mode_for_consistency,
            dt_sample_mode_for_consistency=dt_sample_mode_for_consistency,
            target_t_sample_mode=target_t_sample_mode,
        )

        super().__init__(
            obs_encoder=obs_encoder,
            action_decoder=action_decoder,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            action_dim=action_dim,
        )
