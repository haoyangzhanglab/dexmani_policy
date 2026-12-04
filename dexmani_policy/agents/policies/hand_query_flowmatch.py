from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.agents.action_decoders.ditx_flow import build_ditx_flow
from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.agents.obs_encoder.hand_query import (
    GeometryAwareHandQueryObservationEncoder,
)
from dexmani_policy.agents.policies.base import Policy, parameter_groups


class FutureForcePredictor(nn.Module):
    def __init__(self, query_dim: int, action_chunk_dim: int, action_embed_dim: int, hidden_dim: int):
        super().__init__()
        self.action_encoder = build_mlp([action_chunk_dim, hidden_dim, action_embed_dim], normalize=False)
        self.force_head = build_mlp([3 * query_dim + action_embed_dim, hidden_dim, 3], normalize=False)

    def forward(self, queries: torch.Tensor, action_chunk: torch.Tensor) -> torch.Tensor:
        # Each observation contributes one wrist query followed by five finger queries.
        _, previous_fingers, wrist, fingers = queries.split((1, 5, 1, 5), dim=1)
        action = self.action_encoder(action_chunk.flatten(1))
        action = action.unsqueeze(1).expand(-1, fingers.size(1), -1)
        features = torch.cat((previous_fingers, fingers, wrist.expand_as(fingers), action), dim=-1)
        return self.force_head(features)


class HandQueryFlowMatch(Policy):
    """Flow-matching policy conditioned on geometry-aware, tactile-modulated hand queries."""

    required_identity_fields = frozenset({"point_cloud", "eef_pose", "fingertip_xyz"})
    supports_rtc = True
    supported_action_keys = ("action",)

    def __init__(
        self,
        horizon: int = 16,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        action_dim: int = 19,
        pc_dim: int = 3,
        num_points: int = 1024,
        pc_encoder_config: dict | None = None,
        fps_random_config: dict | None = None,
        hand_position_num_bands: int = 4,
        hand_position_scale: float = 0.10,
        tactile_hidden_dim: int = 64,
        tactile_force_scale: Sequence[float] = (1.0, 1.0, 1.0),
        tactile_residual_scale: float = 0.1,
        geometry_num_heads: int = 8,
        geometry_num_bands: int = 4,
        geometry_scale: float = 0.10,
        geometry_hidden_dim: int = 64,
        n_layers: int = 6,
        hidden_dim: int = 768,
        n_head: int = 8,
        mlp_ratio: float = 4.0,
        p_drop_attn: float = 0.1,
        timestep_embed_dim: int = 128,
        num_inference_steps: int = 10,
        qkv_bias: bool = False,
        qk_norm: bool = True,
        time_sample_mode: str = "beta",
        time_shift_alpha: float = 3.0,
        factorized: bool = False,
        action_repeat: int = 4,
        foresight_enabled: bool = False,
        foresight_loss_weight: float = 0.05,
        foresight_action_embed_dim: int = 128,
        foresight_hidden_dim: int = 128,
        foresight_smooth_l1_beta: float = 0.1,
    ) -> None:
        if action_dim != 19:
            raise ValueError("HandQueryFlowMatch requires joint action=7+12")
        if foresight_enabled and n_obs_steps != 2:
            raise ValueError("HQ-Foresight requires two observation steps")

        obs_encoder = GeometryAwareHandQueryObservationEncoder(
            pc_dim=pc_dim,
            num_points=num_points,
            n_obs_steps=n_obs_steps,
            pc_encoder_config=pc_encoder_config,
            fps_random_config=fps_random_config,
            hand_position_num_bands=hand_position_num_bands,
            hand_position_scale=hand_position_scale,
            tactile_hidden_dim=tactile_hidden_dim,
            tactile_force_scale=tactile_force_scale,
            tactile_residual_scale=tactile_residual_scale,
            geometry_num_heads=geometry_num_heads,
            geometry_num_bands=geometry_num_bands,
            geometry_scale=geometry_scale,
            geometry_hidden_dim=geometry_hidden_dim,
        )

        action_decoder = build_ditx_flow(
            horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_encoder.out_dim,
            hidden_dim=hidden_dim, n_layers=n_layers, n_head=n_head, mlp_ratio=mlp_ratio,
            p_drop_attn=p_drop_attn, timestep_embed_dim=timestep_embed_dim, qkv_bias=qkv_bias, qk_norm=qk_norm,
            factorized=factorized, num_inference_steps=num_inference_steps, action_repeat=action_repeat,
            time_sample_mode=time_sample_mode, time_shift_alpha=time_shift_alpha,
        )
        super().__init__(
            obs_encoder=obs_encoder,
            action_decoder=action_decoder,
            horizon=horizon,
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            action_dim=action_dim,
        )
        self.foresight_loss_weight = foresight_loss_weight
        self.foresight_smooth_l1_beta = foresight_smooth_l1_beta
        self.future_force_predictor = FutureForcePredictor(
            obs_encoder.out_dim, n_action_steps * action_dim, foresight_action_embed_dim, foresight_hidden_dim
        ) if foresight_enabled else None

    def compute_loss(self, batch: dict, *, log_metrics: bool = True, **kwargs) -> tuple[torch.Tensor, dict]:
        queries = self._encode_obs(batch["obs"])
        actions = self._encode_actions(batch["action"])
        loss_rf, metrics = self.action_decoder.compute_loss(queries, actions, log_metrics=log_metrics, **kwargs)
        if self.future_force_predictor is None:
            return loss_rf, metrics

        start = self.action_start_index
        prediction = self.future_force_predictor(queries, actions[:, start : start + self.n_action_steps])
        loss_fcp = F.smooth_l1_loss(
            prediction.float(), batch["future_finger_tactile_force"].float(), beta=self.foresight_smooth_l1_beta
        )
        loss = torch.add(loss_rf, loss_fcp, alpha=self.foresight_loss_weight)
        if log_metrics:
            metrics.update(loss_rf=metrics["loss"], loss_fcp=loss_fcp.detach(), loss=loss.detach())
        return loss, metrics

    def optimizer_groups(
        self, lr: float, obs_lr: float, weight_decay: float, obs_weight_decay: float
    ) -> list[dict]:
        groups = super().optimizer_groups(lr, obs_lr, weight_decay, obs_weight_decay)
        if self.future_force_predictor is not None:
            groups.extend(parameter_groups(self.future_force_predictor, lr=lr, weight_decay=weight_decay))
        return groups
