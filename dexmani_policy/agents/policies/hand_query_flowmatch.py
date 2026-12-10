from __future__ import annotations

import math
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


class FutureQueryPredictor(nn.Module):
    def __init__(self, action_chunk_dim: int, query_dim: int, action_embed_dim: int, hidden_dim: int):
        super().__init__()
        self.action_encoder = build_mlp([action_chunk_dim, action_embed_dim, action_embed_dim], normalize=False)
        self.residual = build_mlp([2 * query_dim + action_embed_dim, hidden_dim, query_dim], normalize=False)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, q_prev, q_now, action_chunk):
        action = self.action_encoder(action_chunk.flatten(1))
        action = action.unsqueeze(1).expand(-1, q_now.size(1), -1)
        return q_now.detach() + self.residual(torch.cat((q_prev, q_now, action), dim=-1))


class HandQueryFlowMatch(Policy):
    """Flow-matching policy conditioned on geometry-aware, tactile-modulated hand queries."""

    required_identity_fields = frozenset({"point_cloud", "eef_pose", "fingertip_xyz", "finger_tactile_force"})
    supports_rtc = True
    supported_action_keys = ("action",)

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        action_dim: int,
        pc_dim: int,
        num_points: int,
        pc_encoder_config: dict | None,
        fps_random_config: dict | None,
        hand_position_num_bands: int,
        hand_position_scale: float,
        tactile_hidden_dim: int,
        tactile_force_scale: Sequence[float],
        tactile_residual_scale: float,
        geometry_num_heads: int,
        geometry_num_bands: int,
        geometry_scale: float,
        geometry_hidden_dim: int,
        n_layers: int,
        hidden_dim: int,
        n_head: int,
        mlp_ratio: float,
        p_drop_attn: float,
        timestep_embed_dim: int,
        num_inference_steps: int,
        qkv_bias: bool,
        qk_norm: bool,
        time_sample_mode: str,
        time_shift_alpha: float,
        factorized: bool,
        action_repeat: int,
        foresight_enabled: bool = False,
        foresight_action_embed_dim: int | None = None,
        foresight_hidden_dim: int | None = None,
        foresight_loss_weight: float = 0.0,
        foresight_force_loss_weight: float | None = None,
    ) -> None:
        if action_dim != 19:
            raise ValueError("HandQueryFlowMatch requires joint action=7+12")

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
        self.foresight_force_loss_weight = foresight_force_loss_weight or 0.0
        self.future_query_predictor = None
        self.future_force_head = None
        if foresight_enabled:
            if n_obs_steps < 2:
                raise ValueError("Future query prediction requires at least two observation frames")
            weights = (foresight_loss_weight, self.foresight_force_loss_weight)
            if any(not math.isfinite(w) or w < 0 for w in weights):
                raise ValueError("Foresight loss weights must be finite and nonnegative")
            if not any(weights):
                raise ValueError("Set foresight_enabled=false when both foresight loss weights are zero")
            if not foresight_action_embed_dim or not foresight_hidden_dim:
                raise ValueError("Foresight requires positive action embedding and hidden dimensions")
            self.future_query_predictor = FutureQueryPredictor(
                n_action_steps * action_dim, obs_encoder.out_dim, foresight_action_embed_dim, foresight_hidden_dim,
            )
            if self.foresight_force_loss_weight > 0:
                self.future_force_head = nn.Linear(obs_encoder.out_dim, 3)
                nn.init.zeros_(self.future_force_head.weight)
                nn.init.zeros_(self.future_force_head.bias)

    @property
    def requires_ema_for_loss(self) -> bool:
        return self.future_query_predictor is not None and self.foresight_loss_weight > 0

    def forward(self, batch, *, log_metrics=True, ema_agent=None):
        condition = self._encode_obs(batch["obs"])
        target = self._encode_actions(batch["action"])
        loss_fm, metrics = self.action_decoder.compute_loss(condition, target, log_metrics=log_metrics)
        if self.future_query_predictor is None:
            return loss_fm, metrics

        history = condition.unflatten(1, (self.n_obs_steps, self.obs_encoder.hand_encoder.num_queries))
        start = self.action_start_index
        chunk = target[:, start:start + self.n_action_steps]
        prediction = self.future_query_predictor(history[:, -2], history[:, -1], chunk)
        loss = loss_fm
        if self.foresight_loss_weight > 0:
            if ema_agent is None or ema_agent.obs_encoder.training:
                raise ValueError("Future query supervision requires an EMA observation encoder in eval mode")
            with torch.no_grad():
                future = ema_agent.obs_encoder.encode_frames(batch["future_obs"])
            loss_fq = (1 - F.cosine_similarity(prediction.float(), future.float(), dim=-1)).mean()
            loss = torch.add(loss, loss_fq, alpha=self.foresight_loss_weight)
            if log_metrics:
                metrics["loss_fq"] = loss_fq.detach()
        if self.future_force_head is not None:
            # Query zero belongs to the wrist. The remaining five share a readout in each pad's local frame.
            force = self.future_force_head(prediction[:, 1:]).float()
            target_force = batch["future_obs"]["finger_tactile_force"].float()
            loss_force = F.smooth_l1_loss(force, target_force, beta=0.02)
            loss = torch.add(loss, loss_force, alpha=self.foresight_force_loss_weight)
            if log_metrics:
                metrics.update(loss_force=loss_force.detach(), force_mae=(force.detach() - target_force).abs().mean())
        if log_metrics:
            metrics.update(loss_fm=metrics["loss"], loss=loss.detach())
        return loss, metrics

    def optimizer_groups(self, lr, obs_lr, weight_decay, obs_weight_decay):
        groups = super().optimizer_groups(lr, obs_lr, weight_decay, obs_weight_decay)
        if self.future_query_predictor is not None:
            groups += parameter_groups(self.future_query_predictor, lr=lr, weight_decay=weight_decay)
        if self.future_force_head is not None:
            groups += parameter_groups(self.future_force_head, lr=lr, weight_decay=weight_decay)
        return groups
