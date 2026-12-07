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
from dexmani_policy.common.config import positive_int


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
        foresight_action_embed_dim: int = 128,
        foresight_hidden_dim: int = 256,
        foresight_loss_weight: float = 0.05,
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
        self.foresight_action_embed_dim = foresight_action_embed_dim
        self.foresight_hidden_dim = foresight_hidden_dim
        self.foresight_loss_weight = foresight_loss_weight
        self.foresight_force_loss_weight = foresight_force_loss_weight
        self.future_query_predictor = None
        self.future_force_head = None
        if foresight_enabled:
            if n_obs_steps < 2:
                raise ValueError("Future query prediction requires at least two observation frames")
            if not math.isfinite(foresight_loss_weight) or foresight_loss_weight < 0:
                raise ValueError("foresight_loss_weight must be finite and nonnegative")
            self.future_query_predictor = FutureQueryPredictor(
                n_action_steps * action_dim, obs_encoder.out_dim,
                positive_int(foresight_action_embed_dim, "foresight_action_embed_dim"),
                positive_int(foresight_hidden_dim, "foresight_hidden_dim"),
            )
        if foresight_force_loss_weight is not None:
            if not foresight_enabled or not math.isfinite(foresight_force_loss_weight) or foresight_force_loss_weight < 0:
                raise ValueError("Future force supervision requires foresight and a finite nonnegative weight")
            self.future_force_head = nn.Linear(obs_encoder.out_dim, 3)
            nn.init.zeros_(self.future_force_head.weight)
            nn.init.zeros_(self.future_force_head.bias)

    @property
    def effective_config(self) -> dict:
        return {
            **super().effective_config,
            "foresight_enabled": self.future_query_predictor is not None,
            "foresight_action_embed_dim": self.foresight_action_embed_dim,
            "foresight_hidden_dim": self.foresight_hidden_dim,
            "foresight_loss_weight": self.foresight_loss_weight,
            "foresight_force_loss_weight": self.foresight_force_loss_weight,
        }

    def training_microbatches(self, batches, ema_agent):
        options = {"ema_obs_encoder": ema_agent.obs_encoder} if self.future_query_predictor is not None else {}
        for batch in batches:
            yield batch, options

    def compute_loss(self, batch, *, log_metrics=True, ema_obs_encoder=None):
        condition = self._encode_obs(batch["obs"])
        target = self._encode_actions(batch["action"])
        loss_fm, metrics = self.action_decoder.compute_loss(condition, target, log_metrics=log_metrics)
        if self.future_query_predictor is None:
            return loss_fm, metrics

        if ema_obs_encoder is None or ema_obs_encoder.training:
            raise ValueError("Future query prediction requires an EMA observation encoder in eval mode")
        history = condition.unflatten(1, (self.n_obs_steps, self.obs_encoder.hand_encoder.num_queries))
        start = self.action_start_index
        chunk = target[:, start:start + self.n_action_steps]
        prediction = self.future_query_predictor(history[:, -2], history[:, -1], chunk)
        with torch.no_grad():
            future = ema_obs_encoder.encode_frames(batch["future_obs"])
        loss_fq = (1 - F.cosine_similarity(prediction.float(), future.float(), dim=-1)).mean()
        loss = torch.add(loss_fm, loss_fq, alpha=self.foresight_loss_weight)
        if self.future_force_head is not None:
            # Query zero belongs to the wrist. The remaining five share a readout in each pad's local frame.
            force = self.future_force_head(prediction[:, 1:]).float()
            target_force = batch["future_obs"]["finger_tactile_force"].float()
            loss_force = F.smooth_l1_loss(force, target_force, beta=0.02)
            loss = torch.add(loss, loss_force, alpha=self.foresight_force_loss_weight)
            if log_metrics:
                metrics.update(loss_force=loss_force.detach(), force_mae=(force.detach() - target_force).abs().mean())
        if log_metrics:
            metrics.update(loss=loss.detach(), loss_fm=loss_fm.detach(), loss_fq=loss_fq.detach())
        return loss, metrics

    def optimizer_groups(self, lr, obs_lr, weight_decay, obs_weight_decay):
        groups = super().optimizer_groups(lr, obs_lr, weight_decay, obs_weight_decay)
        if self.future_query_predictor is not None:
            groups += parameter_groups(self.future_query_predictor, lr=lr, weight_decay=weight_decay)
        if self.future_force_head is not None:
            groups += parameter_groups(self.future_force_head, lr=lr, weight_decay=weight_decay)
        return groups
