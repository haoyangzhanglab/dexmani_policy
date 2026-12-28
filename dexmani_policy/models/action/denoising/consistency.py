"""ManiFlow consistency training and target times for Euler sampling."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.action.denoising.flow import (
    FlowDecoder,
    flow_matching_pair,
    linear_interpolate,
    sample_timesteps,
)

FlowTargets = tuple[Tensor, Tensor, Tensor, Tensor]  # x_t, t, target_t, v_target


class ConsistencyFlow(FlowDecoder):
    """Train a two-time velocity field with flow matching and an EMA consistency target."""

    def __init__(
        self,
        model: nn.Module,
        num_inference_steps: int,
        denoise_timesteps: int,
        flow_batch_ratio: float,
        t_sample_mode_for_flow: str,
        t_sample_mode_for_consistency: str,
        dt_sample_mode_for_consistency: str,
        target_t_sample_mode: str,
        action_repeat: int,
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        if not 0 < flow_batch_ratio < 1:
            raise ValueError("flow_batch_ratio must be between 0 and 1")
        if target_t_sample_mode not in {"relative", "absolute"}:
            raise ValueError("target_t_sample_mode must be either 'relative' or 'absolute'")

        self.flow_batch_ratio = flow_batch_ratio
        self.denoise_timesteps = denoise_timesteps
        self.t_sample_mode_for_flow = t_sample_mode_for_flow
        self.t_sample_mode_for_consistency = t_sample_mode_for_consistency
        self.dt_sample_mode_for_consistency = dt_sample_mode_for_consistency
        self.target_t_sample_mode = target_t_sample_mode

    def prepare_sampling(self, cond: Tensor, timesteps: Tensor) -> Callable[[Tensor, int], Tensor]:
        """Condition on a relative interval or the absolute end of each Euler step."""
        dt = 1.0 / len(timesteps)
        target_t = torch.full_like(timesteps, dt) if self.target_t_sample_mode == "relative" else timesteps + dt
        return self.model.prepare_sampling(cond, timesteps, target_t=target_t)

    def sample_flow_targets(self, actions: Tensor) -> FlowTargets:
        t = sample_timesteps(actions, self.t_sample_mode_for_flow, num_steps=self.denoise_timesteps)

        # Instantaneous velocity corresponds to a zero interval.
        target_t = torch.zeros_like(t) if self.target_t_sample_mode == "relative" else t
        noise = torch.randn_like(actions)
        x_t, v_target = flow_matching_pair(actions, noise, t)
        return x_t, t, target_t, v_target

    def sample_consistency_targets(self, actions: Tensor, cond: Tensor, ema_model: nn.Module) -> FlowTargets:
        """Match the EMA teacher's endpoint along the same noise-to-action path."""
        t = sample_timesteps(actions, self.t_sample_mode_for_consistency, num_steps=self.denoise_timesteps)
        dt = sample_timesteps(actions, self.dt_sample_mode_for_consistency, num_steps=self.denoise_timesteps)
        t_next = torch.clamp(t + dt, max=1.0)

        # The teacher still looks a full dt ahead when t_next is clipped.
        if self.target_t_sample_mode == "relative":
            target_t = ema_target_t = dt
        else:
            target_t = t_next
            ema_target_t = t_next + dt

        noise = torch.randn_like(actions)
        x_t = linear_interpolate(noise, actions, t)
        x_next = linear_interpolate(noise, actions, t_next)

        with torch.no_grad():
            v_ema = ema_model(x=x_next, timestep=t_next, target_t=ema_target_t, context=cond)

        # Choose v_target so the student reaches the teacher's predicted action at t=1.
        x1_ema = x_next + v_ema * (1.0 - t_next[:, None, None])
        displacement = x1_ema - x_t
        remaining = (1.0 - t[:, None, None]).clamp_min(1e-6)
        v_target = displacement / remaining
        return x_t, t, target_t, v_target

    def forward(self, cond: Tensor, actions: Tensor, *, ema_model: nn.Module) -> tuple[Tensor, dict[str, Tensor]]:
        batch_size = actions.shape[0]
        if batch_size < 2:
            raise ValueError("ConsistencyFlow needs at least two samples per batch to form both training groups")

        # Split by observation first so all noisy copies share the same training objective.
        n_flow_obs = max(1, min(batch_size - 1, int(batch_size * self.flow_batch_ratio)))
        actions = self.repeat_actions(cond, actions)
        n_flow_paths = n_flow_obs * self.action_repeat

        x_flow, t_flow, target_t_flow, v_flow = self.sample_flow_targets(actions[:n_flow_paths])
        x_cons, t_cons, target_t_cons, v_cons = self.sample_consistency_targets(
            actions[n_flow_paths:], cond[n_flow_obs:], ema_model
        )

        # Preserve observation order for the shared cross-attention keys and values.
        x_t = torch.cat((x_flow, x_cons))
        t = torch.cat((t_flow, t_cons))
        target_t = torch.cat((target_t_flow, target_t_cons))
        v_pred = self.model(x=x_t, timestep=t, target_t=target_t, context=cond)

        # Each objective contributes equally regardless of its share of the batch.
        loss_flow = F.mse_loss(v_pred[:n_flow_paths].float(), v_flow.float())
        loss_cons = F.mse_loss(v_pred[n_flow_paths:].float(), v_cons.float())
        return loss_flow + loss_cons, {"loss_flow": loss_flow, "loss_consistency": loss_cons}
