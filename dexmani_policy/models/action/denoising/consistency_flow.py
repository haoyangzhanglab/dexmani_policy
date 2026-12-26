"""ManiFlow consistency training and target times for Euler sampling."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from .flow import FlowDecoder, flow_matching_pair, linear_interpolate, sample_timesteps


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

    def prepare_sampling(
        self, cond: torch.Tensor, timesteps: torch.Tensor
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        """Condition on a relative interval or the absolute end of each Euler step."""
        dt = 1.0 / len(timesteps)
        target_t = torch.full_like(timesteps, dt) if self.target_t_sample_mode == "relative" else timesteps + dt
        return self.model.prepare_sampling(cond, timesteps, target_t=target_t)

    def sample_flow_targets(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = sample_timesteps(actions, self.t_sample_mode_for_flow, num_steps=self.denoise_timesteps)
        target_t = torch.zeros_like(t) if self.target_t_sample_mode == "relative" else t
        x_t, velocity = flow_matching_pair(actions, torch.randn_like(actions), t)
        return x_t, t, target_t, velocity

    def sample_consistency_targets(
        self, actions: torch.Tensor, cond: torch.Tensor, ema_model: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Match the endpoint predicted by the EMA teacher at a later flow time.

        Both samples use the same noise and demonstration. Return the student
        input, current time, target time embedding input and target velocity.
        """
        t = sample_timesteps(actions, self.t_sample_mode_for_consistency, num_steps=self.denoise_timesteps)
        dt = sample_timesteps(actions, self.dt_sample_mode_for_consistency, num_steps=self.denoise_timesteps)
        t_next = torch.clamp(t + dt, max=1.0)

        if self.target_t_sample_mode == "relative":
            target_t = teacher_target_t = dt
        else:
            # ManiFlow clips the interpolation time only. The teacher looks one more dt ahead.
            target_t, teacher_target_t = t_next, t_next + dt

        x0 = torch.randn_like(actions)
        x_t = linear_interpolate(x0, actions, t)
        x_next = linear_interpolate(x0, actions, t_next)

        # Extrapolate the EMA velocity to the endpoint, then match it from the earlier time.
        with torch.no_grad():
            v_ema = ema_model(x=x_next, timestep=t_next, target_t=teacher_target_t, context=cond)
        x1_ema = x_next + v_ema * (1.0 - t_next[:, None, None])
        v_target = (x1_ema - x_t) / (1.0 - t[:, None, None]).clamp_min(1e-6)
        return x_t, t, target_t, v_target

    def forward(
        self, cond: torch.Tensor, actions: torch.Tensor, *, ema_model: nn.Module
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = actions.shape[0]
        if batch_size < 2:
            raise ValueError("ConsistencyFlow needs at least two samples per batch to form both training groups")

        # Split before repetition so all copies of a trajectory use the same objective.
        n_flow = max(1, min(batch_size - 1, int(batch_size * self.flow_batch_ratio)))
        actions = self.repeat_actions(cond, actions)
        split = n_flow * self.action_repeat

        x_flow, t_flow, target_t_flow, v_flow = self.sample_flow_targets(actions[:split])
        x_cons, t_cons, target_t_cons, v_cons = self.sample_consistency_targets(
            actions[split:], cond[n_flow:], ema_model
        )
        v_pred = self.model(
            x=torch.cat((x_flow, x_cons)),
            timestep=torch.cat((t_flow, t_cons)),
            target_t=torch.cat((target_t_flow, target_t_cons)),
            context=cond,
        )
        # Average the two groups separately, regardless of the sampling ratio.
        loss_flow = F.mse_loss(v_pred[:split].float(), v_flow.float())
        loss_consistency = F.mse_loss(v_pred[split:].float(), v_cons.float())
        return loss_flow + loss_consistency, {"loss_flow": loss_flow, "loss_consistency": loss_consistency}
