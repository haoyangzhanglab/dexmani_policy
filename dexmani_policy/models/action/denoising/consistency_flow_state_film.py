"""ManiFlow consistency targets and Euler sampling with per-trajectory state."""

from functools import partial

import torch
from torch.nn import functional as F

from .consistency_flow import ConsistencyFlow
from .rtc import RTCGuidance


class StateFiLMConsistencyFlow(ConsistencyFlow):
    def forward(
        self, cond: torch.Tensor, actions: torch.Tensor, *,
        ema_decoder: "StateFiLMConsistencyFlow", state_condition: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if actions.shape[1:] != self.model.action_shape:
            horizon, action_dim = self.model.action_shape
            raise ValueError(f"Expected actions of shape [B, {horizon}, {action_dim}], got {tuple(actions.shape)}")
        batch_size = actions.shape[0]
        if batch_size < 2:
            raise ValueError("ConsistencyFlow needs at least two samples per batch to form both training groups")
        self.model.check_state_condition(state_condition, batch_size)
        flow_count = max(1, min(batch_size - 1, int(batch_size * self.flow_batch_ratio)))
        flow_batch_size = flow_count * self.action_repeat

        # Each action copy needs its own modulation. Cross-attention shares the original K/V.
        actions = self.repeat_actions(cond, actions)
        if self.action_repeat > 1:
            state_condition = state_condition.repeat_interleave(self.action_repeat, dim=0)
        teacher = partial(ema_decoder.model, state_condition=state_condition[flow_batch_size:])
        x_flow, t_flow, target_t_flow, v_target_flow = self.sample_flow_targets(actions[:flow_batch_size])
        x_cons, t_cons, target_t_cons, v_target_cons = self.sample_consistency_targets(
            actions[flow_batch_size:], cond[flow_count:], teacher,
        )
        v_pred = self.model(
            x=torch.cat((x_flow, x_cons)),
            timestep=torch.cat((t_flow, t_cons)),
            target_t=torch.cat((target_t_flow, target_t_cons)),
            context=cond,
            state_condition=state_condition,
        )
        loss_flow = F.mse_loss(v_pred[:flow_batch_size].float(), v_target_flow.float())
        loss_consistency = F.mse_loss(v_pred[flow_batch_size:].float(), v_target_cons.float())
        return loss_flow + loss_consistency, {"loss_flow": loss_flow, "loss_consistency": loss_consistency}

    def prepare_sampling(self, cond, timesteps, dt, *, state_condition):
        target_t = torch.full_like(timesteps, dt) if self.target_t_sample_mode == "relative" else timesteps + dt
        return self.model.prepare_sampling(cond, timesteps, target_t=target_t, state_condition=state_condition)

    @torch.no_grad()
    def conditional_sample(
        self, cond: torch.Tensor, *, state_condition: torch.Tensor, noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None, rtc: RTCGuidance | None = None,
    ) -> torch.Tensor:
        steps = self.num_inference_steps
        dt = 1.0 / steps
        timesteps = torch.arange(steps, device=cond.device, dtype=torch.float32) / steps
        predict = self.prepare_sampling(cond, timesteps, dt, state_condition=state_condition)
        x_t = self.initial_sample(cond, noise, generator)
        if rtc is None:
            for index in range(steps):
                x_t = torch.add(x_t, predict(x_t, index), alpha=dt)
            return x_t

        # Use the same cached state and K/V for every differentiable RTC velocity.
        guidance = (timesteps.square() + (1 - timesteps).square()) / (timesteps * (1 - timesteps))
        guidance.clamp_(max=rtc.cap)
        for index, t in enumerate(timesteps):
            with torch.enable_grad():
                x_t.requires_grad_()
                v_pred = predict(x_t, index)
                correction = rtc.correction(x_t + (1 - t) * v_pred, x_t)
            x_t = torch.add(x_t, v_pred + guidance[index] * correction, alpha=dt)
        return x_t
