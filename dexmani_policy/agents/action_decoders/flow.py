"""Rectified and consistency flow matching with independent training grids and inference NFE."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.config import positive_float, positive_int

from .rtc import prefix_correction, soft_mask


def sample_time(
    actions: torch.Tensor, mode: str, *,
    num_steps: int | None = None, time_shift_alpha: float | None = None,
) -> torch.Tensor:
    batch_size, device = actions.shape[0], actions.device
    if mode == "discrete" and num_steps is not None:
        return torch.randint(0, num_steps, (batch_size,), device=device).float() / num_steps
    t = torch.rand(batch_size, device=device, dtype=torch.float32)
    if mode == "uniform":
        return t
    if mode == "beta":
        # Inverse CDF of Beta(1, 1.5).
        return 0.999 * (1.0 - (1.0 - t).pow(2.0 / 3.0))
    if mode == "shifted_uniform" and time_shift_alpha is not None:
        return t if time_shift_alpha == 1.0 else t / (t + time_shift_alpha * (1.0 - t))
    raise ValueError(f"Unsupported time sampling mode: {mode}")


def interpolate_flow(noise, target, timestep):
    return (1.0 - timestep) * noise + timestep * target


class FlowDecoder(nn.Module):
    target_t_sample_mode: str | None = None
    inference_init = "gaussian"
    share_context_kv = False

    def __init__(self, model: nn.Module, num_inference_steps: int, action_repeat: int):
        super().__init__()
        self.model = model
        self.num_inference_steps = positive_int(num_inference_steps, "num_inference_steps")
        self.action_repeat = positive_int(action_repeat, "action_repeat")

    def repeat_batch(self, cond, actions):
        # After repetition, divisibility alone cannot tell which actions belong to each observation.
        if cond.shape[0] != actions.shape[0]:
            raise ValueError(f"Observation and action batch sizes differ: {cond.shape[0]} vs {actions.shape[0]}")
        if self.action_repeat > 1:
            actions = actions.repeat_interleave(self.action_repeat, dim=0)
            if not self.share_context_kv:
                cond = cond.repeat_interleave(self.action_repeat, dim=0)
        return cond, actions

    def predict_action(
        self,
        cond: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None,
        delay_steps: int = 0,
        history_offset: int = 0,
        rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        action_shape = (cond.shape[0], *self.model.action_shape)
        steps = self.num_inference_steps
        dt = 1.0 / steps
        guided = rtc_prefix is not None
        rtc_context = torch.inference_mode(False) if guided else nullcontext()
        with rtc_context, torch.no_grad():
            timesteps = torch.arange(steps, device=cond.device, dtype=torch.float32) / steps
            if guided:
                # RTC differentiates through x, and autograd may need to save the condition.
                cond = cond.detach().clone()
                weights = soft_mask(rtc_prefix, delay_steps)
                # Capping the RTC coefficient also handles the singularity at t=0.
                guidance = (timesteps.square() + (1 - timesteps).square()) / (timesteps * (1 - timesteps))
                guidance.clamp_(max=rtc_guidance_cap)
            kwargs = {"context": cond}
            if not self.model.training and steps > 1:
                kwargs["context_kv"] = self.model.prepare_context_kv(cond)
            target_times = None
            if self.target_t_sample_mode == "relative":
                target_times = torch.full_like(timesteps, dt)
            elif self.target_t_sample_mode == "absolute":
                target_times = timesteps + dt

            if self.inference_init == "zeros":
                sample = torch.zeros(action_shape, device=cond.device, dtype=torch.float32)
            else:
                sample = torch.randn(action_shape, device=cond.device, dtype=torch.float32, generator=generator)
            for index, timestep in enumerate(timesteps):
                t = timestep.expand(cond.shape[0])
                if target_times is not None:
                    kwargs["target_t"] = target_times[index].expand_as(t)
                with torch.set_grad_enabled(guided):
                    sample.requires_grad_(guided)
                    velocity = self.model(x=sample, timestep=t, **kwargs)
                    if guided:
                        denoised = sample + (1 - timestep) * velocity
                        correction = prefix_correction(denoised, sample, rtc_prefix, weights, history_offset)
                        velocity = velocity.detach() + guidance[index] * correction
                sample = torch.add(sample, velocity, alpha=dt)
            return sample


class RectifiedFlow(FlowDecoder):
    def __init__(
        self,
        model: nn.Module,
        num_inference_steps: int,
        *,
        time_sample_mode: str,
        action_repeat: int,
        time_shift_alpha: float = 3.0,
        share_context_kv: bool = False,
        inference_init: str = "gaussian",
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        if time_sample_mode == "shifted_uniform":
            time_shift_alpha = positive_float(time_shift_alpha, "time_shift_alpha")
        if inference_init not in {"gaussian", "zeros"}:
            raise ValueError(f"Unsupported RectifiedFlow inference initialization: {inference_init}")

        self.share_context_kv = share_context_kv
        self.time_sample_mode = time_sample_mode
        self.time_shift_alpha = time_shift_alpha
        self.inference_init = inference_init

    def compute_loss(
        self,
        cond: torch.Tensor,
        actions: torch.Tensor,
        *,
        log_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cond, actions = self.repeat_batch(cond, actions)
        noise = torch.randn_like(actions)
        t = sample_time(actions, self.time_sample_mode, time_shift_alpha=self.time_shift_alpha)
        xt = interpolate_flow(noise, actions, t[:, None, None])
        target_v = actions - noise
        pred_v = self.model(x=xt, timestep=t, context=cond)
        loss = F.mse_loss(pred_v.float(), target_v.float())
        return loss, {"loss": loss.detach()} if log_metrics else {}


class ConsistencyFlow(FlowDecoder):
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
        self.t_sample_mode_for_flow = t_sample_mode_for_flow
        self.t_sample_mode_for_consistency = t_sample_mode_for_consistency
        self.dt_sample_mode_for_consistency = dt_sample_mode_for_consistency
        self.target_t_sample_mode = target_t_sample_mode

        self.denoise_timesteps = positive_int(denoise_timesteps, "denoise_timesteps")

    def sample_flow_targets(self, actions: torch.Tensor):
        t = sample_time(actions, self.t_sample_mode_for_flow, num_steps=self.denoise_timesteps)
        target_t = torch.zeros_like(t) if self.target_t_sample_mode == "relative" else t

        x0 = torch.randn_like(actions)
        xt = interpolate_flow(x0, actions, t[:, None, None])
        return xt, t, target_t, actions - x0

    def sample_consistency_targets(self, actions, cond, ema_model):
        t = sample_time(actions, self.t_sample_mode_for_consistency, num_steps=self.denoise_timesteps)
        dt = sample_time(actions, self.dt_sample_mode_for_consistency, num_steps=self.denoise_timesteps)
        t_next = torch.clamp(t + dt, max=1.0)

        if self.target_t_sample_mode == "relative":
            target_t = target_t_next = dt
        else:
            target_t_next = t_next + dt
            target_t = t_next

        t_view, t_next_view = t[:, None, None], t_next[:, None, None]

        x0 = torch.randn_like(actions)
        xt = interpolate_flow(x0, actions, t_view)
        xt_next = interpolate_flow(x0, actions, t_next_view)

        # Extrapolate the EMA velocity to the endpoint, then match it from the earlier time.
        with torch.no_grad():
            velocity = ema_model(x=xt_next, timestep=t_next, target_t=target_t_next, context=cond)
        pred_x1 = xt_next + velocity * (1.0 - t_next_view)
        target = (pred_x1 - xt) / (1.0 - t_view).clamp_min(1e-6)
        return xt, t, target_t, target

    def compute_loss(
        self,
        cond: torch.Tensor,
        actions: torch.Tensor,
        *,
        ema_decoder: "ConsistencyFlow",
        log_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = actions.shape[0]

        if batch_size < 2:
            raise ValueError(
                "ConsistencyFlow requires micro-batch >= 2 for flow/consistency groups; "
                "gradient accumulation cannot repair this. Use RectifiedFlow for pure flow."
            )

        flow_batch_size = max(1, min(batch_size - 1, int(batch_size * self.flow_batch_ratio)))
        cond, actions = self.repeat_batch(cond, actions)
        flow_batch_size *= self.action_repeat

        x_flow, t_flow, target_t_flow, v_flow = self.sample_flow_targets(actions[:flow_batch_size])
        x_cons, t_cons, target_t_cons, v_cons = self.sample_consistency_targets(
            actions[flow_batch_size:], cond[flow_batch_size:], ema_decoder.model,
        )
        pred = self.model(
            x=torch.cat((x_flow, x_cons)),
            timestep=torch.cat((t_flow, t_cons)),
            target_t=torch.cat((target_t_flow, target_t_cons)),
            context=cond,
        )
        loss_flow = F.mse_loss(pred[:flow_batch_size].float(), v_flow.float())
        loss_consistency = F.mse_loss(pred[flow_batch_size:].float(), v_cons.float())

        # Sample proportions are not loss weights.
        loss = loss_flow + loss_consistency
        if not log_metrics:
            return loss, {}

        metrics = {
            "loss": loss.detach(),
            "loss_flow": loss_flow.detach(),
            "loss_consistency": loss_consistency.detach(),
        }
        return loss, metrics
