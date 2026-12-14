"""Rectified flow training and Euler integration from noise to action sequences."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.validation import positive_float, positive_int

from .rtc import prefix_correction, soft_prefix_mask


def sample_flow_time(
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


def interpolate_flow(x0, x1, t):
    """Use one time per action trajectory, shared by its steps and joints."""
    t = t[:, None, None]
    return (1.0 - t) * x0 + t * x1


class FlowDecoder(nn.Module):
    """Integrate a conditional velocity field, reusing context across all steps."""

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

    def inference_conditions(self, timesteps, dt):
        return self.model.time_condition(timesteps)

    def predict_action(
        self, cond: torch.Tensor, *, generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0,
        history_offset: int = 0, rtc_guidance_cap: float = 0.0,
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
                weights = soft_prefix_mask(rtc_prefix, delay_steps)
                # Capping the RTC coefficient also handles the singularity at t=0.
                guidance = (timesteps.square() + (1 - timesteps).square()) / (timesteps * (1 - timesteps))
                guidance.clamp_(max=rtc_guidance_cap)
            # Both the observation and the complete integration grid are known before step 1.
            context_kv = tuple(self.model.context_kv(cond))
            conditions = self.inference_conditions(timesteps, dt)

            if self.inference_init == "zeros":
                sample = torch.zeros(action_shape, device=cond.device, dtype=torch.float32)
            else:
                sample = torch.randn(action_shape, device=cond.device, dtype=torch.float32, generator=generator)
            for index, timestep in enumerate(timesteps):
                with torch.set_grad_enabled(guided):
                    sample.requires_grad_(guided)
                    velocity = self.model.velocity(sample, conditions[index:index + 1], context_kv)
                    if guided:
                        denoised = sample + (1 - timestep) * velocity
                        correction = prefix_correction(denoised, sample, rtc_prefix, weights, history_offset)
                        velocity = velocity.detach() + guidance[index] * correction
                sample = torch.add(sample, velocity, alpha=dt)
            return sample


class RectifiedFlow(FlowDecoder):
    """Regress the constant velocity v = a - x_0 along x_t = (1-t) x_0 + t a."""

    def __init__(
        self, model: nn.Module, num_inference_steps: int, *,
        time_sample_mode: str, action_repeat: int, time_shift_alpha: float = 3.0,
        share_context_kv: bool = False, inference_init: str = "gaussian",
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
        self, cond: torch.Tensor, actions: torch.Tensor, *, log_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cond, actions = self.repeat_batch(cond, actions)
        x0 = torch.randn_like(actions)
        t = sample_flow_time(actions, self.time_sample_mode, time_shift_alpha=self.time_shift_alpha)
        x_t = interpolate_flow(x0, actions, t)
        v_target = actions - x0
        v_pred = self.model(x=x_t, timestep=t, context=cond)
        loss = F.mse_loss(v_pred.float(), v_target.float())
        return loss, {"loss": loss.detach()} if log_metrics else {}


def build_ditx_flow(backbone_class, obs_encoder, horizon, action_dim, backbone, decoder) -> RectifiedFlow:
    model = backbone_class(
        horizon=horizon, action_dim=action_dim, n_obs_steps=obs_encoder.n_obs_steps,
        obs_token_dim=obs_encoder.out_dim, **backbone,
    )
    return RectifiedFlow(model, share_context_kv=True, **decoder)
