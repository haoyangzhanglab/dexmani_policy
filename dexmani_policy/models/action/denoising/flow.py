"""Rectified flow training and Euler integration from noise to action sequences."""

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.validation import positive_float

from .base import ActionDenoiser
from .rtc import RTCGuidance


def sample_timesteps(
    actions: torch.Tensor, mode: str, *,
    num_steps: int | None = None, time_shift_alpha: float | None = None,
) -> torch.Tensor:
    """Draw one normalized flow time or time increment per trajectory."""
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


def linear_interpolate(x0, x1, t):
    """Use one time per action trajectory, shared by its steps and joints."""
    t = t[:, None, None]
    return (1.0 - t) * x0 + t * x1


class FlowDecoder(ActionDenoiser):
    """Integrate a conditional velocity field, reusing context across all steps."""

    inference_init = "gaussian"

    def prepare_sampling(self, cond, timesteps, dt):
        return self.model.prepare_sampling(cond, timesteps)

    @torch.no_grad()
    def conditional_sample(
        self, cond: torch.Tensor, *, generator: torch.Generator | None = None, rtc: RTCGuidance | None = None,
    ) -> torch.Tensor:
        action_shape = (cond.shape[0], *self.model.action_shape)
        steps = self.num_inference_steps
        dt = 1.0 / steps
        timesteps = torch.arange(steps, device=cond.device, dtype=torch.float32) / steps
        predict = self.prepare_sampling(cond, timesteps, dt)

        if self.inference_init == "zeros":
            x_t = torch.zeros(action_shape, device=cond.device, dtype=torch.float32)
        else:
            x_t = torch.randn(action_shape, device=cond.device, dtype=torch.float32, generator=generator)

        if rtc is None:
            for index in range(steps):
                x_t = torch.add(x_t, predict(x_t, index), alpha=dt)
            return x_t

        # Capping the RTC coefficient also handles the singularity at t=0.
        guidance = (timesteps.square() + (1 - timesteps).square()) / (timesteps * (1 - timesteps))
        guidance.clamp_(max=rtc.cap)
        for index, t in enumerate(timesteps):
            with torch.enable_grad():
                x_t.requires_grad_()
                v_pred = predict(x_t, index)
                correction = rtc.correction(x_t + (1 - t) * v_pred, x_t)
            x_t = torch.add(x_t, v_pred + guidance[index] * correction, alpha=dt)
        return x_t


class RectifiedFlow(FlowDecoder):
    """Regress the constant velocity v = a - x_0 along x_t = (1-t) x_0 + t a."""

    def __init__(
        self, model: nn.Module, num_inference_steps: int, *,
        time_sample_mode: str, action_repeat: int, time_shift_alpha: float = 3.0,
        inference_init: str = "gaussian",
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        if time_sample_mode == "shifted_uniform":
            time_shift_alpha = positive_float(time_shift_alpha, "time_shift_alpha")
        if inference_init not in {"gaussian", "zeros"}:
            raise ValueError(f"Unsupported RectifiedFlow inference initialization: {inference_init}")

        self.time_sample_mode = time_sample_mode
        self.time_shift_alpha = time_shift_alpha
        self.inference_init = inference_init

    def compute_loss(self, cond: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, dict]:
        actions = self.repeat_actions(cond, actions)
        x0 = torch.randn_like(actions)
        t = sample_timesteps(actions, self.time_sample_mode, time_shift_alpha=self.time_shift_alpha)
        x_t = linear_interpolate(x0, actions, t)
        v_target = actions - x0
        v_pred = self.model(x=x_t, timestep=t, context=cond)
        return F.mse_loss(v_pred.float(), v_target.float()), {}
