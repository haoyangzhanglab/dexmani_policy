"""Rectified flow training and Euler integration from noise to action sequences."""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.common.validation import positive_float
from dexmani_policy.models.action.denoising.base import ActionDenoiser
from dexmani_policy.models.action.denoising.rtc import RTCGuidance


def sample_timesteps(
    actions: Tensor, mode: str, *, num_steps: int | None = None, time_shift_alpha: float | None = None
) -> Tensor:
    """Draw one normalized flow time or time increment per trajectory."""
    batch_size, device = actions.shape[0], actions.device
    if mode == "discrete" and num_steps is not None:
        return torch.randint(0, num_steps, (batch_size,), device=device).float() / num_steps

    t = torch.rand(batch_size, device=device, dtype=torch.float32)
    if mode == "uniform":
        return t
    if mode == "beta":
        # Reversing OpenPI's time puts noise at t=0 and gives 0.999 * Beta(1, 1.5).
        return 0.999 * (1.0 - (1.0 - t).pow(2.0 / 3.0))
    if mode == "shifted_uniform" and time_shift_alpha is not None:
        return t if time_shift_alpha == 1.0 else t / (t + time_shift_alpha * (1.0 - t))
    raise ValueError(f"Unsupported time sampling mode: {mode}")


def linear_interpolate(x0: Tensor, x1: Tensor, t: Tensor) -> Tensor:
    """Interpolate in FP32 with one time shared across each trajectory."""
    return torch.lerp(x0.float(), x1.float(), t[:, None, None])


def flow_matching_pair(actions: Tensor, noise: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """Construct x_t = (1 - t) noise + t actions and its target velocity dx_t/dt."""
    return linear_interpolate(noise, actions, t), actions - noise


class FlowDecoder(ActionDenoiser):
    """Integrate a conditional velocity field, reusing context across all steps."""

    def prepare_sampling(self, cond: Tensor, timesteps: Tensor) -> Callable[[Tensor, int], Tensor]:
        """Cache the context and the integration grid for one action chunk."""
        return self.model.prepare_sampling(cond, timesteps)

    @torch.no_grad()
    def conditional_sample(
        self,
        cond: Tensor,
        *,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
        rtc: RTCGuidance | None = None,
    ) -> Tensor:
        """Integrate from x_0 at initialization to the clean action x_1."""
        steps = self.num_inference_steps
        dt = 1.0 / steps
        timesteps = torch.arange(steps, device=cond.device, dtype=torch.float32) / steps

        predict_v = self.prepare_sampling(cond, timesteps)
        x_t = self.initial_sample(cond, noise, generator)

        if rtc is None:
            for step in range(steps):
                x_t = torch.add(x_t, predict_v(x_t, step), alpha=dt)
            return x_t

        # The cap gives a finite weight at t=0, where the signal coefficient vanishes.
        rtc_weight = (timesteps.square() + (1 - timesteps).square()) / (timesteps * (1 - timesteps))
        rtc_weight.clamp_(max=rtc.cap)

        for step, t in enumerate(timesteps):
            with torch.enable_grad():
                x_t.requires_grad_()
                v_pred = predict_v(x_t, step)

                # The prefix contains clean actions, so extrapolate to t=1 before comparing.
                x1_pred = x_t + (1 - t) * v_pred
                correction = rtc.correction(x1_pred, x_t)

            x_t = torch.add(x_t, v_pred + rtc_weight[step] * correction, alpha=dt)
        return x_t


class RectifiedFlow(FlowDecoder):
    """Regress the constant velocity v = a - x_0 along x_t = (1-t) x_0 + t a."""

    def __init__(
        self,
        model: nn.Module,
        num_inference_steps: int,
        *,
        time_sample_mode: str,
        action_repeat: int,
        time_shift_alpha: float = 3.0,
        inference_init: str = FlowDecoder.inference_init,
        loss_fn: Callable[[Tensor, Tensor], Tensor] = F.mse_loss,
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        if inference_init not in {"gaussian", "zeros"}:
            raise ValueError(f"Unsupported RectifiedFlow inference initialization: {inference_init}")

        self.time_sample_mode = time_sample_mode
        self.time_shift_alpha = (
            positive_float(time_shift_alpha, "time_shift_alpha") if time_sample_mode == "shifted_uniform" else None
        )
        self.inference_init = inference_init
        self.loss_fn = loss_fn

    def forward(self, cond: Tensor, actions: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        actions = self.repeat_actions(cond, actions)
        noise = torch.randn_like(actions)
        t = sample_timesteps(actions, self.time_sample_mode, time_shift_alpha=self.time_shift_alpha)
        x_t, v_target = flow_matching_pair(actions, noise, t)

        v_pred = self.model(x=x_t, timestep=t, context=cond)
        return self.loss_fn(v_pred.float(), v_target.float()), {}
