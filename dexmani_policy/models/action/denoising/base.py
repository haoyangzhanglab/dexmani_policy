"""Batch and sampling conventions shared by action denoisers."""

import torch
from torch import nn

from dexmani_policy.common.validation import positive_int


def checked_noise(noise: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Check explicit inputs in the precision used by the denoiser, before device transfer."""
    if noise.shape != shape or not noise.is_floating_point():
        raise ValueError(f"Expected floating-point noise of shape {tuple(shape)}")
    noise = noise.to(dtype=dtype)
    if not torch.isfinite(noise).all():
        raise ValueError(f"Noise must be finite in {dtype}")
    return noise


def training_noise(actions, noise):
    """A paired experiment supplies one noise trajectory per repeated target."""
    if noise is None:
        return torch.randn_like(actions)
    return checked_noise(noise, actions.shape, actions.dtype).to(actions.device, non_blocking=True)


class ActionDenoiser(nn.Module):
    inference_init = "gaussian"

    def __init__(self, model: nn.Module, num_inference_steps: int, action_repeat: int):
        super().__init__()
        self.model = model
        self.num_inference_steps = positive_int(num_inference_steps, "num_inference_steps")
        self.action_repeat = positive_int(action_repeat, "action_repeat")

    def repeat_actions(self, cond, actions):
        """Draw independent noise per repeat while keeping one context per observation."""
        # After repetition, divisibility alone cannot identify misaligned observations.
        if cond.shape[0] != actions.shape[0]:
            raise ValueError(f"Observation and action batch sizes differ: {cond.shape[0]} vs {actions.shape[0]}")
        return actions if self.action_repeat == 1 else actions.repeat_interleave(self.action_repeat, dim=0)

    def initial_sample(self, cond, noise, generator):
        """Start in the decoder's coordinates, which may be latent or quantized."""
        shape = (len(cond), *self.model.action_shape)
        if noise is not None:
            sample = checked_noise(noise.detach(), shape, torch.float32)
            # RTC enables gradients on the sample. Leave the caller's noise untouched.
            return sample.to(cond.device, non_blocking=True, copy=True)
        if self.inference_init == "zeros":
            return torch.zeros(shape, device=cond.device, dtype=torch.float32)
        return torch.randn(shape, device=cond.device, dtype=torch.float32, generator=generator)
