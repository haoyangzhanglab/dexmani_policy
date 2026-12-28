"""Batch and sampling conventions shared by action denoisers."""

import torch
from torch import nn

from dexmani_policy.common.validation import positive_int


class ActionDenoiser(nn.Module):
    """Share trajectory repetition and initial noise conventions across diffusion and flow."""

    inference_init = "gaussian"

    def __init__(self, model: nn.Module, num_inference_steps: int, action_repeat: int) -> None:
        super().__init__()
        self.model = model
        self.noise_shape: tuple[int, int] = model.action_shape
        self.num_inference_steps = positive_int(num_inference_steps, "num_inference_steps")
        self.action_repeat = positive_int(action_repeat, "action_repeat")

    def repeat_actions(self, cond: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Draw independent noise per repeat while keeping one context per observation."""
        # A single target step would otherwise broadcast across the full horizon.
        expected = (len(cond), *self.noise_shape)
        if actions.shape != expected:
            raise ValueError(f"Expected actions of shape {expected}, got {tuple(actions.shape)}")
        return actions if self.action_repeat == 1 else actions.repeat_interleave(self.action_repeat, dim=0)

    def initial_sample(
        self, cond: torch.Tensor, noise: torch.Tensor | None, generator: torch.Generator | None
    ) -> torch.Tensor:
        """Start in the decoder's coordinates, which may be latent or quantized."""
        shape = (len(cond), *self.noise_shape)
        if noise is not None:
            if noise.shape != shape or not noise.is_floating_point():
                raise ValueError(f"Expected floating-point noise of shape {shape}")
            sample = noise.detach().float()
            if not torch.isfinite(sample).all():
                raise ValueError("Noise must be finite in float32")
            # RTC enables gradients on the sample. Leave the caller's noise untouched.
            return sample.to(cond.device, non_blocking=True, copy=True)

        if self.inference_init == "zeros":
            return torch.zeros(shape, device=cond.device, dtype=torch.float32)
        return torch.randn(shape, device=cond.device, dtype=torch.float32, generator=generator)
