"""RTC soft inpainting for flow matching and diffusion: https://arxiv.org/abs/2506.07339."""

import math

import torch
from torch import Tensor


class RTCGuidance:
    """Match the remaining actions of the last chunk, starting at the current frame."""

    def __init__(self, prefix: Tensor, offset: int, delay: int, cap: float) -> None:
        self.prefix = prefix
        self.cap = cap

        # The denoised horizon includes history. The prefix starts at the current action.
        length = prefix.shape[1]
        self.window = slice(offset, offset + length)

        # Positions before delay are already committed and get full weight. Later weights taper off.
        position = torch.arange(length, device=prefix.device, dtype=torch.float32)
        decay = ((length - position) / (length - delay + 1)).clamp(max=1)
        self.weights = (decay * torch.expm1(decay) / math.expm1(1))[None, :, None]

    def correction(self, denoised: Tensor, sample: Tensor, clip_range: float | None = None) -> Tensor:
        """Backpropagate the weighted prefix error to the noisy trajectory."""
        prefix_pred = denoised[:, self.window]
        detached = prefix_pred.detach()
        if clip_range is not None:
            # Clipping the differentiable path would erase gradients for saturated actions.
            detached = detached.clamp(-clip_range, clip_range)

        residual = self.weights * (self.prefix - detached)
        return torch.autograd.grad(prefix_pred, sample, grad_outputs=residual)[0]
