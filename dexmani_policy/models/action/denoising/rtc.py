"""RTC soft inpainting for flow matching and diffusion: https://arxiv.org/abs/2506.07339."""

import math

import torch


class RTCGuidance:
    """Match the remaining actions of the last chunk, starting at the current frame."""

    def __init__(self, prefix: torch.Tensor, offset: int, delay: int, cap: float) -> None:
        self.prefix = prefix
        self.cap = cap
        length = prefix.shape[1]
        self.window = slice(offset, offset + length)

        # Positions before delay are already committed and get full weight. Later weights taper off.
        position = torch.arange(length, device=prefix.device, dtype=torch.float32)
        decay = ((length - position) / (length - delay + 1)).clamp(max=1)
        self.weights = (decay * torch.expm1(decay) / math.expm1(1))[None, :, None]

    def correction(self, denoised: torch.Tensor, sample: torch.Tensor, clip_range: float | None = None) -> torch.Tensor:
        """Backpropagate the weighted prefix error through the denoiser to the noisy sample."""
        denoised = denoised[:, self.window]
        prediction = denoised.detach()
        if clip_range is not None:
            # Form the residual from clipped actions but differentiate the original prediction.
            prediction = prediction.clamp(-clip_range, clip_range)
        residual = self.weights * (self.prefix - prediction)
        return torch.autograd.grad(denoised, sample, grad_outputs=residual)[0]
