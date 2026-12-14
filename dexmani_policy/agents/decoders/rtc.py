"""RTC soft inpainting for flow matching and DDIM: https://arxiv.org/abs/2506.07339."""

import math

import torch


def soft_prefix_mask(prefix, delay):
    """One scalar per prefix step, shared across the batch and action coordinates."""
    length = prefix.shape[1]
    position = torch.arange(length, device=prefix.device, dtype=torch.float32)
    decay = ((length - position) / (length - delay + 1)).clamp(max=1)
    weights = decay * torch.expm1(decay) / math.expm1(1)
    return weights[None, :, None]


def prefix_correction(denoised, sample, prefix, weights, offset, clip_range=None):
    denoised = denoised[:, offset : offset + prefix.shape[1]]
    prediction = denoised.detach()
    if clip_range is not None:
        # Match DDIM's residual while retaining the raw prediction's VJP outside the clip range.
        prediction = prediction.clamp(-clip_range, clip_range)
    residual = weights * (prefix - prediction)
    # Weight the residual once; the VJP can affect the entire action chunk.
    return torch.autograd.grad(denoised, sample, grad_outputs=residual)[0]
