"""RTC soft inpainting for flow matching and DDIM: https://arxiv.org/abs/2506.07339."""

import math

import torch


def soft_mask(prefix, delay):
    """One scalar per prefix step, shared across the batch and action coordinates."""
    length = prefix.shape[1]
    position = torch.arange(length, device=prefix.device, dtype=torch.float32)
    decay = ((length - position) / (length - delay + 1)).clamp(max=1)
    weights = decay * torch.expm1(decay) / math.expm1(1)
    return weights[None, :, None]


def denoised_estimate(output, sample, alpha, sigma, prediction_type):
    if prediction_type == "sample":
        return output
    if prediction_type == "epsilon":
        return (sample - sigma * output) / alpha
    return alpha * sample - sigma * output


def prefix_correction(denoised, sample, prefix, weights, offset, clip_range=None):
    denoised = denoised[:, offset : offset + prefix.shape[1]]
    prediction = denoised.detach()
    if clip_range is not None:
        # Match DDIM's residual while retaining the raw prediction's VJP outside the clip range.
        prediction = prediction.clamp(-clip_range, clip_range)
    residual = weights * (prefix - prediction)
    # Weight the residual once; the VJP can affect the entire action chunk.
    return torch.autograd.grad(denoised, sample, grad_outputs=residual)[0]


def ddim_guidance(scheduler, timesteps, cap):
    """RTC correction coefficient between adjacent leading DDIM noise levels."""
    alpha_bar = scheduler.alphas_cumprod[timesteps]
    previous = torch.cat((alpha_bar[1:], scheduler.final_alpha_cumprod.view(1)))
    alpha, sigma = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
    guidance = previous.sqrt() * sigma - alpha * (1 - previous).sqrt()
    guidance *= (alpha * sigma).reciprocal().clamp(max=cap)
    return alpha, sigma, guidance
