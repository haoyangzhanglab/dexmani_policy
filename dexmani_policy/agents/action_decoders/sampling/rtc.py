"""RTC soft inpainting for flow matching and DDIM: https://arxiv.org/abs/2506.07339."""

import math

import torch


def rtc_enabled(prefix, action_shape, offset, delay, beta):
    if type(delay) is not int or delay < 0:
        raise ValueError("delay_steps must be a nonnegative integer")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("RTC guidance cap must be finite and nonnegative")
    if prefix is None:
        if delay:
            raise ValueError("delay_steps must be zero without an RTC prefix")
        return False
    if prefix.ndim != 3 or prefix.shape[0] != action_shape[0]:
        raise ValueError("RTC prefix must be (batch, length, control_dim)")
    length, control_dim = prefix.shape[1:]
    if delay > length:
        raise ValueError("delay_steps exceeds the RTC prefix length")
    if not 0 <= offset <= action_shape[1] - length or not 0 < control_dim <= action_shape[2]:
        raise ValueError("Invalid RTC prefix horizon/control dimensions")
    return length > 0 and beta > 0


def soft_mask(length, delay, *, device):
    position = torch.arange(length, device=device, dtype=torch.float32)
    decay = ((length - position) / (length - delay + 1)).clamp(max=1)
    return decay * torch.expm1(decay) / math.expm1(1)


def denoised_estimate(output, sample, alpha, sigma, prediction_type):
    if prediction_type == "sample":
        return output
    if prediction_type == "epsilon":
        return (sample - sigma * output) / alpha
    return alpha * sample - sigma * output


def prefix_correction(denoised, sample, prefix, weights, offset, clip_range=None):
    denoised = denoised[:, offset : offset + prefix.shape[1], : prefix.shape[2]]
    prediction = denoised.detach()
    if clip_range is not None:
        # Match DDIM's residual while retaining the raw prediction's VJP outside the clip range.
        prediction = prediction.clamp(-clip_range, clip_range)
    residual = weights * (prefix - prediction)
    # Weight the residual once; the VJP can affect the entire action chunk.
    return torch.autograd.grad(denoised, sample, grad_outputs=residual)[0]


@torch.inference_mode(False)
@torch.no_grad()
def guided_ddim(
    decoder, cond, action_shape, prefix, *, delay, offset, beta, steps, generator=None
):
    scheduler = decoder.noise_scheduler
    clip_range = scheduler.config.clip_sample_range if scheduler.config.clip_sample else None
    scheduler.set_timesteps(steps)
    alpha_bar = scheduler.alphas_cumprod[scheduler.timesteps]
    timesteps = scheduler.timesteps.to(cond.device)
    previous = scheduler.timesteps - scheduler.config.num_train_timesteps // steps
    alpha_bar_previous = torch.where(
        previous.to(cond.device) >= 0,
        scheduler.alphas_cumprod[previous.clamp(min=0)],
        scheduler.final_alpha_cumprod,
    )
    # Keep schedule coefficients in FP32; BF16 can round alpha_bar to one.
    alpha, sigma = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
    guidance = alpha_bar_previous.sqrt() * sigma - alpha * (1 - alpha_bar_previous).sqrt()
    guidance *= (alpha * sigma).reciprocal().clamp(max=beta)

    # Deployment conditions may be inference tensors, which autograd cannot save.
    cond = cond.detach().clone()
    prefix = prefix.to(device=cond.device, dtype=torch.float32).detach()
    weights = soft_mask(prefix.shape[1], delay, device=cond.device)[None, :, None]
    sample = torch.randn(action_shape, device=cond.device, dtype=torch.float32, generator=generator)

    for i, timestep in enumerate(scheduler.timesteps.tolist()):
        with torch.enable_grad():
            sample.requires_grad_(True)
            output = decoder.model(x=sample, timestep=timesteps[i], context=cond)
            denoised = denoised_estimate(
                output, sample, alpha[i], sigma[i], scheduler.config.prediction_type
            )
            correction = prefix_correction(
                denoised, sample, prefix, weights, offset,
                clip_range=clip_range,
            )

        sample = scheduler.step(output.detach(), timestep, sample, generator=generator).prev_sample
        sample.add_(guidance[i] * correction)

    if clip_range is not None:
        sample.clamp_(-clip_range, clip_range)
    return sample


def rtc_flow_velocity(velocity, timesteps, prefix, delay, offset, beta):
    prefix = prefix.to(device=timesteps.device, dtype=torch.float32).detach()
    weights = soft_mask(prefix.shape[1], delay, device=timesteps.device)[None, :, None]
    # Official RTC coefficient; clipping also resolves the t=0 singularity.
    guidance = (timesteps.square() + (1 - timesteps).square()) / (timesteps * (1 - timesteps))
    guidance = guidance.clamp(max=beta)

    def guided_velocity(sample, index, timestep):
        with torch.enable_grad():
            sample.requires_grad_(True)
            prediction = velocity(sample, index, timestep)
            denoised = sample + (1 - timestep) * prediction
            correction = prefix_correction(denoised, sample, prefix, weights, offset)
        return prediction + guidance[index] * correction

    return guided_velocity
