"""Action diffusion with squared-cosine training noise and DDIM sampling."""

import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from torch import nn

from dexmani_policy.common.validation import positive_int

from .rtc import RTCGuidance


class DDIMDecoder(nn.Module):
    def __init__(
        self, model: nn.Module, num_training_steps: int, num_inference_steps: int,
        prediction_type: str, clip_sample: bool, action_repeat: int,
    ) -> None:
        super().__init__()
        self.action_repeat = positive_int(action_repeat, "action_repeat")
        if positive_int(num_inference_steps, "num_inference_steps") == 1:
            raise ValueError("num_inference_steps must be at least 2 for leading DDIM; 1 NFE starts at t=0")
        if prediction_type not in ("epsilon", "sample", "v_prediction"):
            raise ValueError(f"Unsupported prediction type: {prediction_type}")

        self.model = model
        self.prediction_type = prediction_type
        self.clip_range = 1.0 if clip_sample else None
        scheduler = DDIMScheduler(
            num_train_timesteps=num_training_steps,
            beta_schedule="squaredcos_cap_v2",
            timestep_spacing="leading",
        )
        scheduler.set_timesteps(num_inference_steps)
        # x_t = alpha_t * x_0 + sigma_t * epsilon. Take the roots before any BF16 conversion.
        alpha_bar = scheduler.alphas_cumprod
        levels = torch.stack((alpha_bar.sqrt(), (1 - alpha_bar).sqrt()), dim=-1)
        self.register_buffer("noise_levels", levels, persistent=False)
        self.register_buffer("timesteps", scheduler.timesteps, persistent=False)
        # The final DDIM step returns x_0 (alpha=1, sigma=0).
        grid = torch.cat((levels[scheduler.timesteps], levels.new_tensor([[1, 0]])))
        self.register_buffer("ddim_levels", grid, persistent=False)

    def compute_loss(self, cond: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, dict]:
        if self.action_repeat > 1:
            cond = cond.repeat_interleave(self.action_repeat, dim=0)
            actions = actions.repeat_interleave(self.action_repeat, dim=0)
        noise = torch.randn_like(actions)
        timestep = torch.randint(len(self.noise_levels), (len(actions),), device=actions.device)
        alpha, sigma = self.noise_levels[timestep].float().view(-1, 1, 1, 2).unbind(-1)
        noisy_samples = (alpha * actions + sigma * noise).to(actions.dtype)
        pred = self.model(x=noisy_samples, timestep=timestep, context=cond)

        if self.prediction_type == "epsilon":
            target = noise
        elif self.prediction_type == "sample":
            target = actions
        else:
            target = (alpha * noise - sigma * actions).to(actions.dtype)

        return F.mse_loss(pred.float(), target.float()), {}

    def predict_x0_and_noise(self, sample, output, alpha, sigma):
        """Recover x_0 and epsilon before clipping, as in DDIM with eta=0."""
        if self.prediction_type == "sample":
            return output, (sample - alpha * output) / sigma
        if self.prediction_type == "epsilon":
            return (sample - sigma * output) / alpha, output
        return alpha * sample - sigma * output, alpha * output + sigma * sample

    def conditional_sample(
        self, cond: torch.Tensor, *, generator: torch.Generator | None = None, rtc: RTCGuidance | None = None,
    ) -> torch.Tensor:
        action_shape = (cond.shape[0], *self.model.action_shape)
        alpha, sigma = self.ddim_levels.float().unbind(-1)
        if rtc is not None:
            guidance = alpha[1:] * sigma[:-1] - alpha[:-1] * sigma[1:]
            guidance *= (alpha[:-1] * sigma[:-1]).reciprocal().clamp(max=rtc.cap)

        sample = torch.randn(action_shape, device=cond.device, dtype=torch.float32, generator=generator)
        for i, timestep in enumerate(self.timesteps):
            with torch.set_grad_enabled(rtc is not None):
                sample.requires_grad_(rtc is not None)
                output = self.model(x=sample, timestep=timestep, context=cond)
                clean, noise = self.predict_x0_and_noise(sample, output, alpha[i], sigma[i])
                if rtc is not None:
                    correction = rtc.correction(clean, sample, self.clip_range)
            if self.clip_range is not None:
                clean = clean.clamp(-self.clip_range, self.clip_range)
            sample = alpha[i + 1] * clean + sigma[i + 1] * noise
            if rtc is not None:
                sample.add_(guidance[i] * correction)

        if rtc is not None and self.clip_range is not None:
            sample.clamp_(-self.clip_range, self.clip_range)
        return sample
