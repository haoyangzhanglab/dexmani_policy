"""Diffusion training pairs and DDIM or DDPM sampling for actions and scene flow."""

import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch import nn

from .base import ActionDenoiser
from .rtc import RTCGuidance


def ddpm_posterior(alpha_bar: torch.Tensor) -> torch.Tensor:
    """Coefficients of x_0, x_t and fresh noise in q(x_s | x_t, x_0) for each grid step t > s."""
    previous = torch.cat((alpha_bar[1:], alpha_bar.new_ones(1)))
    # Use the full transition from s to t even when inference skips training steps.
    ratio = alpha_bar / previous
    beta = 1 - ratio
    clean_weight = previous.sqrt() * beta / (1 - alpha_bar)
    sample_weight = ratio.sqrt() * (1 - previous) / (1 - alpha_bar)
    std = ((1 - previous) / (1 - alpha_bar) * beta).sqrt()
    return torch.stack((clean_weight, sample_weight, std), dim=-1)


class DiffusionProcess(ActionDenoiser):
    """Shared training pairs and DDIM/DDPM sampling, independent of the loss."""

    def __init__(
        self, model: nn.Module, num_training_steps: int, num_inference_steps: int,
        prediction_type: str, clip_sample: bool, action_repeat: int, sampler: str, timestep_spacing: str,
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        if timestep_spacing not in ("leading", "trailing"):
            raise ValueError(f"Expected leading or trailing timestep spacing, got {timestep_spacing!r}")
        if timestep_spacing == "leading" and self.num_inference_steps == 1:
            raise ValueError("Leading timestep spacing requires at least 2 inference steps to start above t=0")
        if sampler not in ("ddim", "ddpm"):
            raise ValueError(f"Expected diffusion sampler 'ddim' or 'ddpm', got {sampler!r}")
        if prediction_type not in ("epsilon", "sample", "v_prediction"):
            raise ValueError(f"Unsupported prediction type: {prediction_type}")

        self.sampler = sampler
        self.prediction_type = prediction_type
        self.clip_range = 1.0 if clip_sample else None
        scheduler = DDPMScheduler(
            num_train_timesteps=num_training_steps,
            beta_schedule="squaredcos_cap_v2",
            timestep_spacing=timestep_spacing,
        )
        scheduler.set_timesteps(self.num_inference_steps)
        # x_t = alpha_t * x_0 + sigma_t * epsilon. Take the roots before any BF16 conversion.
        alpha_bar = scheduler.alphas_cumprod
        levels = torch.stack((alpha_bar.sqrt(), (1 - alpha_bar).sqrt()), dim=-1)
        self.register_buffer("noise_levels", levels, persistent=False)
        # diffusers 0.27 can append -1 through floating-point arange for trailing grids.
        self.register_buffer("timesteps", scheduler.timesteps[:self.num_inference_steps], persistent=False)
        # Both samplers end at x_0 (alpha=1, sigma=0).
        grid = torch.cat((levels[self.timesteps], levels.new_tensor([[1, 0]])))
        self.register_buffer("sampling_levels", grid, persistent=False)
        if sampler == "ddpm":
            self.register_buffer("posterior", ddpm_posterior(alpha_bar[self.timesteps]), persistent=False)

    def training_prediction(self, cond: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        actions = self.repeat_actions(cond, actions)
        noise = torch.randn_like(actions)
        timestep = torch.randint(len(self.noise_levels), (len(actions),), device=actions.device)
        alpha, sigma = self.noise_levels[timestep].float().view(-1, 1, 1, 2).unbind(-1)
        x_t = (alpha * actions + sigma * noise).to(actions.dtype)
        if self.prediction_type == "epsilon":
            target = noise
        elif self.prediction_type == "sample":
            target = actions
        else:
            target = (alpha * noise - sigma * actions).to(actions.dtype)
        return self.model(x=x_t, timestep=timestep, context=cond), target

    def predict_x0(self, sample, output, alpha, sigma):
        if self.prediction_type == "sample":
            return output
        if self.prediction_type == "epsilon":
            return (sample - sigma * output) / alpha
        return alpha * sample - sigma * output

    def predict_noise(self, sample, output, alpha, sigma):
        """DDIM uses the original prediction to recover epsilon before clipping x_0."""
        if self.prediction_type == "sample":
            return (sample - alpha * output) / sigma
        if self.prediction_type == "epsilon":
            return output
        return alpha * output + sigma * sample

    @torch.no_grad()
    def conditional_sample(
        self, cond: torch.Tensor, *, noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None, rtc: RTCGuidance | None = None,
        grad_last_step: bool = False,
    ) -> torch.Tensor:
        alpha, sigma = self.sampling_levels.float().unbind(-1)
        if self.sampler == "ddpm":
            clean_weight, sample_weight, std = self.posterior.float().unbind(-1)
        if rtc is not None:
            if grad_last_step:
                raise ValueError("RTC requires inference without last-step training")
            # RTC shifts x_0 by sigma_t times the capped correction at fixed x_t.
            if self.sampler == "ddpm":
                guidance = clean_weight * sigma[:-1]
            else:
                guidance = alpha[1:] * sigma[:-1] - alpha[:-1] * sigma[1:]
            guidance *= (alpha[:-1] * sigma[:-1]).reciprocal().clamp(max=rtc.cap)

        predict = self.model.prepare_sampling(cond, self.timesteps)
        sample = self.initial_sample(cond, noise, generator)
        for i in range(self.num_inference_steps):
            final = i == self.num_inference_steps - 1
            with torch.set_grad_enabled(rtc is not None or (grad_last_step and final)):
                if rtc is not None:
                    sample.requires_grad_()
                model_output = predict(sample, i)
                x0_pred = self.predict_x0(sample, model_output, alpha[i], sigma[i])
                if rtc is not None:
                    correction = rtc.correction(x0_pred, sample, self.clip_range)
                if self.clip_range is not None:
                    x0_pred = x0_pred.clamp(-self.clip_range, self.clip_range)
                # Both samplers end at x_0. Keep the last cast in the gradient scope.
                if final and rtc is None:
                    return x0_pred.float()
            if self.sampler == "ddim":
                noise_pred = self.predict_noise(sample, model_output, alpha[i], sigma[i])
                sample = alpha[i + 1] * x0_pred + sigma[i + 1] * noise_pred
            else:
                sample = clean_weight[i] * x0_pred + sample_weight[i] * sample
                if not final:
                    innovation = torch.randn(sample.shape, device=cond.device, dtype=torch.float32, generator=generator)
                    sample.add_(std[i] * innovation)
            if rtc is not None:
                sample.add_(guidance[i] * correction)

        if rtc is not None and self.clip_range is not None:
            sample.clamp_(-self.clip_range, self.clip_range)
        return sample


class DiffusionDecoder(DiffusionProcess):
    def forward(self, cond: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, dict]:
        model_output, target = self.training_prediction(cond, actions)
        return F.mse_loss(model_output.float(), target.float()), {}
