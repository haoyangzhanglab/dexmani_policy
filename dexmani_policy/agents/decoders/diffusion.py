"""Action diffusion with squared-cosine training noise and DDIM sampling."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from torch import nn

from dexmani_policy.common.validation import positive_int

from .rtc import prefix_correction, soft_prefix_mask


class DiffusionDecoder(nn.Module):
    def __init__(
        self, model: nn.Module, num_training_steps: int, num_inference_steps: int,
        prediction_type: str, clip_sample: bool, action_repeat: int,
    ) -> None:
        super().__init__()
        self.action_repeat = positive_int(action_repeat, "action_repeat")
        if positive_int(num_inference_steps, "num_inference_steps") == 1:
            raise ValueError("num_inference_steps must be at least 2 for leading DDIM; 1 NFE starts at t=0")
        if type(clip_sample) is not bool:
            raise TypeError("agent.decoder.clip_sample must be a bool")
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

    def compute_loss(
        self, cond: torch.Tensor, actions: torch.Tensor, *, log_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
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

        loss = F.mse_loss(pred.float(), target.float())
        return loss, {"loss": loss.detach()} if log_metrics else {}

    def predict_x0_and_noise(self, sample, output, alpha, sigma):
        """Recover x_0 and epsilon before clipping, as in DDIM with eta=0."""
        if self.prediction_type == "sample":
            return output, (sample - alpha * output) / sigma
        if self.prediction_type == "epsilon":
            return (sample - sigma * output) / alpha, output
        return alpha * sample - sigma * output, alpha * output + sigma * sample

    def predict_action(
        self, cond: torch.Tensor, *, generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0,
        history_offset: int = 0, rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        action_shape = (cond.shape[0], *self.model.action_shape)
        guided = rtc_prefix is not None
        rtc_context = torch.inference_mode(False) if guided else nullcontext()
        with rtc_context, torch.no_grad():
            alpha, sigma = self.ddim_levels.float().unbind(-1)
            if guided:
                # An inference tensor cannot be saved for the gradient with respect to x.
                cond = cond.detach().clone()
                weights = soft_prefix_mask(rtc_prefix, delay_steps)
                guidance = alpha[1:] * sigma[:-1] - alpha[:-1] * sigma[1:]
                guidance *= (alpha[:-1] * sigma[:-1]).reciprocal().clamp(max=rtc_guidance_cap)

            sample = torch.randn(action_shape, device=cond.device, dtype=torch.float32, generator=generator)
            for i, timestep in enumerate(self.timesteps):
                with torch.set_grad_enabled(guided):
                    sample.requires_grad_(guided)
                    output = self.model(x=sample, timestep=timestep, context=cond)
                    clean, noise = self.predict_x0_and_noise(sample, output, alpha[i], sigma[i])
                    if guided:
                        correction = prefix_correction(
                            clean, sample, rtc_prefix, weights, history_offset, self.clip_range,
                        )
                if self.clip_range is not None:
                    clean = clean.clamp(-self.clip_range, self.clip_range)
                sample = alpha[i + 1] * clean + sigma[i + 1] * noise
                if guided:
                    sample.add_(guidance[i] * correction)

            if guided and self.clip_range is not None:
                sample.clamp_(-self.clip_range, self.clip_range)
            return sample
