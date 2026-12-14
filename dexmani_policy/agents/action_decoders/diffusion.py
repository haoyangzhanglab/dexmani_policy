"""Action diffusion with squared-cosine training noise and DDIM sampling."""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from torch import nn

from dexmani_policy.common.config import positive_int

from .rtc import ddim_guidance, denoised_estimate, prefix_correction, soft_mask


class Diffusion(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        num_training_steps: int,
        num_inference_steps: int,
        prediction_type: str,
        clip_sample: bool,
        action_repeat: int,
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
        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=num_training_steps,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=clip_sample,
            set_alpha_to_one=True,
            steps_offset=0,
            timestep_spacing="leading",
            prediction_type=prediction_type,
        )
        self.noise_scheduler.set_timesteps(num_inference_steps)

    def compute_loss(
        self,
        cond: torch.Tensor,
        actions: torch.Tensor,
        *,
        log_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.action_repeat > 1:
            cond = cond.repeat_interleave(self.action_repeat, dim=0)
            actions = actions.repeat_interleave(self.action_repeat, dim=0)
        scheduler = self.noise_scheduler
        noise = torch.randn_like(actions)
        timestep = torch.randint(
            scheduler.config.num_train_timesteps,
            (actions.shape[0],),
            device=actions.device,
        )

        scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(actions.device)
        # BF16 can round alpha_bar to one and erase low-noise training steps.
        alpha_bar = scheduler.alphas_cumprod[timestep].float().view(-1, 1, 1)
        alpha, sigma = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
        noisy_samples = (alpha * actions + sigma * noise).to(actions.dtype)
        pred = self.model(x=noisy_samples, timestep=timestep, context=cond)

        pred_type = scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = actions
        else:
            target = (alpha * noise - sigma * actions).to(actions.dtype)

        loss = F.mse_loss(pred.float(), target.float())
        return loss, {"loss": loss.detach()} if log_metrics else {}

    def predict_action(
        self,
        cond: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None,
        delay_steps: int = 0,
        history_offset: int = 0,
        rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        action_shape = (cond.shape[0], *self.model.action_shape)
        # Scheduler tensors are not module buffers; restored and trained instances need the same device.
        scheduler = self.noise_scheduler
        scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(cond.device)
        scheduler.final_alpha_cumprod = scheduler.final_alpha_cumprod.to(cond.device)
        guided = rtc_prefix is not None
        rtc_context = torch.inference_mode(False) if guided else nullcontext()
        with rtc_context, torch.no_grad():
            timesteps = scheduler.timesteps.to(cond.device)
            if guided:
                # An inference tensor cannot be saved for the gradient with respect to x.
                cond = cond.detach().clone()
                weights = soft_mask(rtc_prefix, delay_steps)
                clip_range = scheduler.config.clip_sample_range if scheduler.config.clip_sample else None
                alpha, sigma, guidance = ddim_guidance(scheduler, timesteps, rtc_guidance_cap)

            sample = torch.randn(action_shape, device=cond.device, dtype=torch.float32, generator=generator)
            for i, timestep in enumerate(scheduler.timesteps.tolist()):
                with torch.set_grad_enabled(guided):
                    sample.requires_grad_(guided)
                    output = self.model(x=sample, timestep=timesteps[i], context=cond)
                    if guided:
                        clean = denoised_estimate(output, sample, alpha[i], sigma[i], scheduler.config.prediction_type)
                        correction = prefix_correction(clean, sample, rtc_prefix, weights, history_offset, clip_range)
                sample = scheduler.step(output.detach(), timestep, sample, generator=generator).prev_sample
                if guided:
                    sample.add_(guidance[i] * correction)

            if guided and clip_range is not None:
                sample.clamp_(-clip_range, clip_range)
            return sample
