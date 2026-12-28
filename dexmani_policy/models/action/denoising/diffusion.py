"""Action diffusion with a shared training objective and DDIM or DDPM sampling."""

import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch import Tensor, nn
from torch.nn import functional as F

from .base import ActionDenoiser
from .rtc import RTCGuidance


def ddpm_posterior(alpha_bar: Tensor) -> Tensor:
    """Coefficients of x_0, x_t and fresh noise in q(x_s | x_t, x_0) for each grid step t > s."""
    # The grid runs from noisy t to cleaner s. The last transition ends at alpha_bar_s = 1.
    alpha_bar_s = torch.cat((alpha_bar[1:], alpha_bar.new_ones(1)))
    step_alpha = alpha_bar / alpha_bar_s
    step_beta = 1 - step_alpha

    clean_weight = alpha_bar_s.sqrt() * step_beta / (1 - alpha_bar)
    sample_weight = step_alpha.sqrt() * (1 - alpha_bar_s) / (1 - alpha_bar)
    std = ((1 - alpha_bar_s) / (1 - alpha_bar) * step_beta).sqrt()
    return torch.stack((clean_weight, sample_weight, std), dim=-1)


class DiffusionDecoder(ActionDenoiser):
    """Train on a cosine noise schedule and sample on a possibly coarser DDIM or DDPM grid."""

    def __init__(
        self,
        model: nn.Module,
        num_training_steps: int,
        num_inference_steps: int,
        prediction_type: str,
        clip_sample: bool,
        action_repeat: int,
        sampler: str,
        timestep_spacing: str,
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
            num_train_timesteps=num_training_steps, beta_schedule="squaredcos_cap_v2", timestep_spacing=timestep_spacing
        )
        scheduler.set_timesteps(self.num_inference_steps)

        # x_t = alpha_t * x_0 + sigma_t * epsilon. Take the roots before any BF16 conversion.
        alpha_bar = scheduler.alphas_cumprod
        levels = torch.stack((alpha_bar.sqrt(), (1 - alpha_bar).sqrt()), dim=-1)
        self.register_buffer("noise_levels", levels, persistent=False)

        # Floating-point trailing grids can include an extra -1.
        self.register_buffer("timesteps", scheduler.timesteps[: self.num_inference_steps], persistent=False)

        # Both samplers end at x_0 (alpha=1, sigma=0).
        grid = torch.cat((levels[self.timesteps], levels.new_tensor([[1, 0]])))
        self.register_buffer("sampling_levels", grid, persistent=False)
        if sampler == "ddpm":
            self.register_buffer("posterior", ddpm_posterior(alpha_bar[self.timesteps]), persistent=False)

    def forward(self, cond: Tensor, actions: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        actions = self.repeat_actions(cond, actions)
        noise = torch.randn_like(actions)
        t = torch.randint(len(self.noise_levels), (len(actions),), device=actions.device)
        alpha, sigma = self.noise_levels[t].float().view(-1, 1, 1, 2).unbind(-1)
        x_t = (alpha * actions + sigma * noise).to(actions.dtype)

        if self.prediction_type == "epsilon":
            target = noise
        elif self.prediction_type == "sample":
            target = actions
        else:
            target = (alpha * noise - sigma * actions).to(actions.dtype)

        pred = self.model(x=x_t, timestep=t, context=cond)
        return F.mse_loss(pred.float(), target.float()), {}

    def predict_x0(self, sample: Tensor, output: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        """Recover the clean action using x_t = alpha*x_0 + sigma*epsilon and v = alpha*epsilon - sigma*x_0."""
        if self.prediction_type == "sample":
            return output
        if self.prediction_type == "epsilon":
            return (sample - sigma * output) / alpha
        return alpha * sample - sigma * output

    def predict_noise(self, sample: Tensor, output: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        """DDIM uses the original prediction to recover epsilon before clipping x_0."""
        if self.prediction_type == "sample":
            return (sample - alpha * output) / sigma
        if self.prediction_type == "epsilon":
            return output
        return alpha * output + sigma * sample

    @torch.no_grad()
    def conditional_sample(
        self,
        cond: Tensor,
        *,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
        rtc: RTCGuidance | None = None,
    ) -> Tensor:
        alpha, sigma = self.sampling_levels.float().unbind(-1)
        if self.sampler == "ddpm":
            clean_weight, sample_weight, std = self.posterior.float().unbind(-1)

        if rtc is not None:
            # Grid slices [:-1] and [1:] pair each current level t with its destination s.
            # RTC shifts x_0 by sigma_t times the capped correction at fixed x_t.
            if self.sampler == "ddpm":
                guidance = clean_weight * sigma[:-1]
            else:
                guidance = alpha[1:] * sigma[:-1] - alpha[:-1] * sigma[1:]
            guidance *= (alpha[:-1] * sigma[:-1]).reciprocal().clamp(max=rtc.cap)

        x_t = self.initial_sample(cond, noise, generator)

        for i in range(self.num_inference_steps):
            final = i == self.num_inference_steps - 1
            with torch.set_grad_enabled(rtc is not None):
                if rtc is not None:
                    x_t.requires_grad_()

                pred = self.model(x_t, self.timesteps[i], cond)
                x0_pred = self.predict_x0(x_t, pred, alpha[i], sigma[i])

                if rtc is not None:
                    correction = rtc.correction(x0_pred, x_t, self.clip_range)

            if self.clip_range is not None:
                x0_pred = x0_pred.clamp(-self.clip_range, self.clip_range)

            if final and rtc is None:
                return x0_pred.float()

            if self.sampler == "ddim":
                eps_pred = self.predict_noise(x_t, pred, alpha[i], sigma[i])
                x_t = alpha[i + 1] * x0_pred + sigma[i + 1] * eps_pred
            else:
                x_t = clean_weight[i] * x0_pred + sample_weight[i] * x_t
                if not final:
                    innovation = torch.randn(x_t.shape, device=cond.device, dtype=torch.float32, generator=generator)
                    x_t.add_(std[i] * innovation)

            if rtc is not None:
                x_t.add_(guidance[i] * correction)

        if rtc is not None and self.clip_range is not None:
            x_t.clamp_(-self.clip_range, self.clip_range)
        return x_t
