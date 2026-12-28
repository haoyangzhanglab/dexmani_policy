"""Action diffusion with a shared training objective and DDIM or DDPM sampling."""

import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.action.denoising.base import ActionDenoiser
from dexmani_policy.models.action.denoising.rtc import RTCGuidance


def ddpm_posterior(alpha_bar: Tensor) -> Tensor:
    """Coefficients of x_0, x_t and fresh noise in q(x_s | x_t, x_0) for each grid step t > s."""
    # The sampling grid can skip training steps. The last transition ends at alpha_bar_s = 1.
    alpha_bar_s = torch.cat((alpha_bar[1:], alpha_bar.new_ones(1)))
    alpha_ts = alpha_bar / alpha_bar_s
    beta_ts = 1 - alpha_ts

    clean_weight = alpha_bar_s.sqrt() * beta_ts / (1 - alpha_bar)
    sample_weight = alpha_ts.sqrt() * (1 - alpha_bar_s) / (1 - alpha_bar)
    std = ((1 - alpha_bar_s) / (1 - alpha_bar) * beta_ts).sqrt()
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

        # Take both square roots in FP32 before any BF16 conversion.
        alpha_bar = scheduler.alphas_cumprod
        train_levels = torch.stack((alpha_bar.sqrt(), (1 - alpha_bar).sqrt()), dim=-1)
        self.register_buffer("noise_levels", train_levels, persistent=False)

        # Floating-point trailing grids can include an extra -1.
        timesteps = scheduler.timesteps[: self.num_inference_steps]
        self.register_buffer("timesteps", timesteps, persistent=False)

        # Append the clean endpoint so every transition has a destination, including the last.
        grid = torch.cat((train_levels[self.timesteps], train_levels.new_tensor([[1, 0]])))
        self.register_buffer("sampling_levels", grid, persistent=False)
        if sampler == "ddpm":
            self.register_buffer("posterior", ddpm_posterior(alpha_bar[self.timesteps]), persistent=False)

    def forward(self, cond: Tensor, actions: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        actions = self.repeat_actions(cond, actions)
        noise = torch.randn_like(actions)
        t = torch.randint(len(self.noise_levels), (len(actions),), device=actions.device)

        # One noise level per trajectory, shared across the horizon and action channels.
        levels = self.noise_levels[t].float().view(-1, 1, 1, 2)
        alpha, sigma = levels.unbind(-1)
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
        """Invert x_t = alpha*x_0 + sigma*epsilon with v = alpha*epsilon - sigma*x_0."""
        if self.prediction_type == "sample":
            return output
        if self.prediction_type == "epsilon":
            return (sample - sigma * output) / alpha
        return alpha * sample - sigma * output

    def predict_noise(self, sample: Tensor, output: Tensor, alpha: Tensor, sigma: Tensor) -> Tensor:
        """Recover epsilon from the original prediction even when DDIM clips x_0."""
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
        """Step from noisy x_t to cleaner x_s, ending at the clean action x_0."""
        alpha, sigma = self.sampling_levels.float().unbind(-1)
        if self.sampler == "ddpm":
            clean_weight, sample_weight, std = self.posterior.float().unbind(-1)

        if rtc is not None:
            alpha_t, sigma_t = alpha[:-1], sigma[:-1]
            if self.sampler == "ddpm":
                rtc_weight = clean_weight * sigma_t
            else:
                # At fixed x_t, a shift in x_0 also changes the DDIM noise estimate.
                alpha_s, sigma_s = alpha[1:], sigma[1:]
                rtc_weight = alpha_s * sigma_t - alpha_t * sigma_s
            rtc_weight *= (alpha_t * sigma_t).reciprocal().clamp(max=rtc.cap)

        x_t = self.initial_sample(cond, noise, generator)

        # The model expects training time t, while the coefficients follow the sampling grid.
        for step in range(self.num_inference_steps):
            final = step == self.num_inference_steps - 1

            with torch.set_grad_enabled(rtc is not None):
                if rtc is not None:
                    x_t.requires_grad_()

                pred = self.model(x_t, self.timesteps[step], cond)
                x0_pred = self.predict_x0(x_t, pred, alpha[step], sigma[step])

                if rtc is not None:
                    correction = rtc.correction(x0_pred, x_t, self.clip_range)

            if self.clip_range is not None:
                x0_pred = x0_pred.clamp(-self.clip_range, self.clip_range)

            # RTC still applies a correction on the last transition.
            if final and rtc is None:
                return x0_pred.float()

            if self.sampler == "ddim":
                eps_pred = self.predict_noise(x_t, pred, alpha[step], sigma[step])
                x_t = alpha[step + 1] * x0_pred + sigma[step + 1] * eps_pred
            else:
                x_t = clean_weight[step] * x0_pred + sample_weight[step] * x_t
                if not final:
                    step_noise = torch.randn(x_t.shape, device=cond.device, dtype=torch.float32, generator=generator)
                    x_t.add_(std[step] * step_noise)

            if rtc is not None:
                x_t.add_(rtc_weight[step] * correction)

        if rtc is not None and self.clip_range is not None:
            x_t.clamp_(-self.clip_range, self.clip_range)
        return x_t
