"""Rectified and consistency flow matching with independent training grids and inference NFE."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from dexmani_policy.common.config import positive_float, positive_int

from .backbones.ditx import DiTX
from .sampling.rtc import rtc_flow_velocity
from .sampling.time_sampling import TimeSampler


def interpolate_flow(noise, target, timestep):
    return (1.0 - timestep) * noise + timestep * target


class FlowDecoder(nn.Module):
    target_t_sample_mode: str | None = None
    inference_init = "gaussian"

    def __init__(self, model: nn.Module, num_inference_steps: int, action_repeat: int):
        super().__init__()
        self.model = model
        self.num_inference_steps = positive_int(num_inference_steps, "num_inference_steps")
        self.action_repeat = positive_int(action_repeat, "action_repeat")

    def build_sampling_velocity(self, cond, timesteps):
        kwargs = {"context": cond}
        if not self.model.training and len(timesteps) > 1:
            kwargs["context_kv"] = self.model.prepare_context_kv(cond)

        target_times = None
        if self.target_t_sample_mode is not None:
            dt = 1.0 / len(timesteps)
            target_times = (
                torch.full_like(timesteps, dt)
                if self.target_t_sample_mode == "relative" else timesteps + dt
            )

        def velocity(sample, index, timestep):
            t = timestep.expand(sample.shape[0])
            if target_times is not None:
                kwargs["target_t"] = target_times[index].expand_as(t)
            return self.model(x=sample, timestep=t, **kwargs)

        return velocity

    def predict_action(
        self,
        cond: torch.Tensor,
        action_shape: tuple[int, ...],
        inference_steps: int | None = None,
        *,
        generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None,
        delay_steps: int = 0,
        history_offset: int = 0,
        rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        steps = (
            self.num_inference_steps if inference_steps is None
            else positive_int(inference_steps, "inference_steps")
        )
        rtc_context: torch.inference_mode | nullcontext[None] = (
            torch.inference_mode(False) if rtc_prefix is not None else nullcontext()
        )
        with rtc_context, torch.no_grad():
            if rtc_prefix is not None:
                # RTC differentiates through x, and autograd may need to save the condition.
                cond = cond.detach().clone()
            if self.inference_init == "zeros":
                sample = torch.zeros(action_shape, device=cond.device, dtype=torch.float32)
            else:
                sample = torch.randn(action_shape, device=cond.device, dtype=torch.float32, generator=generator)
            timesteps = torch.arange(steps, device=cond.device, dtype=torch.float32) / steps
            velocity = self.build_sampling_velocity(cond, timesteps)
            if rtc_prefix is not None:
                velocity = rtc_flow_velocity(
                    velocity, timesteps, rtc_prefix, delay_steps, history_offset, rtc_guidance_cap,
                )
            dt = 1.0 / steps
            for index, timestep in enumerate(timesteps):
                sample = torch.add(sample, velocity(sample, index, timestep), alpha=dt)
            return sample


class RectifiedFlow(FlowDecoder):
    requires_ema_for_loss = False

    def __init__(
        self,
        model: nn.Module,
        num_inference_steps: int = 10,
        *,
        time_sample_mode: str = "beta",
        time_shift_alpha: float = 3.0,
        action_repeat: int = 4,
        share_context_kv: bool = False,
        inference_init: str = "gaussian",
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        if time_sample_mode not in {"beta", "uniform", "shifted_uniform"}:
            raise ValueError(f"Unsupported RectifiedFlow time sampling mode: {time_sample_mode}")
        if time_sample_mode == "shifted_uniform":
            time_shift_alpha = positive_float(time_shift_alpha, "time_shift_alpha")
        if inference_init not in {"gaussian", "zeros"}:
            raise ValueError(f"Unsupported RectifiedFlow inference initialization: {inference_init}")

        self.time_sampler = TimeSampler()
        self.share_context_kv = share_context_kv
        self.time_sample_mode = time_sample_mode
        self.time_shift_alpha = time_shift_alpha
        self.inference_init = inference_init

    def compute_loss(
        self,
        cond: torch.Tensor,
        actions: torch.Tensor,
        *,
        log_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        model_kwargs = {}
        if self.action_repeat > 1:
            actions = actions.repeat_interleave(self.action_repeat, dim=0)
            if self.share_context_kv:
                model_kwargs["action_repeat"] = self.action_repeat
            else:
                cond = cond.repeat_interleave(self.action_repeat, dim=0)
        xt, t, target_v = self.sample_training_pair(actions)
        pred_v = self.model(x=xt, timestep=t, context=cond, **model_kwargs)
        loss = F.mse_loss(pred_v.float(), target_v.float())
        return loss, {"loss": loss.detach()} if log_metrics else {}

    def sample_training_pair(
        self, actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = actions.shape[0]
        noise = torch.randn_like(actions)
        t = self.time_sampler.sample(
            batch_size,
            mode=self.time_sample_mode,
            device=actions.device,
            time_shift_alpha=self.time_shift_alpha,
        )
        t_view = t.view(batch_size, *([1] * (actions.ndim - 1)))
        xt = interpolate_flow(noise, actions, t_view)
        target_v = actions - noise
        return xt, t, target_v


def build_ditx_flow(
    *, horizon: int, action_dim: int, n_obs_steps: int, obs_token_dim: int,
    hidden_dim: int, n_layers: int, n_head: int, mlp_ratio: float, p_drop_attn: float,
    timestep_embed_dim: int, qkv_bias: bool, qk_norm: bool, factorized: bool,
    num_inference_steps: int, action_repeat: int, time_sample_mode: str, time_shift_alpha: float,
) -> RectifiedFlow:
    backbone = DiTX(
        horizon=horizon, action_dim=action_dim, n_obs_steps=n_obs_steps, obs_token_dim=obs_token_dim,
        hidden_dim=hidden_dim, n_layers=n_layers, n_head=n_head, mlp_ratio=mlp_ratio,
        p_drop_attn=p_drop_attn, timestep_embed_dim=timestep_embed_dim, qkv_bias=qkv_bias, qk_norm=qk_norm,
        factorized=factorized,
    )
    return RectifiedFlow(
        model=backbone, num_inference_steps=num_inference_steps, action_repeat=action_repeat,
        share_context_kv=True, time_sample_mode=time_sample_mode, time_shift_alpha=time_shift_alpha,
    )


class ConsistencyFlow(FlowDecoder):
    requires_ema_for_loss = True

    def __init__(
        self,
        model: nn.Module,
        num_inference_steps: int = 10,
        denoise_timesteps: int = 10,
        flow_batch_ratio: float = 0.75,
        t_sample_mode_for_flow: str = "beta",
        t_sample_mode_for_consistency: str = "discrete",
        dt_sample_mode_for_consistency: str = "uniform",
        target_t_sample_mode: str = "relative",
        action_repeat: int = 1,
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        if not 0 < flow_batch_ratio < 1:
            raise ValueError("flow_batch_ratio must be between 0 and 1")
        if target_t_sample_mode not in {"relative", "absolute"}:
            raise ValueError("target_t_sample_mode must be either 'relative' or 'absolute'")
        for name, mode in (
            ("t_sample_mode_for_flow", t_sample_mode_for_flow),
            ("t_sample_mode_for_consistency", t_sample_mode_for_consistency),
            ("dt_sample_mode_for_consistency", dt_sample_mode_for_consistency),
        ):
            if mode not in {"beta", "uniform", "discrete"}:
                raise ValueError(f"{name} must be 'beta', 'uniform', or 'discrete', got {mode!r}")

        self.flow_batch_ratio = flow_batch_ratio
        self.t_sample_mode_for_flow = t_sample_mode_for_flow
        self.t_sample_mode_for_consistency = t_sample_mode_for_consistency
        self.dt_sample_mode_for_consistency = dt_sample_mode_for_consistency
        self.target_t_sample_mode = target_t_sample_mode

        self.time_sampler = TimeSampler(num_steps=denoise_timesteps)

    def sample_flow_targets(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        batch_size = actions.shape[0]
        t = self.time_sampler.sample(
            batch_size,
            mode=self.t_sample_mode_for_flow,
            device=actions.device,
        )
        t_view = t.view(batch_size, *([1] * (actions.ndim - 1)))
        target_t = torch.zeros_like(t) if self.target_t_sample_mode == "relative" else t

        x0 = torch.randn_like(actions)
        return {
            "xt": interpolate_flow(x0, actions, t_view),
            "t": t,
            "target_t": target_t,
            "vt_target": actions - x0,
        }

    def sample_consistency_targets(
        self,
        actions: torch.Tensor,
        cond: torch.Tensor,
        ema_model: nn.Module,
    ) -> dict[str, torch.Tensor]:
        batch_size = actions.shape[0]
        t = self.time_sampler.sample(
            batch_size,
            mode=self.t_sample_mode_for_consistency,
            device=actions.device,
        )
        dt = self.time_sampler.sample(
            batch_size,
            mode=self.dt_sample_mode_for_consistency,
            device=actions.device,
        )
        t_next = torch.clamp(t + dt, max=1.0)

        if self.target_t_sample_mode == "relative":
            target_t = target_t_next = dt
        else:
            target_t_next = t_next + dt
            target_t = t_next

        t_view = t.view(batch_size, *([1] * (actions.ndim - 1)))
        t_next_view = t_next.view(batch_size, *([1] * (actions.ndim - 1)))

        x0 = torch.randn_like(actions)
        xt = interpolate_flow(x0, actions, t_view)
        xt_next = interpolate_flow(x0, actions, t_next_view)

        with torch.no_grad():
            v_to_target = ema_model(
                x=xt_next,
                timestep=t_next,
                target_t=target_t_next,
                context=cond,
            )

        pred_x1 = xt_next + v_to_target * (1.0 - t_next_view)
        denominator = (1.0 - t_view).clamp_min(1e-6)
        vt_target = (pred_x1 - xt) / denominator

        return {
            "xt": xt,
            "t": t,
            "target_t": target_t,
            "vt_target": vt_target,
        }

    def compute_loss(
        self,
        cond: torch.Tensor,
        actions: torch.Tensor,
        *,
        ema_decoder: "ConsistencyFlow",
        log_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = actions.shape[0]

        if batch_size < 2:
            raise ValueError(
                "ConsistencyFlow requires micro-batch >= 2 for flow/consistency groups; "
                "gradient accumulation cannot repair this. Use RectifiedFlow for pure flow."
            )

        flow_batch_size = max(1, min(batch_size - 1, int(batch_size * self.flow_batch_ratio)))

        flow_actions, consistency_actions = actions[:flow_batch_size], actions[flow_batch_size:]
        if self.action_repeat > 1:
            flow_actions = flow_actions.repeat_interleave(self.action_repeat, dim=0)
            consistency_actions = consistency_actions.repeat_interleave(self.action_repeat, dim=0)
            # The flow group is already first, so one repeat serves student and teacher.
            cond = cond.repeat_interleave(self.action_repeat, dim=0)

        flow_targets = self.sample_flow_targets(flow_actions)
        consistency_targets = self.sample_consistency_targets(
            consistency_actions, cond[len(flow_actions):], ema_decoder.model,
        )

        pred = self.model(
            x=torch.cat([flow_targets["xt"], consistency_targets["xt"]]),
            timestep=torch.cat([flow_targets["t"], consistency_targets["t"]]),
            target_t=torch.cat([flow_targets["target_t"], consistency_targets["target_t"]]),
            context=cond,
        )
        pred_flow, pred_consistency = pred.split([len(flow_actions), len(consistency_actions)])

        loss_flow = F.mse_loss(pred_flow.float(), flow_targets["vt_target"].float())
        loss_consistency = F.mse_loss(pred_consistency.float(), consistency_targets["vt_target"].float())

        # Sample proportions are not loss weights.
        loss = loss_flow + loss_consistency
        if not log_metrics:
            return loss, {}

        metrics = {
            "loss": loss.detach(),
            "loss_flow": loss_flow.detach(),
            "loss_consistency": loss_consistency.detach(),
        }
        return loss, metrics
