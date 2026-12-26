"""Shared action coordinates, observation history and denoising-based prediction."""

from collections.abc import Callable

import torch
from torch import nn

from dexmani_policy.common.actions import action_window
from dexmani_policy.common.normalizer import LinearNormalizer, normalize_actions
from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.common.rotation import rebase_eef_rotvec
from dexmani_policy.common.validation import nonnegative_float
from dexmani_policy.models.action.denoising.base import ActionDenoiser
from dexmani_policy.models.action.denoising.rtc import RTCGuidance


class BasePolicy(nn.Module):
    """In a training window, the last observation and current action share index n_obs_steps - 1."""

    obs_encoder: nn.Module
    action_decoder: nn.Module
    normalizer: LinearNormalizer
    supported_action_keys: tuple[str, ...]
    supports_rtc = False
    mask_action_padding = False
    teacher_inputs: Callable[[], dict[str, nn.Module]] | None = None
    decay_all_decoder_params = False
    decay_all_encoder_params = False

    def __init__(self, horizon: int, n_obs_steps: int, *, center_rotvec: bool = False) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.action_start_index, self.future_steps = action_window(horizon, n_obs_steps)
        self.center_rotvec = center_rotvec

    def prepare_for_inference(self) -> None:
        """Apply model-specific optimizations after restoring evaluation weights."""

    def check_point_count(self, available: int) -> None:
        """Check the acquisition budget for policies that require a minimum point count."""

    def encode_obs(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        """Map [B, T, ...] sensor histories to global features or frame-major tokens.

        Encoders process B*T frames and restore the batch axis before returning
        [B, D] global conditions or [B, T*N, D] tokens for cross-attention.
        """
        # Flattening without checking the history can mix frames from different samples.
        frames = self.normalizer.normalize(obs_dict)
        expected = (next(iter(frames.values())).shape[0], self.n_obs_steps)
        for key, value in frames.items():
            if value.shape[:2] != expected:
                raise ValueError(f"{key} requires [B,T]={expected}, got {tuple(value.shape[:2])}")
            frames[key] = value.flatten(0, 1)
        return self.obs_encoder(frames)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Continuous policies use normalized actions directly as training targets."""
        return normalize_actions(actions, self.normalizer["action"], center_rotvec=self.center_rotvec)

    def decode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Restore physical units and the robot's rotation reference."""
        actions = self.normalizer["action"].unnormalize(actions)
        return rebase_eef_rotvec(actions) if self.center_rotvec else actions

    def compile_backbone(self, *, mode: str) -> None:
        self.action_decoder.compile(mode=mode)


class DenoisingPolicy(BasePolicy):
    """Decode the full horizon before cropping to [B, horizon - n_obs_steps + 1, action_dim]."""

    action_decoder: ActionDenoiser
    compiled = False

    def compile_backbone(self, *, mode: str) -> None:
        self.action_decoder.model.compile(mode=mode)
        self.compiled = True

    @property
    def noise_shape(self) -> tuple[int, int]:
        """Shape of a single initial noise trajectory, before decoding or cropping."""
        return self.action_decoder.noise_shape

    def forward(self, batch: PolicyBatch, **loss_inputs: nn.Module) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Train on the full horizon in the policy's continuous, rank or latent coordinates."""
        condition = self.encode_obs(batch["obs"])
        targets = self.encode_actions(batch["action"])
        return self.action_decoder(condition, targets, **loss_inputs)

    def prepare_rtc_prefix(
        self, prefix: torch.Tensor | None, delay_steps: int, cap: float, batch_size: int
    ) -> torch.Tensor | None:
        """Check physical actions on the input device. Transfer only an active prefix."""
        if type(delay_steps) is not int or delay_steps < 0:
            raise ValueError("delay_steps must be a nonnegative integer")
        nonnegative_float(cap, "rtc_guidance_cap")
        if not self.supports_rtc and (prefix is not None or delay_steps or cap):
            raise NotImplementedError("This policy does not support RTC")
        if prefix is None:
            if delay_steps:
                raise ValueError("delay_steps must be zero without an RTC prefix")
            return None

        scale = self.normalizer["action"].scale
        action_dim = scale.shape[-1]
        if prefix.ndim != 3 or prefix.shape[0] != batch_size or prefix.shape[-1] != action_dim:
            raise ValueError(f"Physical RTC prefix requires [{batch_size}, L, {action_dim}]")
        length = prefix.shape[1]
        if not delay_steps <= length <= self.future_steps:
            raise ValueError("Require delay_steps <= RTC prefix length <= future_steps")
        if prefix.is_complex() or prefix.dtype == torch.bool:
            raise ValueError("Physical RTC prefix requires real actions")
        prefix = prefix.float()
        if not torch.isfinite(prefix).all():
            raise ValueError("Nonfinite physical RTC prefix")
        if length == 0 or cap == 0:
            return None
        return prefix.to(scale.device, non_blocking=True)

    def predict_action(
        self,
        obs_dict: dict[str, torch.Tensor],
        *,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
        rtc_prefix: torch.Tensor | None = None,
        delay_steps: int = 0,
        rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        """Return physical actions starting at the last observation, before execution truncation."""
        batch_size = next(iter(obs_dict.values())).shape[0]
        prefix = self.prepare_rtc_prefix(rtc_prefix, delay_steps, rtc_guidance_cap, batch_size)
        # CUDA graphs captured with inference tensors cannot switch to RTC gradients on PyTorch 2.4.
        inference = torch.is_inference_mode_enabled() and prefix is None and not self.compiled
        with torch.inference_mode(inference), torch.no_grad():
            rtc = None
            if prefix is not None:
                prefix = self.encode_actions(prefix)
                rtc = RTCGuidance(prefix, self.action_start_index, delay_steps, rtc_guidance_cap)
            cond = self.encode_obs(obs_dict)
            prediction = self.action_decoder.conditional_sample(cond, noise=noise, generator=generator, rtc=rtc)
            return self.decode_actions(prediction)[:, self.action_start_index :]
