"""Shared action coordinates, observation history and denoising-based prediction."""

import torch
from torch import nn

from dexmani_policy.common.actions import action_window
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.rotation import rebase_eef_rotvec
from dexmani_policy.common.validation import nonnegative_float
from dexmani_policy.models.action.denoising.rtc import RTCGuidance


class BasePolicy(nn.Module):
    """In a training window, the last observation and current action share index n_obs_steps - 1."""

    obs_encoder: nn.Module
    action_decoder: nn.Module
    normalizer: LinearNormalizer
    required_identity_fields: frozenset[str] = frozenset()
    supported_action_keys: tuple[str, ...]
    supports_rtc = False
    mask_action_padding = False
    requires_ema_for_loss = False
    decay_all_decoder_params = False
    decay_all_encoder_params = False
    compile_mode: str | None = None

    def __init__(self, horizon: int, n_obs_steps: int, *, center_rotvec: bool = False) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.action_start_index, self.future_steps = action_window(horizon, n_obs_steps)
        self.center_rotvec = center_rotvec

    @staticmethod
    def observation_fields(fields, encoder):
        """Select the fields to read before opening the demonstration store."""
        return fields

    def episode_context(self, obs: dict) -> dict:
        """Derive fixed inputs once from the initial observation of a rollout."""
        return {}

    def preprocess_obs(self, obs_dict: dict) -> dict:
        # Flattening without checking the history can mix frames from different samples.
        frames = self.normalizer.normalize(obs_dict)
        expected = (next(iter(frames.values())).shape[0], self.n_obs_steps)
        for key, value in frames.items():
            if value.shape[:2] != expected:
                raise ValueError(f"{key} requires [B,T]={expected}, got {tuple(value.shape[:2])}")
            frames[key] = value.flatten(0, 1)
        return frames

    def encode_obs(self, obs_dict: dict) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return self.obs_encoder(self.preprocess_obs(obs_dict))

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Map physical actions to normalized coordinates, keeping the same shape."""
        if self.center_rotvec:
            actions = rebase_eef_rotvec(actions)
        return self.normalizer["action"].normalize(actions)

    def unnormalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Restore physical units and the robot's rotation reference."""
        actions = self.normalizer["action"].unnormalize(actions)
        return rebase_eef_rotvec(actions) if self.center_rotvec else actions

    def loss_weight(self, batch: dict) -> int:
        """Denominator for combining microbatch means into one optimizer update."""
        return batch["action"].shape[0]

    @property
    def action_backbone(self):
        return self.action_decoder

    def compile_backbone(self, **compile_kwargs) -> None:
        self.action_backbone.compile(**compile_kwargs)
        self.compile_mode = compile_kwargs.get("mode", "default")


class DenoisingPolicy(BasePolicy):
    """Decode the full horizon before cropping to [B, horizon - n_obs_steps + 1, action_dim]."""

    @property
    def action_backbone(self):
        return self.action_decoder.model

    @property
    def noise_shape(self) -> tuple[int, int]:
        """Shape of a single initial noise trajectory, before decoding or cropping."""
        return self.action_backbone.action_shape

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return self.normalize_actions(actions)

    def forward(self, batch: dict, **loss_inputs) -> tuple[torch.Tensor, dict]:
        cond = self.encode_obs(batch["obs"])
        targets = self.encode_actions(batch["action"])
        return self.action_decoder(cond, targets, **loss_inputs)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        """Convert a denoised sequence into a full window of physical actions."""
        return self.unnormalize_actions(prediction)

    def prepare_rtc_prefix(self, prefix, delay_steps, cap, batch_size):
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
        self, obs_dict: dict, *, generator: torch.Generator | None = None, noise: torch.Tensor | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0, rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        """Return physical actions starting at the last observation, before execution truncation."""
        batch_size = next(iter(obs_dict.values())).shape[0]
        prefix = self.prepare_rtc_prefix(rtc_prefix, delay_steps, rtc_guidance_cap, batch_size)
        # CUDA graphs captured with inference tensors cannot switch to RTC gradients on PyTorch 2.4.
        inference = torch.is_inference_mode_enabled() and prefix is None and self.compile_mode is None
        with torch.inference_mode(inference), torch.no_grad():
            rtc = None
            if prefix is not None:
                prefix = self.normalize_actions(prefix)
                rtc = RTCGuidance(prefix, self.action_start_index, delay_steps, rtc_guidance_cap)
            cond = self.encode_obs(obs_dict)
            prediction = self.action_decoder.conditional_sample(cond, noise=noise, generator=generator, rtc=rtc)
            return self.decode_actions(prediction)[:, self.action_start_index:]
