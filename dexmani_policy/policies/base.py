"""Observation history and denoising-based action prediction."""

from typing import Any

import torch
from torch import Tensor, nn

from dexmani_policy.common.actions import action_window
from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.common.validation import nonnegative_float
from dexmani_policy.models.action.base import ActionModel
from dexmani_policy.models.action.denoising.base import ActionDenoiser
from dexmani_policy.models.action.denoising.rtc import RTCGuidance


class BasePolicy(ActionModel):
    """The last observation and current action share index n_obs_steps - 1."""

    obs_encoder: nn.Module
    episode_state: object | None = None
    state_fields: tuple[str, ...] = ()

    adaptive_pc_dim = False
    supports_rtc = False
    decay_all_encoder_params = False

    def __init__(self, horizon: int, n_obs_steps: int, *, center_rotvec: bool = False) -> None:
        super().__init__(center_rotvec=center_rotvec)
        self.n_obs_steps = n_obs_steps
        self.action_start_index, self.future_steps = action_window(horizon, n_obs_steps)

    @property
    def noise_shape(self) -> tuple[int, int] | None:
        """Direct predictors only take observations. Samplers provide their noise shape."""
        return None

    def prepare_for_inference(self) -> None:
        """Load live feature extractors or finalize the encoder after restoring weights."""

    def predict_step(self, obs_dict: dict[str, Tensor], **sampling: Any) -> tuple[Tensor, object | None]:
        """Return actions and the state to commit once the runtime accepts the plan."""
        return self.predict_action(obs_dict, **sampling), None

    def check_point_count(self, available: int) -> None:
        """Check the acquisition budget for policies that require a minimum point count."""

    def encode_obs(self, obs_dict: dict[str, Tensor]) -> Tensor:
        """Normalize aligned [B, T, ...] histories and flatten frames for the observation encoder."""
        frames = self.normalizer.normalize(obs_dict)

        # A mismatched history length would mix frames across samples after flattening.
        expected = (next(iter(frames.values())).shape[0], self.n_obs_steps)
        for key, value in frames.items():
            if value.shape[:2] != expected:
                raise ValueError(f"{key} requires [B,T]={expected}, got {tuple(value.shape[:2])}")
            frames[key] = value.flatten(0, 1)

        if len(self.state_fields) > 1:
            # The state MLP expects tactile channels after the normalized joints.
            state_key = self.state_fields[0]
            frames[state_key] = torch.cat([frames[key] for key in self.state_fields], dim=-1)

        return self.obs_encoder(frames)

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

    def forward(self, batch: PolicyBatch, **loss_inputs: nn.Module) -> tuple[Tensor, dict[str, Tensor]]:
        """Train on the full horizon in the policy's continuous, rank or latent coordinates."""
        condition = self.encode_obs(batch["obs"])
        targets = self.encode_actions(batch["action"])
        return self.action_decoder(condition, targets, **loss_inputs)

    def prepare_rtc_prefix(self, prefix: Tensor | None, delay_steps: int, cap: float, batch_size: int) -> Tensor | None:
        """Check physical actions on the input device. Transfer only an active prefix."""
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
        if type(delay_steps) is not int or not 0 <= delay_steps <= length <= self.future_steps:
            raise ValueError("Require integer 0 <= delay_steps <= RTC prefix length <= future_steps")
        nonnegative_float(cap, "rtc_guidance_cap")
        if length == 0 or cap == 0:
            return None

        if prefix.is_complex() or prefix.dtype == torch.bool:
            raise ValueError("Physical RTC prefix requires real actions")
        prefix = prefix.float()
        if not torch.isfinite(prefix).all():
            raise ValueError("Nonfinite physical RTC prefix")
        return prefix.to(scale.device, non_blocking=True)

    def predict_action(
        self,
        obs_dict: dict[str, Tensor],
        *,
        generator: torch.Generator | None = None,
        noise: Tensor | None = None,
        rtc_prefix: Tensor | None = None,
        delay_steps: int = 0,
        rtc_guidance_cap: float = 0.0,
    ) -> Tensor:
        """Return physical actions starting at the last observation, before execution truncation."""
        batch_size = next(iter(obs_dict.values())).shape[0]
        physical_prefix = self.prepare_rtc_prefix(
            rtc_prefix, delay_steps=delay_steps, cap=rtc_guidance_cap, batch_size=batch_size
        )

        # CUDA graphs captured with inference tensors cannot switch to RTC gradients on PyTorch 2.4.
        inference = torch.is_inference_mode_enabled() and physical_prefix is None and not self.compiled
        with torch.inference_mode(inference), torch.no_grad():
            rtc = None
            if physical_prefix is not None:
                # RTC compares commands in the same coordinates used for training targets.
                prefix = self.encode_actions(physical_prefix)
                rtc = RTCGuidance(prefix, offset=self.action_start_index, delay=delay_steps, cap=rtc_guidance_cap)

            condition = self.encode_obs(obs_dict)
            prediction = self.action_decoder.conditional_sample(condition, noise=noise, generator=generator, rtc=rtc)

            # A latent decoder can expand a single token into several physical steps.
            actions = self.decode_actions(prediction)
            return actions[:, self.action_start_index :]
