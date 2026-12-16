"""Shared action coordinates, observation history and denoising-based prediction."""

import torch
from torch import nn

from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.rotation import rebase_eef_rotvec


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

    def __init__(self, horizon: int, n_obs_steps: int, *, center_rotvec: bool = False) -> None:
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.action_start_index = n_obs_steps - 1
        self.future_steps = horizon - self.action_start_index
        self.center_rotvec = center_rotvec

    @staticmethod
    def observation_fields(fields, encoder):
        """Select the fields to read before opening the demonstration store."""
        return fields

    def preprocess_obs(self, obs_dict: dict) -> dict:
        # Flattening without checking the history can mix frames from different samples.
        frames = self.normalizer.normalize(obs_dict)
        expected = (next(iter(frames.values())).shape[0], self.n_obs_steps)
        for key, value in frames.items():
            if value.shape[:2] != expected:
                raise ValueError(f"{key} requires [B,T]={expected}, got {tuple(value.shape[:2])}")
            frames[key] = value.flatten(0, 1)
        return frames

    def encode_obs(self, obs_dict: dict) -> torch.Tensor:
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

    def forward(self, batch: dict, **kwargs):
        return self.compute_loss(batch, **kwargs)

    def compile_backbone(self, **compile_kwargs) -> None:
        self.action_decoder.compile(**compile_kwargs)


class DenoisingPolicy(BasePolicy):
    """Decode the full horizon before cropping to [B, horizon - n_obs_steps + 1, action_dim]."""

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return self.normalize_actions(actions)

    def compute_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        cond = self.encode_obs(batch["obs"])
        targets = self.encode_actions(batch["action"])
        return self.action_decoder.compute_loss(cond, targets)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        """Convert a denoised sequence into a full window of physical actions."""
        return self.unnormalize_actions(prediction)

    def predict_action(
        self, obs_dict: dict, *, generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0, rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        # RTC differentiates only the noisy sample. Its condition must be a regular tensor.
        inference = torch.is_inference_mode_enabled() and rtc_prefix is None
        with torch.inference_mode(inference), torch.no_grad():
            rtc = None
            if rtc_prefix is not None:
                from dexmani_policy.models.action.denoising.rtc import RTCGuidance

                if not self.supports_rtc:
                    raise NotImplementedError(f"{type(self).__name__} does not support RTC")
                prefix = self.normalize_actions(rtc_prefix)
                rtc = RTCGuidance(prefix, self.action_start_index, delay_steps, rtc_guidance_cap)
            cond = self.encode_obs(obs_dict)
            prediction = self.action_decoder.conditional_sample(cond, generator=generator, rtc=rtc)
            return self.decode_actions(prediction)[:, self.action_start_index:]

    def compile_backbone(self, **compile_kwargs) -> None:
        self.action_decoder.model.compile(**compile_kwargs)
