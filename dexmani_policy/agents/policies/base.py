from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.sampling.rtc import rtc_enabled
from dexmani_policy.common.config import (
    POINT_CLOUD_FIELDS,
    InvalidObservationError,
    positive_int,
    validate_action_window,
    validate_point_cloud,
)
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.pytorch_util import rebase_eef_rotvec


def parameter_groups(module: nn.Module, *, lr: float, weight_decay: float) -> list[dict]:
    """Decay linear, convolution and attention weights; group each trainable parameter once."""
    decay_types = (
        nn.Linear,
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ConvTranspose1d,
        nn.ConvTranspose2d,
        nn.ConvTranspose3d,
        nn.MultiheadAttention,
    )
    groups: list[dict[str, Any]] = [
        {"params": [], "lr": lr, "weight_decay": weight_decay},
        {"params": [], "lr": lr, "weight_decay": 0.0},
    ]
    modules = dict(module.named_modules())
    parameters = ((name, param) for name, param in module.named_parameters() if param.requires_grad)
    for name, param in sorted(parameters):
        owner, _, field = name.rpartition(".")
        decay = field.endswith("weight") and isinstance(modules[owner], decay_types)
        groups[0 if decay else 1]["params"].append(param)
    return groups


def module_parameter_group(module: nn.Module, *, lr: float, weight_decay: float) -> dict:
    return {
        "params": [p for p in module.parameters() if p.requires_grad],
        "lr": lr, "weight_decay": weight_decay,
    }


class Policy(nn.Module):
    required_identity_fields: frozenset[str] = frozenset()
    required_limits_fields: frozenset[str] = frozenset()
    supported_action_keys: tuple[str, ...] = ("action", "action_ee")
    supports_rtc: bool = False

    @staticmethod
    def validate_inference_steps(steps: int, agent_config: dict) -> int:
        """Validate a checkpoint's sampling budget before constructing the model."""
        return positive_int(steps, "inference_steps")

    @property
    def inference_metadata(self) -> dict:
        return {}

    @classmethod
    def build_for_training(cls, cfg, dataset, field_dims, *, checkpoint=None):
        """Build and initialize on CPU before the trainer binds optimizer/EMA parameters."""
        from dexmani_policy.training.initialization import (
            create_policy,
            initialize_policy,
        )

        model = create_policy(cfg, dataset, checkpoint=checkpoint)
        return initialize_policy(model, cfg, dataset, field_dims, checkpoint=checkpoint)

    def __init__(
        self,
        obs_encoder: nn.Module,
        action_decoder: nn.Module,
        horizon: int,
        n_obs_steps: int,
        n_action_steps: int,
        action_dim: int,
        *,
        center_rotvec: bool = False,
    ) -> None:
        super().__init__()
        validate_action_window(horizon, n_obs_steps, n_action_steps)
        positive_int(action_dim, "action_dim")
        if center_rotvec and action_dim not in (22, 44):
            raise ValueError("agent.center_rotvec requires a 22- or 44-component action_rotvec")

        self.obs_encoder = obs_encoder
        self.action_decoder = action_decoder
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.action_dim = action_dim
        self.center_rotvec = center_rotvec

        self.normalizer = LinearNormalizer()
        self.normalization_dims: dict[str, int] = {}

    @property
    def effective_config(self) -> dict:
        return {
            **getattr(self.obs_encoder, "effective_config", {}),
            **getattr(self.action_decoder, "effective_config", {}),
        }

    @property
    def action_start_index(self) -> int:
        return self.n_obs_steps - 1

    @property
    def future_steps(self) -> int:
        return self.horizon - self.action_start_index

    def configure_normalizer(self, feature_dims, feature_shapes) -> None:
        self.normalization_dims = dict(feature_dims)
        self.normalizer = LinearNormalizer(feature_shapes)

    def load_weights(self, state_dict: dict, device: str | torch.device) -> None:
        """Assign checkpoint parameters before constructing the optimizer."""
        self.load_state_dict(state_dict, strict=True, assign=True)
        self.to(device=device, dtype=torch.float32)
        self.normalizer.validate()

    def load_for_inference(self, state_dict: dict, device: str | torch.device) -> None:
        self.load_weights(state_dict, device)
        self.eval()
        for module in self.modules():
            prepare = getattr(module, "prepare_for_inference", None)
            if prepare is not None:
                prepare()

    @property
    def requires_ema_for_loss(self) -> bool:
        return bool(getattr(self.action_decoder, "requires_ema_for_loss", False))

    def training_microbatches(self, batches, ema_agent):
        options = {"ema_decoder": ema_agent.action_decoder} if self.requires_ema_for_loss else {}
        for batch in batches:
            yield batch, options

    def _preprocess_obs(self, obs_dict: dict) -> dict:
        if not obs_dict:
            return {}
        # Flattening without checking the history can mix frames from different samples.
        expected = (next(iter(obs_dict.values())).shape[0], self.n_obs_steps)
        result = {}
        for key, value in obs_dict.items():
            if value.shape[:2] != expected:
                raise ValueError(f"{key} requires [B,T]={expected}, got {tuple(value.shape[:2])}")
            if key in self.normalizer.fields:
                value = self.normalizer[key].normalize(value)
            result[key] = value.flatten(0, 1)
        return result

    def _encode_obs(self, obs_dict: dict) -> torch.Tensor:
        return self.obs_encoder(self._preprocess_obs(obs_dict))

    def _inference_condition(self, obs_dict: dict, generator: torch.Generator | None) -> torch.Tensor:
        return self._encode_obs(obs_dict)

    @property
    def decoder_action_dim(self) -> int:
        """Width of the representation generated by the action decoder."""
        return self.action_dim

    @property
    def control_action_dim(self) -> int:
        """Action dimensions sent to the environment, excluding auxiliary predictions."""
        return self.action_dim

    def _encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        if self.center_rotvec:
            actions = rebase_eef_rotvec(actions)
        return self.normalizer["action"].normalize(actions)

    def _decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        actions = self.normalizer["action"].unnormalize(prediction)
        return rebase_eef_rotvec(actions) if self.center_rotvec else actions

    def forward(
        self, batch: dict, *, log_metrics: bool = True, **kwargs
    ) -> tuple[torch.Tensor, dict]:
        return self.compute_loss(batch, log_metrics=log_metrics, **kwargs)

    def compute_loss(
        self, batch: dict, *, log_metrics: bool = True, **kwargs
    ) -> tuple[torch.Tensor, dict]:
        condition = self._encode_obs(batch["obs"])
        target = self._encode_actions(batch["action"])
        return self.action_decoder.compute_loss(
            condition, target, log_metrics=log_metrics, **kwargs
        )

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: dict,
        inference_steps: int | None = None,
        *,
        generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None,
        delay_steps: int = 0,
        rtc_guidance_cap: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        device = next(self.parameters()).device
        kwargs = {}
        if rtc_prefix is not None or type(delay_steps) is not int or delay_steps or rtc_guidance_cap:
            if not self.supports_rtc:
                raise NotImplementedError(f"{type(self).__name__} does not support RTC")
            # AdapTac samples its condition, so reject invalid requests before advancing the generator.
            batch = next(iter(obs_dict.values())).shape[0]
            guided = rtc_enabled(
                rtc_prefix, (batch, self.future_steps, self.control_action_dim),
                offset=0, delay=delay_steps, beta=rtc_guidance_cap,
            )
        else:
            guided = False
        if rtc_prefix is not None:
            if rtc_prefix.shape[-1] != self.control_action_dim:
                raise ValueError(f"Physical RTC prefix must have shape [B, L, {self.control_action_dim}]")
            if rtc_prefix.dtype == torch.bool or rtc_prefix.is_complex():
                raise ValueError("Physical RTC prefix must contain real numeric actions")
            rtc_prefix = rtc_prefix.float()
            if not rtc_prefix.isfinite().all():
                raise ValueError("Nonfinite physical RTC prefix")
            if guided:
                rtc_prefix = rtc_prefix.to(device)
                if self.center_rotvec:
                    rtc_prefix = rebase_eef_rotvec(rtc_prefix)
                field = self.normalizer["action"]
                scale = field.scale[: self.control_action_dim]
                offset = field.offset[: self.control_action_dim]
                kwargs = {
                    "rtc_prefix": rtc_prefix * scale + offset, "delay_steps": delay_steps,
                    "history_offset": self.action_start_index, "rtc_guidance_cap": rtc_guidance_cap,
                }

        obs = {}
        for key, value in obs_dict.items():
            if key in POINT_CLOUD_FIELDS:
                if value.ndim != 4 or value.shape[0] == 0 or value.shape[1] != self.n_obs_steps:
                    raise InvalidObservationError(f"{key} requires [B>0,{self.n_obs_steps},N,C], got {tuple(value.shape)}")
                if value.is_complex():
                    raise InvalidObservationError(f"{key} requires real XYZ coordinates")
                width = self.normalization_dims.get(key)
                value = value[..., :width].float()
                validate_point_cloud(key, value, width=width)
            obs[key] = value.to(device)
        condition = self._inference_condition(obs, generator)
        action_shape = (condition.shape[0], self.horizon, self.decoder_action_dim)
        prediction = self.action_decoder.predict_action(
            condition, action_shape, inference_steps=inference_steps, generator=generator, **kwargs
        )
        actions = self._decode_actions(prediction)
        return {"future_actions": actions[:, self.action_start_index :, : self.control_action_dim]}

    def compile_backbone(self, **compile_kwargs: Any) -> None:
        self.action_decoder.model = cast(
            nn.Module, torch.compile(self.action_decoder.model, **compile_kwargs)
        )

    def optimizer_groups(
        self, lr: float, obs_lr: float, weight_decay: float, obs_weight_decay: float
    ) -> list[dict]:
        return parameter_groups(
            self.action_decoder, lr=lr, weight_decay=weight_decay
        ) + parameter_groups(self.obs_encoder, lr=obs_lr, weight_decay=obs_weight_decay)
