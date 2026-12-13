from __future__ import annotations

from typing import Any

import torch
from hydra.utils import instantiate
from torch import nn

from dexmani_policy.common.config import positive_int, validate_action_window
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.pytorch_util import rebase_eef_rotvec


def instantiate_policy(cfg) -> Policy:
    """Build the same policy and affine buffers for training, resume and deployment."""
    horizon, n_obs_steps = cfg["horizon"], cfg["n_obs_steps"]
    validate_action_window(horizon, n_obs_steps, cfg["n_action_steps"])
    agent = cfg["agent"]
    action_dim = positive_int(agent["action_dim"], "action_dim")
    if agent.get("center_rotvec") and action_dim not in (22, 44):
        raise ValueError("agent.center_rotvec requires a 22- or 44-component action_rotvec")
    if agent.get("decoder", {}).get("clip_sample") and cfg["normalization"]["action"] != "limits":
        raise ValueError(
            "DDIM clips actions to [-1, 1]. Use normalization.action=limits or agent.decoder.clip_sample=false"
        )

    policy = instantiate(agent, horizon=horizon, n_obs_steps=n_obs_steps, _convert_="all")
    policy.normalizer = LinearNormalizer(
        cfg["normalization_dims"], cfg["normalization"], required_identity_fields=policy.required_identity_fields,
    )
    return policy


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
    normalizer: LinearNormalizer
    required_identity_fields: frozenset[str] = frozenset()
    supported_action_keys: tuple[str, ...] = ("action", "action_ee")
    supports_rtc: bool = False
    requires_ema_for_loss: bool = False

    def __init__(
        self,
        obs_encoder: nn.Module,
        action_decoder: nn.Module,
        horizon: int,
        n_obs_steps: int,
        *,
        center_rotvec: bool = False,
    ) -> None:
        super().__init__()
        self.obs_encoder = obs_encoder
        self.action_decoder = action_decoder
        self.n_obs_steps = n_obs_steps
        self.action_start_index = n_obs_steps - 1
        self.future_steps = horizon - self.action_start_index
        self.center_rotvec = center_rotvec

    def load_weights(self, state_dict: dict, device: str | torch.device) -> None:
        """Assign checkpoint parameters before constructing the optimizer."""
        self.load_state_dict(state_dict, strict=True, assign=True)
        self.to(device=device, dtype=torch.float32)
        self.normalizer.validate()

    def load_for_inference(self, state_dict: dict, device: str | torch.device) -> None:
        self.load_weights(state_dict, device)
        self.eval()
        rgb = getattr(self.obs_encoder, "rgb_encoder", None)
        if rgb is not None and rgb.tune_mode == "lora":
            # Assigned parameters can share storage with the caller's checkpoint.
            rgb.backbone = rgb.backbone.merge_and_unload(safe_merge=True)

    def preprocess_obs(self, obs_dict: dict) -> dict:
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

    def encode_obs(self, obs_dict: dict) -> torch.Tensor:
        return self.obs_encoder(self.preprocess_obs(obs_dict))

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        if self.center_rotvec:
            actions = rebase_eef_rotvec(actions)
        return self.normalizer["action"].normalize(actions)

    def decode_actions(self, prediction: torch.Tensor) -> torch.Tensor:
        actions = self.normalizer["action"].unnormalize(prediction)
        return rebase_eef_rotvec(actions) if self.center_rotvec else actions

    def loss_weight(self, batch: dict) -> int:
        """Denominator for combining microbatch means into one optimizer update."""
        return batch["action"].shape[0]

    def forward(self, batch: dict, *, log_metrics: bool = True, **loss_kwargs) -> tuple[torch.Tensor, dict]:
        condition = self.encode_obs(batch["obs"])
        target = self.encode_actions(batch["action"])
        return self.action_decoder.compute_loss(condition, target, log_metrics=log_metrics, **loss_kwargs)

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: dict,
        *,
        generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None,
        delay_steps: int = 0,
        rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        # Deployment supplies validated, device-local observations and physical actions.
        kwargs = {}
        if rtc_prefix is not None:
            if not self.supports_rtc:
                raise NotImplementedError(f"{type(self).__name__} does not support RTC")
            kwargs = {
                "rtc_prefix": self.encode_actions(rtc_prefix), "delay_steps": delay_steps,
                "history_offset": self.action_start_index, "rtc_guidance_cap": rtc_guidance_cap,
            }
        condition = self.encode_obs(obs_dict)
        prediction = self.action_decoder.predict_action(condition, generator=generator, **kwargs)
        actions = self.decode_actions(prediction)
        return actions[:, self.action_start_index:]

    def compile_backbone(self, **compile_kwargs: Any) -> None:
        self.action_decoder.model.compile(**compile_kwargs)

    def optimizer_groups(
        self, lr: float, obs_lr: float, weight_decay: float, obs_weight_decay: float
    ) -> list[dict]:
        return parameter_groups(
            self.action_decoder, lr=lr, weight_decay=weight_decay
        ) + parameter_groups(self.obs_encoder, lr=obs_lr, weight_decay=obs_weight_decay)
