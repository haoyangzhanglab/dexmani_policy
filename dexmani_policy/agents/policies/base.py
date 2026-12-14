import torch
from torch import nn

from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.rotation import rebase_eef_rotvec


class Policy(nn.Module):
    """Condition on observation history and predict actions from the current step onward."""

    normalizer: LinearNormalizer
    required_identity_fields: frozenset[str] = frozenset()
    supported_action_keys: tuple[str, ...] = ("action", "action_ee")
    supports_rtc: bool = False
    mask_action_padding = False
    requires_ema_for_loss: bool = False
    decay_all_decoder_params = False
    decay_all_encoder_params = False

    def __init__(
        self, obs_encoder: nn.Module, action_decoder: nn.Module,
        horizon: int, n_obs_steps: int, *, center_rotvec: bool = False,
    ) -> None:
        super().__init__()
        self.obs_encoder = obs_encoder
        self.action_decoder = action_decoder
        self.n_obs_steps = n_obs_steps
        self.action_start_index = n_obs_steps - 1
        self.future_steps = horizon - self.action_start_index
        self.center_rotvec = center_rotvec

    def preprocess_obs(self, obs_dict: dict) -> dict:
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

    def forward(self, batch: dict, *, log_metrics: bool = True) -> tuple[torch.Tensor, dict]:
        condition = self.encode_obs(batch["obs"])
        target = self.encode_actions(batch["action"])
        return self.action_decoder.compute_loss(condition, target, log_metrics=log_metrics)

    @torch.no_grad()
    def predict_action(
        self, obs_dict: dict, *, generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0, rtc_guidance_cap: float = 0.0,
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

    def compile_backbone(self, **compile_kwargs) -> None:
        self.action_decoder.model.compile(**compile_kwargs)
