import torch
from hydra.utils import instantiate
from torch import nn

from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.rotation import rebase_eef_rotvec
from dexmani_policy.common.validation import positive_int
from dexmani_policy.model.rtc import RTCGuidance


class BasePolicy(nn.Module):
    """Condition on observation history and predict actions from the current step onward."""

    normalizer: LinearNormalizer
    required_identity_fields: frozenset[str] = frozenset()
    supported_action_keys: tuple[str, ...]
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
        for key, value in obs_dict.items():
            if value.shape[:2] != expected:
                raise ValueError(f"{key} requires [B,T]={expected}, got {tuple(value.shape[:2])}")
        obs = self.normalizer.normalize(obs_dict)
        return {key: value.flatten(0, 1) for key, value in obs.items()}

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

    def compute_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """Return the training objective and optional components. Trainer logs the total."""
        condition = self.encode_obs(batch["obs"])
        target = self.encode_actions(batch["action"])
        return self.action_decoder.compute_loss(condition, target)

    def forward(self, batch: dict, **kwargs):
        return self.compute_loss(batch, **kwargs)

    def predict_action(
        self, obs_dict: dict, *, generator: torch.Generator | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0, rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        # RTC differentiates only the noisy sample. Its condition must be a regular tensor.
        inference = torch.is_inference_mode_enabled() and rtc_prefix is None
        with torch.inference_mode(inference), torch.no_grad():
            rtc = None
            if rtc_prefix is not None:
                if not self.supports_rtc:
                    raise NotImplementedError(f"{type(self).__name__} does not support RTC")
                prefix = self.encode_actions(rtc_prefix)
                rtc = RTCGuidance(prefix, self.action_start_index, delay_steps, rtc_guidance_cap)
            cond = self.encode_obs(obs_dict)
            prediction = self.action_decoder.conditional_sample(cond, generator=generator, rtc=rtc)
            return self.decode_actions(prediction)[:, self.action_start_index:]

    def compile_backbone(self, **compile_kwargs) -> None:
        self.action_decoder.model.compile(**compile_kwargs)


def build_policy(cfg, *, state_dict: dict | None = None) -> BasePolicy:
    """Build the same policy and affine buffers for training, resume and deployment."""
    horizon = positive_int(cfg["horizon"], "horizon")
    n_obs_steps = positive_int(cfg["n_obs_steps"], "n_obs_steps")
    if positive_int(cfg["n_action_steps"], "n_action_steps") > horizon - n_obs_steps + 1:
        raise ValueError("n_action_steps must fit in the horizon starting at n_obs_steps - 1")
    # Use the recorded frame shapes for both fresh training and checkpoint loading.
    shapes = cfg["shape_meta"]
    policy_cfg = dict(cfg["policy"], action_dim=shapes["action"][-1])
    encoder = policy_cfg["encoder"]
    if encoder.get("state_key") in shapes:
        policy_cfg["encoder"] = dict(encoder, state_dim=shapes[encoder["state_key"]][-1])
    if policy_cfg.get("center_rotvec") and (
        cfg["action_key"] != "action_rotvec" or policy_cfg["action_dim"] not in (22, 44)
    ):
        raise ValueError("policy.center_rotvec requires a 22- or 44-component action_rotvec")
    if policy_cfg.get("decoder", {}).get("clip_sample") and cfg["normalization"]["action"] != "limits":
        raise ValueError(
            "DDIM clips actions to [-1, 1]. Use normalization.action=limits or policy.decoder.clip_sample=false"
        )

    policy = instantiate(policy_cfg, horizon=horizon, n_obs_steps=n_obs_steps, _convert_="all")
    policy.normalizer = LinearNormalizer(
        shapes, cfg["normalization"], required_identity_fields=policy.required_identity_fields,
    )
    if state_dict is not None:
        # Assign before creating the optimizer, while the checkpoint is still on CPU.
        policy.load_state_dict(state_dict, assign=True)
        policy.normalizer.validate()
    return policy
