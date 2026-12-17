"""Single-pass HanToken prediction from the current wrist and hand state."""

import torch
from torch import nn

from dexmani_policy.common.actions import validate_single_arm_dexjoco
from dexmani_policy.common.observations import CALIBRATED_POINT_CLOUD_FIELDS
from dexmani_policy.common.rotation import quaternion_to_rotvec
from dexmani_policy.models.action.backbones.hantoken import HanTokenBackbone
from dexmani_policy.models.layers import StateEncoder
from dexmani_policy.models.obs.fusion.semantic_point import SemanticPointObsEncoder
from dexmani_policy.policies.base import BasePolicy


class ArmHandStateEncoder(nn.Module):
    def __init__(self, state_dim: int, out_dim: int) -> None:
        super().__init__()
        self.arm = StateEncoder(7, out_dim)
        self.hand = StateEncoder(state_dim - 7, out_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.arm(state[..., :7]) + self.hand(state[..., 7:])


class HanTokenObsEncoder(SemanticPointObsEncoder):
    state_encoder_class = ArmHandStateEncoder

    def __init__(self, n_obs_steps: int, hidden_dim: int, **encoder) -> None:
        super().__init__(n_obs_steps=n_obs_steps, **encoder)
        self.projection = nn.Linear(self.out_dim, hidden_dim)
        self.out_dim = hidden_dim
        self.frame_embedding = nn.Parameter(torch.zeros(n_obs_steps, 1, hidden_dim))

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        obs_tokens = self.projection(self.encode_frames(obs))
        return (obs_tokens + self.frame_embedding.to(obs_tokens.dtype)).flatten(1, 2)


class HanTokenPolicy(BasePolicy):
    """Predict only the future steps and exclude padded targets from the loss."""

    supported_action_keys = ("action_rotvec",)
    required_identity_fields = CALIBRATED_POINT_CLOUD_FIELDS
    mask_action_padding = True
    noise_shape = None

    def __init__(
        self, horizon: int, n_obs_steps: int, action_dim: int,
        encoder: dict, backbone: dict, decoder: dict, center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        validate_single_arm_dexjoco(action_dim, encoder)
        if decoder["num_inference_steps"] != 1:
            raise ValueError("HanToken requires num_inference_steps=1")

        self.obs_encoder = HanTokenObsEncoder(n_obs_steps, backbone["hidden_dim"], **encoder)
        self.action_decoder = HanTokenBackbone(self.future_steps, **backbone)

    def preprocess_obs(self, obs_dict: dict) -> dict:
        frames = super().preprocess_obs(obs_dict)
        raw_hand = obs_dict["proprio"][..., 7:].flatten(0, 1)
        hand = self.normalizer["action"].normalize(raw_hand, channels=slice(6, None))
        frames["proprio"] = torch.cat((frames["proprio"][:, :7], hand), dim=-1)
        return frames

    def predict_normalized(self, obs_dict: dict) -> torch.Tensor:
        proprio = obs_dict["proprio"][:, -1]
        rotvec = quaternion_to_rotvec(proprio[:, 3:7])
        normalized_current = self.normalize_actions(torch.cat((proprio[:, :3], rotvec, proprio[:, 7:]), dim=-1))
        return self.action_decoder(self.encode_obs(obs_dict), normalized_current)

    def loss_weight(self, batch: dict) -> int:
        return int(batch["action_valid"][:, self.action_start_index:].sum())

    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        action_pred = self.predict_normalized(batch["obs"])
        normalized_actions = self.normalize_actions(batch["action"][:, self.action_start_index:])
        valid = batch["action_valid"][:, self.action_start_index:]
        error = (action_pred.float() - normalized_actions.float()).abs()
        loss = (error.mean(dim=-1) * valid).sum() / valid.sum()
        return loss, {}

    @torch.no_grad()
    def predict_action(
        self, obs_dict: dict, *, generator: torch.Generator | None = None, noise: torch.Tensor | None = None,
        rtc_prefix: torch.Tensor | None = None, delay_steps: int = 0, rtc_guidance_cap: float = 0.0,
    ) -> torch.Tensor:
        if noise is not None:
            raise ValueError("HanToken directly regresses actions and accepts no sampling noise")
        if rtc_prefix is not None or delay_steps or rtc_guidance_cap:
            raise NotImplementedError("HanToken does not support RTC")
        return self.unnormalize_actions(self.predict_normalized(obs_dict))
