"""Single-pass HanToken prediction from the current wrist and hand state."""

from typing import Any

import torch

from dexmani_policy.common.actions import validate_single_arm_dexjoco
from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.common.rotation import quaternion_to_rotvec
from dexmani_policy.models.action.backbones.hantoken import HanTokenBackbone
from dexmani_policy.models.obs.point_token import ProjectedPointTokenObsEncoder
from dexmani_policy.policies.base import BasePolicy


class HanTokenPolicy(BasePolicy):
    """Predict only the future steps and exclude padded targets from the loss."""

    supported_action_keys = ("action_rotvec",)
    mask_action_padding = True
    noise_shape = None

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        validate_single_arm_dexjoco(action_dim, encoder)
        self.obs_encoder = ProjectedPointTokenObsEncoder(n_obs_steps, backbone["hidden_dim"], **encoder)
        self.action_decoder = HanTokenBackbone(self.future_steps, **backbone)

    def predict_normalized(self, obs_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        proprio = obs_dict["proprio"][:, -1]
        rotvec = quaternion_to_rotvec(proprio[:, 3:7])
        normalized_current = self.encode_actions(torch.cat((proprio[:, :3], rotvec, proprio[:, 7:]), dim=-1))
        return self.action_decoder(self.encode_obs(obs_dict), normalized_current)

    def forward(self, batch: PolicyBatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        action_pred = self.predict_normalized(batch["obs"])
        normalized_actions = self.encode_actions(batch["action"][:, self.action_start_index :])
        valid = batch["action_valid"][:, self.action_start_index :]
        error = (action_pred.float() - normalized_actions.float()).abs()
        loss = (error.mean(dim=-1) * valid).sum() / valid.sum()
        return loss, {}

    @torch.no_grad()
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
        if noise is not None:
            raise ValueError("HanToken directly regresses actions and accepts no sampling noise")
        if rtc_prefix is not None or delay_steps or rtc_guidance_cap:
            raise NotImplementedError("HanToken does not support RTC")
        return self.decode_actions(self.predict_normalized(obs_dict))
