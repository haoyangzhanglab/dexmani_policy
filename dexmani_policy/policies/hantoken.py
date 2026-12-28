"""Single-pass HanToken prediction from the current wrist and hand state."""

from typing import Any

import torch
from torch import Tensor

from dexmani_policy.common.actions import validate_single_arm_dexjoco
from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.common.rotation import quaternion_to_rotvec
from dexmani_policy.models.action.backbones.hantoken import HanTokenBackbone
from dexmani_policy.models.obs.point_tokens import ProjectedPointTokenizer
from dexmani_policy.policies.base import BasePolicy


class HanTokenPolicy(BasePolicy):
    """Predict from the last observation onward and exclude padded actions from the loss."""

    supported_action_keys = ("action_rotvec",)
    mask_action_padding = True

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        center_rotvec: bool,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        validate_single_arm_dexjoco(action_dim, state_key=encoder["state_key"], state_dim=encoder["state_dim"])

        self.obs_encoder = ProjectedPointTokenizer(
            n_obs_steps=n_obs_steps, hidden_dim=backbone["hidden_dim"], **encoder
        )
        self.action_decoder = HanTokenBackbone(self.future_steps, **backbone)

    def predict_normalized(self, obs_dict: dict[str, Tensor]) -> Tensor:
        """Express the latest measured pose in the same rotation coordinates as the targets."""
        proprio = obs_dict["proprio"][:, -1]
        wrist_rotvec = quaternion_to_rotvec(proprio[:, 3:7])
        pose = torch.cat((proprio[:, :3], wrist_rotvec, proprio[:, 7:]), dim=-1)

        # The wrist query uses the measured pose even when the point encoder drops its state features.
        current = self.encode_actions(pose)
        obs_tokens = self.encode_obs(obs_dict)
        return self.action_decoder(obs_tokens, current)

    def forward(self, batch: PolicyBatch) -> tuple[Tensor, dict[str, Tensor]]:
        pred = self.predict_normalized(batch["obs"])
        start = self.action_start_index
        target = self.encode_actions(batch["action"][:, start:])
        valid_steps = batch["action_valid"][:, start:]

        # Weight each recorded step equally, even for short windows near an episode boundary.
        step_mae = (pred.float() - target.float()).abs().mean(dim=-1)
        loss = (step_mae * valid_steps).sum() / valid_steps.sum()
        return loss, {}

    @torch.no_grad()
    def predict_action(self, obs_dict: dict[str, Tensor]) -> Tensor:
        return self.decode_actions(self.predict_normalized(obs_dict))
