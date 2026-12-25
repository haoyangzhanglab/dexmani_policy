"""ManiFlow with a two-time velocity field and an EMA teacher."""

from typing import Any

from torch import nn

from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency_flow import ConsistencyFlow
from dexmani_policy.models.obs.point_token import PointTokenObsEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class ManiFlowPolicy(DenoisingPolicy):
    """Train a shared two-time velocity field on flow and EMA consistency targets."""

    encoder_class: type[nn.Module] = PointTokenObsEncoder
    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True
    requires_ema_for_loss = True  # ConsistencyFlow uses the EMA decoder as its teacher.

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        self.obs_encoder = self.encoder_class(n_obs_steps=n_obs_steps, **encoder)
        action_backbone = ConsistencyDiTX(
            horizon=horizon,
            action_dim=action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
            **backbone,
        )
        self.action_decoder = ConsistencyFlow(action_backbone, **decoder)
