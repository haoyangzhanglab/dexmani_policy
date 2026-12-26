"""ManiFlow with a two-time velocity field and an EMA teacher."""

from typing import Any

from torch import nn

from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency import ConsistencyFlow
from dexmani_policy.models.obs.point_tokens import PointTokenizer
from dexmani_policy.policies.base import DenoisingPolicy


class ManiFlowPolicy(DenoisingPolicy):
    """Learn a two-time velocity field from per-point scene and state tokens."""

    supported_action_keys = ("action", "action_ee", "action_rotvec")
    supports_rtc = True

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
        self.obs_encoder = PointTokenizer(n_obs_steps=n_obs_steps, **encoder)
        model = ConsistencyDiTX(
            horizon=horizon,
            action_dim=action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
            **backbone,
        )
        self.action_decoder = ConsistencyFlow(model, **decoder)

    def teacher_inputs(self) -> dict[str, nn.Module]:
        """Reuse student observations and query only the EMA velocity field."""
        return {"ema_model": self.action_decoder.model}
