"""SemGeoFlow with shared XYZ or XYZRGB patch encoding."""

from typing import Any

from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency import ConsistencyFlow
from dexmani_policy.models.obs.patch_tokens import PatchStateEncoder
from dexmani_policy.policies.base import DenoisingPolicy


class SemGeoFlowPolicy(DenoisingPolicy):
    """Condition a two-time velocity field on early-fused patches and robot state."""

    supported_action_keys = ("action", "action_ee", "action_rotvec")
    adaptive_pc_dim = True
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

        self.obs_encoder = PatchStateEncoder(n_obs_steps=n_obs_steps, **encoder)

        model = ConsistencyDiTX(
            horizon=horizon,
            action_dim=action_dim,
            n_obs_steps=n_obs_steps,
            obs_token_dim=self.obs_encoder.out_dim,
            **backbone,
        )
        self.action_decoder = ConsistencyFlow(model, **decoder)

    def check_point_count(self, available: int) -> None:
        self.obs_encoder.patch_encoder.check_point_count(available)
