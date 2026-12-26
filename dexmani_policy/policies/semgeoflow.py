"""SemGeoFlow with spatial XYZRGB patches and per-frame robot state."""

from dexmani_policy.models.obs.patch_token import SemGeoFlowObsEncoder
from dexmani_policy.policies.components import ConsistencyFlowPolicy


class SemGeoFlowPolicy(ConsistencyFlowPolicy):
    """Learn a two-time velocity field from local geometry and color residuals."""

    encoder_cls = SemGeoFlowObsEncoder

    def check_point_count(self, available: int) -> None:
        self.obs_encoder.patch_encoder.check_point_count(available)
