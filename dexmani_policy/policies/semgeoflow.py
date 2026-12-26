"""SemGeoFlow with spatial XYZRGB patches and per-frame robot state."""

from dexmani_policy.models.obs.encoders.semgeoflow import SemGeoFlowEncoder
from dexmani_policy.policies.families import ConsistencyFlowPolicy


class SemGeoFlowPolicy(ConsistencyFlowPolicy):
    """Learn a two-time velocity field from local geometry and color residuals."""

    encoder_cls = SemGeoFlowEncoder

    def check_point_count(self, available: int) -> None:
        self.obs_encoder.patch_encoder.check_point_count(available)
