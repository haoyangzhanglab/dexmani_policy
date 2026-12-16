"""DP3 replaces the RGB encoder with a global point cloud and state encoder."""

from dexmani_policy.models.obs.fusion.point_state import PointStateObsEncoder
from dexmani_policy.policies.dp import DiffusionPolicy


class DP3Policy(DiffusionPolicy):
    encoder_class = PointStateObsEncoder
