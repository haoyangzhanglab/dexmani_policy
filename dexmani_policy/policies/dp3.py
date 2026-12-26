"""DP3 replaces the RGB encoder with a global point cloud and state encoder."""

from dexmani_policy.models.obs.global_condition import PointStateObsEncoder
from dexmani_policy.policies.components import UNetDiffusionPolicy


class DP3Policy(UNetDiffusionPolicy):
    """Condition action diffusion on pooled XYZ features and proprioception."""

    encoder_cls = PointStateObsEncoder
