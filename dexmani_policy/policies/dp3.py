"""DP3 replaces the RGB encoder with a global point cloud and state encoder."""

from dexmani_policy.models.obs.encoders.global_cond import PointStateEncoder
from dexmani_policy.policies.families import UNetDiffusionPolicy


class DP3Policy(UNetDiffusionPolicy):
    """Condition action diffusion on pooled XYZ features and proprioception."""

    encoder_cls = PointStateEncoder
