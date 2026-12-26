"""ManiFlow with a two-time velocity field and an EMA teacher."""

from dexmani_policy.models.obs.encoders.point_tokens import PointTokenizer
from dexmani_policy.policies.families import ConsistencyFlowPolicy


class ManiFlowPolicy(ConsistencyFlowPolicy):
    """Learn a two-time velocity field from per-point scene and state tokens."""

    encoder_cls = PointTokenizer
