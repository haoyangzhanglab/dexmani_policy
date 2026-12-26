"""ManiFlow with a two-time velocity field and an EMA teacher."""

from dexmani_policy.models.obs.point_token import PointTokenObsEncoder
from dexmani_policy.policies.components import ConsistencyFlowPolicy


class ManiFlowPolicy(ConsistencyFlowPolicy):
    """Learn a two-time velocity field from per-point scene and state tokens."""

    encoder_cls = PointTokenObsEncoder
