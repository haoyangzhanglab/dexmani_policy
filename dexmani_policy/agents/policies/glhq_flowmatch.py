from dexmani_policy.agents.obs_encoder.glhq.encoder import GLHQObservationEncoder
from dexmani_policy.agents.policies.hand_query_flowmatch import HandQueryFlowMatch


class GLHQFlowMatch(HandQueryFlowMatch):
    """HandQuery flow matching with additional RGB and joint-state tokens."""

    encoder_class = GLHQObservationEncoder
