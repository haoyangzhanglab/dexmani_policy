from dexmani_policy.agents.action_decoders.backbones.sar_ditx import SARHQDiTX
from dexmani_policy.agents.obs_encoder.sar_hq import SARHQObservationEncoder
from dexmani_policy.agents.policies.hand_query_flowmatch import HandQueryFlowMatch


class SARHQFlowMatch(HandQueryFlowMatch):
    """Hand-query flow matching with action-to-scene spatial retrieval."""

    encoder_class = SARHQObservationEncoder
    backbone_class = SARHQDiTX
