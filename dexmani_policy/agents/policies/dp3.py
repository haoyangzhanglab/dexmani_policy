from dexmani_policy.agents.encoders.pointcloud.pointnet import DP3Encoder
from dexmani_policy.agents.policies.dp import DP


class DP3(DP):
    encoder_class = DP3Encoder
