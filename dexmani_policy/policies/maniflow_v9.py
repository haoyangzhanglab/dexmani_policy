"""ManiFlow V4 with a learned combination of local mean and max features."""

from dexmani_policy.models.obs.pointcloud.mean_max_patch import MeanMaxPointPatchTokenizer
from dexmani_policy.models.obs.pointcloud.transformer import ContextPointPatchTokenizer
from dexmani_policy.policies.maniflow_patch import ConcatPointPatchObsEncoder, ManiFlowPatchPolicy


class ManiFlowV9ObsEncoder(ConcatPointPatchObsEncoder):
    def __init__(self, pc_dim: int, final_pooling: str, **encoder) -> None:
        if pc_dim != 3:
            raise ValueError("ManiFlow V9 requires XYZ (pc_dim=3)")
        tokenizers = {"mean_max": MeanMaxPointPatchTokenizer, "max": ContextPointPatchTokenizer}
        super().__init__(pc_dim=pc_dim, patch_encoder_class=tokenizers[final_pooling], **encoder)


class ManiFlowV9Policy(ManiFlowPatchPolicy):
    concat_encoder_class = ManiFlowV9ObsEncoder
