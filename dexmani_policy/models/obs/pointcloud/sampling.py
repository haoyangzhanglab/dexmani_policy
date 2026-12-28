"""Subsample by XYZ while preserving all point features."""

from torch import Tensor


def subsample_points(pc: Tensor, num_points: int, *, random_start: bool) -> Tensor:
    """Keep smaller clouds in their original order, without FPS padding."""
    if num_points < 1:
        raise ValueError("FPS requires a positive point count")
    if pc.shape[1] <= num_points:
        return pc

    from pytorch3d.ops import sample_farthest_points

    xyz, indices = sample_farthest_points(pc[..., :3], K=num_points, random_start_point=random_start)
    return xyz if pc.size(-1) == 3 else gather_points(pc, indices)


def gather_points(points: Tensor, index: Tensor) -> Tensor:
    """Keep all channels for FPS indices [B, K] or patch neighborhoods [B, P, K]."""
    channels = points.shape[-1]
    expanded = index.reshape(points.shape[0], -1, 1).expand(-1, -1, channels)
    return points.gather(1, expanded).reshape(*index.shape, channels)
