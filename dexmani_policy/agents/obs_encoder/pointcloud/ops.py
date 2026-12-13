from __future__ import annotations

import torch

from dexmani_policy.common.config import InvalidObservationError


def farthest_point_sample(
    pointcloud: torch.Tensor, num_samples: int, *, random_start: bool,
) -> torch.Tensor:
    """Sample original points (K <= N) by XYZ distance, preserving all channels."""
    from pytorch3d.ops import sample_farthest_points

    if random_start:
        # PyTorch3D starts at index zero. Swap in one uniformly sampled point per cloud.
        batch, count, _ = pointcloud.shape
        rows = torch.arange(batch, device=pointcloud.device)
        starts = torch.randint(count, (batch,), device=pointcloud.device)
        points = pointcloud.clone()
        points[:, 0] = pointcloud[rows, starts]
        points[rows, starts] = pointcloud[:, 0]
        pointcloud = points

    xyz, indices = sample_farthest_points(pointcloud[..., :3], K=num_samples)
    return xyz if pointcloud.size(-1) == 3 else index_points(pointcloud, indices)


def preprocess_point_cloud(
    pc: torch.Tensor, num_points: int, *, random_start: bool,
) -> torch.Tensor:
    if pc.shape[1] <= num_points:
        return pc
    return farthest_point_sample(pc, num_points, random_start=random_start)


def index_points(points: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    channels = points.shape[-1]
    expanded = index.reshape(points.shape[0], -1, 1).expand(-1, -1, channels)
    return points.gather(1, expanded).reshape(*index.shape, channels)


@torch.no_grad()
def sample_point_patches(
    xyz: torch.Tensor,
    num_patches: int,
    group_size: int,
    *,
    random_start: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FPS centers and kNN member indices."""
    required = max(num_patches, group_size)
    if xyz.shape[1] < required:
        raise InvalidObservationError(f"Point patch sampling requires at least {required} points, got {xyz.shape[1]}")
    from pytorch3d.ops import knn_points

    centers = farthest_point_sample(xyz, num_patches, random_start=random_start)
    neighbors = knn_points(p1=centers, p2=xyz, K=group_size, return_sorted=False).idx
    return centers, neighbors
