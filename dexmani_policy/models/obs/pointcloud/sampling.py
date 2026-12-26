"""Farthest-point sampling and k-nearest neighborhoods in XYZ coordinates."""

import torch


def sample_farthest_points(pointcloud: torch.Tensor, num_samples: int, *, random_start: bool) -> torch.Tensor:
    """Sample original points by XYZ distance, preserving all channels."""
    from pytorch3d import ops

    if not 1 <= num_samples <= pointcloud.size(1):
        raise ValueError(f"FPS requires 1 to {pointcloud.size(1)} samples, got {num_samples}")
    if random_start:
        # Swap in random starts as a batch to avoid PyTorch3D's per-cloud device sync.
        batch, count, _ = pointcloud.shape
        rows = torch.arange(batch, device=pointcloud.device)
        starts = torch.randint(count, (batch,), device=pointcloud.device)
        points = pointcloud.clone()
        points[:, 0] = pointcloud[rows, starts]
        points[rows, starts] = pointcloud[:, 0]
        pointcloud = points

    xyz, indices = ops.sample_farthest_points(pointcloud[..., :3], K=num_samples)
    return xyz if pointcloud.size(-1) == 3 else gather_points(pointcloud, indices)


def subsample_points(pc: torch.Tensor, num_points: int, *, random_start: bool) -> torch.Tensor:
    if pc.shape[1] <= num_points:
        return pc
    return sample_farthest_points(pc, num_points, random_start=random_start)


def gather_points(points: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    channels = points.shape[-1]
    expanded = index.reshape(points.shape[0], -1, 1).expand(-1, -1, channels)
    return points.gather(1, expanded).reshape(*index.shape, channels)


def sample_point_patches(
    pointcloud: torch.Tensor, num_points: int, num_patches: int, group_size: int, *, random_start: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find patch neighborhoods in XYZ, then gather all channels with the same indices."""
    # PyTorch3D pads missing neighbors with index zero, repeating the first point.
    candidates = min(num_points, pointcloud.size(1))
    if not 1 <= group_size <= candidates:
        raise ValueError(f"Cannot sample {group_size} neighbors from {candidates} points")

    from pytorch3d.ops import knn_points

    with torch.autocast(device_type=pointcloud.device.type, enabled=False):
        points = subsample_points(pointcloud, num_points, random_start=random_start)
        xyz = points[..., :3]
        with torch.no_grad():
            centers = sample_farthest_points(xyz, num_patches, random_start=random_start)
            neighbors = knn_points(p1=centers, p2=xyz, K=group_size, return_sorted=False).idx
        return gather_points(points, neighbors), centers
