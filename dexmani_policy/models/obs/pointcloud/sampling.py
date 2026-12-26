"""Farthest-point sampling and k-nearest neighborhoods in XYZ coordinates."""

import torch


def sample_farthest_points(pointcloud: torch.Tensor, num_samples: int, *, random_start: bool) -> torch.Tensor:
    """Select by XYZ and preserve all channels. A random start leaves ties in the original input order."""
    from pytorch3d import ops

    if not 1 <= num_samples <= pointcloud.size(1):
        raise ValueError(f"FPS requires 1 to {pointcloud.size(1)} samples, got {num_samples}")
    xyz, indices = ops.sample_farthest_points(pointcloud[..., :3], K=num_samples, random_start_point=random_start)
    return xyz if pointcloud.size(-1) == 3 else gather_points(pointcloud, indices)


def subsample_points(pc: torch.Tensor, num_points: int, *, random_start: bool) -> torch.Tensor:
    if pc.shape[1] <= num_points:
        return pc
    return sample_farthest_points(pc, num_points, random_start=random_start)


def gather_points(points: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    channels = points.shape[-1]
    expanded = index.reshape(points.shape[0], -1, 1).expand(-1, -1, channels)
    return points.gather(1, expanded).reshape(*index.shape, channels)


def sample_patches(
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
