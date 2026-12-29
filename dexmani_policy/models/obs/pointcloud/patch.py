"""Local point-cloud tokens with XYZ or XYZRGB early fusion."""

import torch
from torch import Tensor, nn

from dexmani_policy.common.validation import positive_float
from dexmani_policy.models.layers import build_mlp
from dexmani_policy.models.obs.pointcloud.sampling import gather_points, subsample_points


class AdaptivePatchTokenizer(nn.Module):
    """Encode relative XYZ and optional RGB in one MLP before pooling each patch."""

    def __init__(
        self,
        pc_dim: int,
        *,
        num_points: int = 1024,
        num_patches: int = 128,
        group_size: int = 32,
        fps_random_start: bool = True,
        geometry_scale: float = 0.10,
        local_hidden_dim: int | None = None,
        channels: int = 192,
    ) -> None:
        super().__init__()
        if pc_dim not in (3, 6):
            raise ValueError("pc_dim must be 3 or 6")

        self.pc_dim = pc_dim
        self.out_dim = channels

        self.num_points = num_points
        self.num_patches = num_patches
        self.group_size = group_size
        self.fps_random_start = fps_random_start
        self.geometry_scale = positive_float(geometry_scale, "geometry_scale")

        width = {3: 32, 6: 64}[pc_dim] if local_hidden_dim is None else local_hidden_dim
        self.point_mlp = build_mlp([pc_dim, width, width], activate_last=True)
        self.projection = nn.Linear(2 * width, channels)
        self.position_embedding = build_mlp([3, 128, channels], normalize=False)

    def check_point_count(self, available: int) -> None:
        """Reject undersized clouds before PyTorch3D pads FPS or KNN indices."""
        candidates = min(available, self.num_points)
        if not (1 <= self.num_patches <= candidates and 1 <= self.group_size <= candidates):
            raise ValueError(f"Cannot sample {self.num_patches} patches of {self.group_size} from {candidates} points")

    def sample_patches(self, pointcloud: Tensor) -> tuple[Tensor, Tensor]:
        """Return neighborhoods [BT, P, K, C] and centers [BT, P, 3] in meters."""
        from pytorch3d.ops import knn_points, sample_farthest_points

        self.check_point_count(pointcloud.shape[1])
        random_start = self.training and self.fps_random_start

        with torch.autocast(device_type=pointcloud.device.type, enabled=False):
            points = subsample_points(pointcloud, self.num_points, random_start=random_start)
            xyz = points[..., :3]

            with torch.no_grad():
                centers, _ = sample_farthest_points(xyz, K=self.num_patches, random_start_point=random_start)
                knn_idx = knn_points(centers, xyz, K=self.group_size, return_sorted=False).idx

            return gather_points(points, knn_idx), centers

    def forward(self, pointcloud: Tensor) -> tuple[Tensor, Tensor]:
        if pointcloud.shape[-1] != self.pc_dim:
            raise ValueError(f"Expected {self.pc_dim} point cloud channels, got {pointcloud.shape[-1]}")

        patches, centers = self.sample_patches(pointcloud)

        # The position MLP and 3D RoPE both need centers in meters.
        relative_xyz = (patches[..., :3] - centers.unsqueeze(2)) / self.geometry_scale
        if self.pc_dim == 6:
            rgb = 2.0 * patches[..., 3:6] - 1.0
            features = torch.cat((relative_xyz, rgb), dim=-1)
        else:
            features = relative_xyz

        local = self.point_mlp(features)
        pooled = torch.cat((local.mean(dim=2), local.amax(dim=2)), dim=-1)

        tokens = self.projection(pooled) + self.position_embedding(centers)
        return tokens, centers
