from typing import Literal

import torch
import torchvision
from torch import nn
from torchvision.ops import FrozenBatchNorm2d

from dexmani_policy.common.config import positive_int


def build_group_norm(channels: int) -> nn.GroupNorm:
    groups = min(32, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class SpatialSoftmax(nn.Module):
    """Return one expected (x, y) in [-1, 1] per learned keypoint heatmap."""

    def __init__(self, channels: int, num_keypoints: int):
        super().__init__()
        self.heatmaps = nn.Conv2d(channels, num_keypoints, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits = self.heatmaps(features)
        height, width = logits.shape[-2:]
        if height * width == 1:
            raise ValueError(
                "SpatialSoftmax produces constant keypoints on 1x1 heatmaps. "
                "Increase image_size or set spatial_softmax_keypoints=null."
            )
        weights = logits.flatten(2).softmax(dim=-1, dtype=torch.float32).view_as(logits)
        x = torch.linspace(-1, 1, width, device=logits.device)
        y = torch.linspace(-1, 1, height, device=logits.device)
        mean_x = (weights.sum(dim=2) * x).sum(dim=-1)
        mean_y = (weights.sum(dim=3) * y).sum(dim=-1)
        return torch.stack((mean_x, mean_y), dim=-1).flatten(1)


class ResNetEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "resnet18",
        tune_mode: Literal["freeze", "full"] = "full",
        norm_mode: Literal["batch_norm", "frozen_bn", "group_norm"] = "group_norm",
        out_dim: int | None = None,
        spatial_softmax_keypoints: int | None = None,
    ):
        super().__init__()
        norm_layers = {"batch_norm": nn.BatchNorm2d, "frozen_bn": FrozenBatchNorm2d, "group_norm": build_group_norm}
        if norm_mode not in norm_layers:
            raise ValueError(
                f"Unsupported norm_mode: {norm_mode!r}; expected batch_norm, frozen_bn, or group_norm"
            )
        self.tune_mode = tune_mode
        self.model_name = model_name
        self.norm_mode = norm_mode

        backbone = getattr(torchvision.models, model_name)(
            weights=None, norm_layer=norm_layers[norm_mode],
        )

        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        hidden_dim = int(backbone.fc.in_features)
        if spatial_softmax_keypoints is None:
            self.spatial_softmax = None
            self.out_dim = hidden_dim if out_dim is None else int(out_dim)
            self.proj = nn.Identity() if self.out_dim == hidden_dim else nn.Conv2d(hidden_dim, self.out_dim, 1)
        else:
            count = positive_int(spatial_softmax_keypoints, "spatial_softmax_keypoints")
            self.spatial_softmax = SpatialSoftmax(hidden_dim, count)
            self.out_dim = 2 * count if out_dim is None else int(out_dim)
            self.proj = nn.Linear(2 * count, self.out_dim)

        if tune_mode not in ("freeze", "full"):
            raise ValueError(f"Unsupported tune_mode: {tune_mode}")
        self.backbone.requires_grad_(tune_mode == "full")
        self.backbone.train(self.training and tune_mode != "freeze")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.tune_mode == "freeze":
            self.backbone.eval()
        return self

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        # Match the convolution weights' layout for fused AdamW on CUDA.
        feature_map = self.backbone(rgb.contiguous())
        if self.spatial_softmax is not None:
            return self.proj(self.spatial_softmax(feature_map))
        pooled = feature_map.mean(dim=(-2, -1), keepdim=True)
        return self.proj(pooled).flatten(1)
