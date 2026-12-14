from functools import partial
from typing import Literal

import torch
import torchvision
from torch import nn
from torchvision.ops import FrozenBatchNorm2d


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
        norm_layers = {
            "batch_norm": nn.BatchNorm2d, "frozen_bn": FrozenBatchNorm2d, "group_norm": partial(nn.GroupNorm, 32),
        }
        self.tune_mode = tune_mode
        self.model_name = model_name
        self.norm_mode = norm_mode

        backbone = getattr(torchvision.models, model_name)(
            weights=None, norm_layer=norm_layers[norm_mode],
        )

        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        hidden_dim = backbone.fc.in_features
        if spatial_softmax_keypoints is None:
            self.spatial_softmax = None
            self.out_dim = hidden_dim if out_dim is None else out_dim
            self.proj = nn.Identity() if self.out_dim == hidden_dim else nn.Conv2d(hidden_dim, self.out_dim, 1)
        else:
            self.spatial_softmax = SpatialSoftmax(hidden_dim, spatial_softmax_keypoints)
            self.out_dim = 2 * spatial_softmax_keypoints if out_dim is None else out_dim
            self.proj = nn.Linear(2 * spatial_softmax_keypoints, self.out_dim)

        if tune_mode not in ("freeze", "full"):
            raise ValueError(f"Unsupported tune_mode: {tune_mode}")
        self.backbone.requires_grad_(tune_mode == "full")
        self.backbone.train(tune_mode != "freeze")

    def load_pretrained(self, source):
        pretrained = getattr(torchvision.models, self.model_name)(weights=source)
        trunk = nn.Sequential(*list(pretrained.children())[:-2])
        # GroupNorm reuses convolution and affine parameters without BatchNorm buffers.
        state = dict(trunk.named_parameters()) if self.norm_mode == "group_norm" else trunk.state_dict()
        self.backbone.load_state_dict(state)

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
