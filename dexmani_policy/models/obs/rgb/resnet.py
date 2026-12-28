"""ResNet frame features with global pooling or spatial keypoint readout."""

from functools import partial
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torchvision.models import get_model
from torchvision.ops import FrozenBatchNorm2d

from dexmani_policy.models.obs.rgb.base import RGBEncoder


class SpatialSoftmax(nn.Module):
    """Return one expected (x, y) in [-1, 1] per learned keypoint heatmap."""

    def __init__(self, channels: int, num_keypoints: int) -> None:
        super().__init__()
        self.heatmaps = nn.Conv2d(channels, num_keypoints, kernel_size=1, bias=False)

    def forward(self, features: Tensor) -> Tensor:
        logits = self.heatmaps(features)
        height, width = logits.shape[-2:]
        if height * width == 1:
            raise ValueError(
                "SpatialSoftmax produces constant keypoints on 1x1 heatmaps. Increase image_size or set readout=avg."
            )

        # Normalize over the whole image before marginalizing either spatial axis.
        weights = logits.flatten(2).softmax(dim=-1, dtype=torch.float32)
        weights = weights.view_as(logits)

        x = torch.linspace(-1, 1, width, device=logits.device)
        y = torch.linspace(-1, 1, height, device=logits.device)
        mean_x = (weights.sum(dim=2) * x).sum(dim=-1)
        mean_y = (weights.sum(dim=3) * y).sum(dim=-1)
        return torch.stack((mean_x, mean_y), dim=-1).flatten(1)


class ResNetEncoder(RGBEncoder):
    """Project pooled features or learned keypoint coordinates to the policy feature width."""

    pool: nn.Module

    def __init__(
        self,
        model_name: str,
        tune_mode: Literal["freeze", "full"],
        norm_mode: Literal["batch_norm", "frozen_bn", "group_norm"],
        readout: Literal["avg", "spatial_softmax"],
        out_dim: int,
        num_keypoints: int,
        **preprocess: Any,
    ) -> None:
        super().__init__(**preprocess)
        norm_layers = {
            "batch_norm": nn.BatchNorm2d,
            "frozen_bn": FrozenBatchNorm2d,
            "group_norm": partial(nn.GroupNorm, 32),
        }
        self.model_name = model_name
        self.norm_mode = norm_mode

        backbone = get_model(model_name, norm_layer=norm_layers[norm_mode])
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        hidden_dim = backbone.fc.in_features
        self.out_dim = out_dim

        if readout == "avg":
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
            self.proj = nn.Identity() if out_dim == hidden_dim else nn.Linear(hidden_dim, out_dim)
        elif readout == "spatial_softmax":
            self.pool = SpatialSoftmax(hidden_dim, num_keypoints)
            self.proj = nn.Linear(2 * num_keypoints, out_dim)
        else:
            raise ValueError(f"Unsupported ResNet readout: {readout}")

        self.set_tune_mode(tune_mode)

    def load_pretrained(self, source: str) -> None:
        pretrained = get_model(self.model_name, weights=source)
        trunk = nn.Sequential(*list(pretrained.children())[:-2])
        # GroupNorm reuses convolution and affine parameters without BatchNorm buffers.
        state = dict(trunk.named_parameters()) if self.norm_mode == "group_norm" else trunk.state_dict()
        self.backbone.load_state_dict(state)

    def forward(self, rgb: Tensor) -> Tensor:
        # Match the convolution weights' layout for fused AdamW on CUDA.
        images = self.preprocess(rgb).contiguous()
        feature_map = self.backbone(images)
        features = self.pool(feature_map)
        return self.proj(features)
