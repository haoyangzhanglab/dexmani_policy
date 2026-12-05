from typing import Literal

import torch
import torchvision
from torch import nn
from torchvision.ops import FrozenBatchNorm2d


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = min(32, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResNetEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "resnet18",
        tune_mode: Literal["freeze", "full"] = "full",
        norm_mode: Literal["batch_norm", "frozen_bn", "group_norm"] = "group_norm",
        out_dim: int | None = None,
    ):
        super().__init__()
        norm_layers = {"batch_norm": nn.BatchNorm2d, "frozen_bn": FrozenBatchNorm2d, "group_norm": _group_norm}
        if norm_mode not in norm_layers:
            raise ValueError(
                f"Unsupported norm_mode: {norm_mode!r}; expected batch_norm, frozen_bn, or group_norm"
            )
        self.effective_config = {
            "model_name": model_name, "tune_mode": tune_mode, "norm_mode": norm_mode, "out_dim": out_dim,
        }
        self.tune_mode = tune_mode
        self.model_name = model_name
        self.norm_mode = norm_mode

        backbone = getattr(torchvision.models, model_name)(
            weights=None, norm_layer=norm_layers[norm_mode],
        )

        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        hidden_dim = int(backbone.fc.in_features)
        self.out_dim = hidden_dim if out_dim is None else int(out_dim)

        self.proj = nn.Identity() if self.out_dim == hidden_dim else nn.Conv2d(hidden_dim, self.out_dim, 1)

        if tune_mode not in ("freeze", "full"):
            raise ValueError(f"Unsupported tune_mode: {tune_mode}")
        self.backbone.requires_grad_(tune_mode == "full")
        self.backbone.train(self.training and tune_mode != "freeze")

    def initialize_weights(self, source: str) -> None:
        pretrained = getattr(torchvision.models, self.model_name)(weights=source)
        trunk = nn.Sequential(*list(pretrained.children())[:-2])
        # GroupNorm uses ResNet's convolution and affine parameters, without BatchNorm's buffers.
        state = dict(trunk.named_parameters()) if self.norm_mode == "group_norm" else trunk.state_dict()
        self.backbone.load_state_dict(state, strict=True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.tune_mode == "freeze":
            self.backbone.eval()
        return self

    def forward(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        # Match the convolution weights' layout for fused AdamW on CUDA.
        feature_map = self.backbone(rgb.contiguous())
        pooled = feature_map.mean(dim=(-2, -1), keepdim=True)
        return {"global_token": self.proj(pooled).flatten(1)}
