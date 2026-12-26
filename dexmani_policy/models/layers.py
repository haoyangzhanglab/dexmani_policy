"""Neural network layers shared by observation and action models."""

from itertools import pairwise

import torch
from einops import rearrange
from torch import nn

WEIGHT_INIT_STD = 0.02


def build_mlp(
    channels: list[int], *, activation: type[nn.Module] = nn.GELU, normalize: bool = True, activate_last: bool = False
) -> nn.Sequential:
    """Linear layers with optional LayerNorm and activation after hidden layers."""
    layers: list[nn.Module] = []
    for index, (in_dim, out_dim) in enumerate(pairwise(channels)):
        layers.append(nn.Linear(in_dim, out_dim))
        if index < len(channels) - 2 or activate_last:
            if normalize:
                layers.append(nn.LayerNorm(out_dim))
            layers.append(activation())
    return nn.Sequential(*layers)


def initialize_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


def split_projections(x: torch.Tensor, num_heads: int, count: int) -> tuple[torch.Tensor, ...]:
    """Split a fused projection into per-head views for KV, QKV or gated QKV."""
    return rearrange(x, "b n (p h d) -> p b h n d", p=count, h=num_heads).unbind(0)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """Restore token features from multi-head attention."""
    return rearrange(x, "b h n d -> b n (h d)")
