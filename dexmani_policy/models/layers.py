"""Neural network layers shared by observation and action models."""

from itertools import pairwise

from torch import nn

WEIGHT_INIT_STD = 0.02


def build_mlp(
    channels: list[int], *, activation: type[nn.Module] = nn.GELU,
    normalize: bool = True, activate_last: bool = False,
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


def initialize_linear(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def split_projections(x, num_heads, count):
    """Unpack [B, N, count * H * D] into count views of shape [B, H, N, D]."""
    return x.unflatten(-1, (count, num_heads, -1)).transpose(1, 3).unbind(2)
