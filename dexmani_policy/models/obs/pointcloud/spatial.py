"""Spatial attention over point patches with metric 3D rotary embeddings."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.embeddings import rotary_frequencies
from dexmani_policy.models.layers import build_mlp, merge_heads, split_projections


class RotaryPosEmb3D(nn.Module):
    """Encode relative metric XYZ positions as rotary phases."""

    def __init__(self, head_dim: int, scale: float, base: float) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 6:
            raise ValueError("head_dim must be positive and divisible by 6")
        if not (0 < scale < math.inf and 1 < base < math.inf):
            raise ValueError("RoPE requires finite scale > 0 and base > 1")
        self.scale = scale
        self.register_buffer("inv_freq", rotary_frequencies(head_dim // 3, base), persistent=False)

    def forward(self, xyz: Tensor) -> Tensor:
        # A shared origin improves phase precision without changing pairwise offsets.
        positions = xyz.float()
        positions = (positions - positions.mean(dim=1, keepdim=True)) / self.scale
        angles = (positions.unsqueeze(-1) * self.inv_freq.float()).flatten(-2).unsqueeze(1)
        return torch.complex(angles.cos(), angles.sin())


def apply_rotary_pos_emb(x: Tensor, phase: Tensor) -> Tensor:
    """Rotate adjacent channel pairs as complex numbers, sharing phases across heads."""
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * phase).flatten(-2).to(x.dtype)


class SpatialBlock(nn.Module):
    """Global Pre-LN attention with Q/K normalization before 3D RoPE."""

    def __init__(self, channels: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = channels // num_heads
        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)
        self.projection = nn.Linear(channels, channels)

        self.norm2 = nn.LayerNorm(channels)
        hidden_dim = int(channels * mlp_ratio)
        if hidden_dim < 1:
            raise ValueError("Spatial attention requires a nonempty feed-forward layer")
        self.ffn = build_mlp([channels, hidden_dim, channels], normalize=False)
        self.attention_gain = nn.Parameter(torch.full((channels,), 0.1))
        self.ffn_gain = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, tokens: Tensor, phase: Tensor) -> Tensor:
        q, k, v = split_projections(self.qkv(self.norm1(tokens)), self.num_heads, count=3)
        q = apply_rotary_pos_emb(self.q_norm(q), phase)
        k = apply_rotary_pos_emb(self.k_norm(k), phase)
        attn = F.scaled_dot_product_attention(q, k, v)

        tokens = torch.addcmul(tokens, self.attention_gain.to(tokens.dtype), self.projection(merge_heads(attn)))
        return torch.addcmul(tokens, self.ffn_gain.to(tokens.dtype), self.ffn(self.norm2(tokens)))


class SpatialTransformer(nn.Module):
    """Apply dense self-attention with shared metric 3D RoPE, preserving every patch token."""

    def __init__(
        self, channels: int, depth: int, num_heads: int, mlp_ratio: float, rope_scale: float, rope_base: float
    ) -> None:
        super().__init__()
        self.out_dim = channels
        self.rope = RotaryPosEmb3D(channels // num_heads, rope_scale, rope_base)
        self.blocks = nn.ModuleList(SpatialBlock(channels, num_heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(channels)

    def forward(self, tokens: Tensor, xyz: Tensor) -> Tensor:
        # Patch centers do not change across layers. Reuse the same rotation angles for every Q/K pair.
        phase = self.rope(xyz)
        for block in self.blocks:
            tokens = block(tokens, phase)
        return self.norm(tokens)
