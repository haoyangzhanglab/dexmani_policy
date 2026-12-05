"""Continuous metric 3D rotary position embeddings."""

import math

import torch
from torch import nn


class RotaryPositionEmbedding3D(nn.Module):
    """Continuous metric XYZ RoPE; relative-position encoding, not SE(3) equivariance."""

    def __init__(self, head_dim: int, scale: float = 0.05, base: float = 100.0) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 6:
            raise ValueError("head_dim must be positive and divisible by 6")
        if not math.isfinite(scale) or scale <= 0 or not math.isfinite(base) or base <= 1:
            raise ValueError("RoPE requires finite scale > 0 and base > 1")
        axis_dim = head_dim // 3
        self.scale = scale
        self.register_buffer(
            "inv_freq",
            base ** (-torch.arange(0, axis_dim, 2, dtype=torch.float32) / axis_dim),
            persistent=False,
        )

    def forward(self, xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # A shared origin improves phase precision without changing pairwise offsets.
        positions = xyz.float()
        positions = (positions - positions.mean(dim=1, keepdim=True)) / self.scale
        angles = (positions.unsqueeze(-1) * self.inv_freq.float()).flatten(-2).unsqueeze(1)
        return angles.cos(), angles.sin()

    @staticmethod
    def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        real = torch.addcmul(even * cos, odd, sin, value=-1)
        imag = torch.addcmul(odd * cos, even, sin)
        return torch.stack((real, imag), dim=-1).flatten(-2).to(x.dtype)
