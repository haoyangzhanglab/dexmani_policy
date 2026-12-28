"""Rotary frequencies, observation history and action denoising time."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn

POS_ENCODING_BASE = 10000.0


def add_frame_pos_emb(tokens: Tensor, frame_embedding: Tensor) -> Tensor:
    """Frame-major observation tokens share one temporal embedding per frame."""
    tokens = tokens.unflatten(1, (frame_embedding.shape[1], -1))
    return (tokens + frame_embedding.to(tokens.dtype).unsqueeze(2)).flatten(1, 2)


def rotary_frequencies(axis_dim: int, base: float = POS_ENCODING_BASE) -> Tensor:
    return base ** (-torch.arange(0, axis_dim, 2, dtype=torch.float32) / axis_dim)


class SinusoidalPosEmb(nn.Module):
    """Sine then cosine features for integer or continuous timesteps."""

    frequencies: Tensor

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError("sinusoidal embedding dimension must be positive and even")
        self.half_dim = dim // 2
        self.register_buffer("frequencies", self.build_frequencies(), persistent=False)

    def build_frequencies(self) -> Tensor:
        step = math.log(POS_ENCODING_BASE) / max(self.half_dim - 1, 1)
        return torch.exp(torch.arange(self.half_dim, dtype=torch.float32) * -step)

    def forward(self, timestep: Tensor) -> Tensor:
        angles = timestep.float()[:, None] * self.frequencies
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class FlowTimePosEmb(SinusoidalPosEmb):
    """Continuous sin/cos features with OpenPI's periods from 0.004 to 4.0."""

    def build_frequencies(self, device: torch.device | None = None) -> Tensor:
        fraction = torch.linspace(0, 1, self.half_dim, device=device, dtype=torch.float32)
        period = 0.004 * (4.0 / 0.004) ** fraction
        return 2 * math.pi / period

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> FlowTimePosEmb:
        super()._apply(fn, recurse)
        # Rebuild in FP32 because BF16 rounding distorts the shortest periods.
        self.frequencies = self.build_frequencies(self.frequencies.device)
        return self


class TimestepEncoder(nn.Module):
    """Project sinusoidal time features to the backbone's conditioning dimension."""

    def __init__(
        self, pos_emb_dim: int, output_dim: int, *, embedding: type[SinusoidalPosEmb] = SinusoidalPosEmb
    ) -> None:
        super().__init__()
        hidden_dim = pos_emb_dim * 4
        self.embedding = embedding(pos_emb_dim)
        self.fc1 = nn.Linear(pos_emb_dim, hidden_dim)
        self.activation = nn.Mish()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, t: Tensor) -> Tensor:
        features = self.embedding(t).to(self.fc1.weight.dtype)
        return self.fc2(self.activation(self.fc1(features)))
