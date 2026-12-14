"""Metric 3D positions, observation history and action denoising time."""

import math

import torch
from torch import nn

from dexmani_policy.common.validation import positive_float

POS_ENCODING_BASE = 10000.0


def add_temporal_embedding(tokens, frame_embedding):
    """Frame-major observation tokens share one temporal embedding per frame."""
    tokens = tokens.unflatten(1, (frame_embedding.shape[1], -1))
    return (tokens + frame_embedding.to(tokens.dtype).unsqueeze(2)).flatten(1, 2)


class FourierPositionEncoding(nn.Module):
    def __init__(self, num_bands: int, scale: float, *, include_distance: bool = False) -> None:
        super().__init__()
        self.scale = positive_float(scale, "scale")
        self.register_buffer(
            "frequencies",
            (math.pi / self.scale) * 2.0 ** torch.arange(num_bands, dtype=torch.float32),
            persistent=False,
        )
        self.include_distance = include_distance
        self.out_dim = 3 + 6 * num_bands + int(include_distance)

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        coords = xyz.float()
        angles = coords.unsqueeze(-1) * self.frequencies
        features = [coords, angles.sin().flatten(-2), angles.cos().flatten(-2)]
        if self.include_distance:
            features.append(xyz.norm(dim=-1, keepdim=True) / self.scale)
        return torch.cat(features, dim=-1)


class RotaryPositionEmbedding3D(nn.Module):
    """Encode relative metric XYZ positions as rotary phases."""

    def __init__(self, head_dim: int, scale: float, base: float) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 6:
            raise ValueError("head_dim must be positive and divisible by 6")
        if not (0 < scale < math.inf and 1 < base < math.inf):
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


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    real = torch.addcmul(even * cos, odd, sin, value=-1)
    imag = torch.addcmul(odd * cos, even, sin)
    return torch.stack((real, imag), dim=-1).flatten(-2).to(x.dtype)


class SinusoidalTimestepEmbedding(nn.Module):
    """Sine then cosine features for integer or continuous timesteps."""

    frequencies: torch.Tensor

    def __init__(self, dim: int):
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError("sinusoidal embedding dimension must be positive and even")
        self.half_dim = dim // 2
        self.register_buffer("frequencies", self.build_frequencies(), persistent=False)

    def build_frequencies(self):
        step = math.log(POS_ENCODING_BASE) / max(self.half_dim - 1, 1)
        return torch.exp(torch.arange(self.half_dim, dtype=torch.float32) * -step)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        angles = timestep.float()[:, None] * self.frequencies
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class FlowTimestepEmbedding(SinusoidalTimestepEmbedding):
    """Continuous sin/cos features with OpenPI's 0.004–4.0 periods."""

    def build_frequencies(self, device=None):
        fraction = torch.linspace(0, 1, self.half_dim, device=device, dtype=torch.float32)
        period = 0.004 * (4.0 / 0.004) ** fraction
        return 2 * math.pi / period

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        # Rebuild after dtype conversion: casting rounded BF16 frequencies back
        # to FP32 would retain phase errors at the shortest periods.
        self.frequencies = self.build_frequencies(self.frequencies.device)
        return self


class TimestepMLP(nn.Module):
    def __init__(self, pos_emb_dim: int, output_dim: int, *, embedding=SinusoidalTimestepEmbedding):
        super().__init__()
        hidden_dim = pos_emb_dim * 4
        self.net = nn.Sequential(
            embedding(pos_emb_dim),
            nn.Linear(pos_emb_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        features = self.net[0](t).to(self.net[1].weight.dtype)
        return self.net[3](self.net[2](self.net[1](features)))


class SATTimestepEmbedding(nn.Module):
    """SAT uses cosine first and a fixed Fourier width of 256."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        frequency_index = torch.arange(128, dtype=torch.float32, device="cpu")
        frequencies = torch.exp(-math.log(POS_ENCODING_BASE) * frequency_index / 128)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t[:, None].float() * self.frequencies
        return self.mlp(torch.cat((args.cos(), args.sin()), dim=-1))
