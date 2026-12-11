"""Shared initialization, conditioning, and action I/O layers for action backbones."""

import math

import torch
from timm.layers import GELUTanh, Mlp, RmsNorm
from torch import nn

POS_ENCODING_BASE = 10000.0
WEIGHT_INIT_STD = 0.02


def batch_timesteps(timestep, reference: torch.Tensor, *, dtype=None) -> torch.Tensor:
    return (
        torch.as_tensor(timestep, device=reference.device, dtype=dtype)
        .reshape(-1)
        .expand(reference.shape[0])
    )


def add_temporal_embedding(tokens, frame_embedding):
    """Frame-major observation tokens share one temporal embedding per frame."""
    if tokens.shape[1] == 0:
        raise ValueError("context must contain observation tokens")
    tokens = tokens.unflatten(1, (frame_embedding.shape[1], -1))
    return (tokens + frame_embedding.unsqueeze(2)).flatten(1, 2)


def initialize_linear(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class SinusoidalTimestepEmbedding(nn.Module):
    """Sine then cosine features for integer or continuous timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError("sinusoidal embedding dimension must be positive and even")
        half_dim = dim // 2
        frequency_step = math.log(POS_ENCODING_BASE) / max(half_dim - 1, 1)
        frequencies = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -frequency_step)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x[:, None] * self.frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class FlowTimestepEmbedding(nn.Module):
    """Continuous sin/cos features with OpenPI's 0.004–4.0 periods."""

    frequencies: torch.Tensor

    def __init__(self, dim: int):
        super().__init__()
        if dim <= 0 or dim % 2:
            raise ValueError("flow embedding dimension must be positive and even")
        self.half_dim = dim // 2
        self.register_buffer("frequencies", self.build_frequencies(), persistent=False)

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

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        angles = timestep.float()[:, None] * self.frequencies[None, :]
        return torch.cat((angles.sin(), angles.cos()), dim=-1)


class TimestepMLP(nn.Module):
    def __init__(self, pos_emb_dim: int, output_dim: int, *, embedding: nn.Module | None = None):
        super().__init__()
        hidden_dim = pos_emb_dim * 4
        self.net = nn.Sequential(
            SinusoidalTimestepEmbedding(pos_emb_dim) if embedding is None else embedding,
            nn.Linear(pos_emb_dim, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        features = self.net[0](t).to(self.net[1].weight.dtype)
        return self.net[3](self.net[2](self.net[1](features)))


class DiTXOutput(nn.Module):
    def __init__(self, hidden_size, output_dim):
        super().__init__()

        self.norm_final = RmsNorm(hidden_size, eps=1e-6)

        self.ffn_final = Mlp(
            in_features=hidden_size,
            hidden_features=hidden_size,
            out_features=output_dim,
            act_layer=GELUTanh,
            drop=0,
        )

    def forward(self, x):
        return self.ffn_final(self.norm_final(x))


class FactorizedActionIO(nn.Module):
    """Arm/hand temporal tokens for DeCAL-style factorized flow matching."""

    def __init__(self, horizon: int, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        if action_dim == 19:
            arm_dim, hand_dim = 7, 12  # xArm joints, XHand joints
        elif action_dim == 22:
            arm_dim, hand_dim = 6, 16  # DexJoCo XYZ + rotvec, Allegro joints
        else:
            raise ValueError(f"Unsupported factorized action layout with {action_dim} dimensions")
        self.arm_embedder = nn.Linear(arm_dim, hidden_dim)
        self.hand_embedder = nn.Linear(hand_dim, hidden_dim)
        self.time_pos_embed = nn.Parameter(torch.empty(1, horizon, hidden_dim))
        self.arm_head = DiTXOutput(hidden_dim, arm_dim)
        self.hand_head = DiTXOutput(hidden_dim, hand_dim)
        self.apply(initialize_linear)
        nn.init.normal_(self.arm_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.normal_(self.hand_embedder.weight, std=WEIGHT_INIT_STD)
        nn.init.normal_(self.time_pos_embed, std=WEIGHT_INIT_STD)
        nn.init.zeros_(self.arm_head.ffn_final.fc2.weight)
        nn.init.zeros_(self.hand_head.ffn_final.fc2.weight)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        arm, hand = x.split((self.arm_embedder.in_features, self.hand_embedder.in_features), dim=-1)
        arm, hand = self.arm_embedder(arm), self.hand_embedder(hand)
        position = self.time_pos_embed[:, :x.shape[1]].to(arm.dtype)
        return torch.cat((arm + position, hand + position), dim=1)

    def decode_velocity(self, tokens: torch.Tensor) -> torch.Tensor:
        arm, hand = tokens.chunk(2, dim=1)
        return torch.cat((self.arm_head(arm), self.hand_head(hand)), dim=-1)
