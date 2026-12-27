"""Action transformers with per-observation attention keys and values."""

from collections.abc import Callable

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F

from dexmani_policy.models.layers import split_projections

KeyValue = tuple[torch.Tensor, torch.Tensor]


class ActionTransformer(nn.Module):
    """Share the conditioning path across DiT-X and SAT."""

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        *,
        cached: tuple[torch.Tensor, tuple[KeyValue, ...]] | None = None,
        **time_kwargs: torch.Tensor,
    ) -> torch.Tensor:
        """Use raw times and observations for training or a cached (modulation, K/V) pair for sampling."""
        if cached is None:
            modulation = self.compute_time_modulation(timestep, **time_kwargs)
            context_kv = self.iter_context_kv(context)
        else:
            modulation, context_kv = cached
        return self.forward_conditioned(x, modulation, context_kv)

    def prepare_sampling(
        self, context: torch.Tensor, timesteps: torch.Tensor, **time_kwargs: torch.Tensor
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        """Cache the observation and time grid for one action chunk."""
        context_kv = tuple(self.iter_context_kv(context))
        modulations = self.compute_time_modulation(timesteps, **time_kwargs)

        def predict(x: torch.Tensor, step: int) -> torch.Tensor:
            # Call the module so compile_backbone covers each denoising step.
            return self(x, cached=(modulations[step : step + 1], context_kv))

        return predict


class CrossAttention(nn.Module):
    """Reuse observation keys and values across repeated noisy trajectories."""

    def __init__(
        self, dim: int, num_heads: int, qkv_bias: bool, qk_norm: bool, *, context_dim: int | None = None
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim if context_dim is None else context_dim, dim * 2, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def prepare_kv(self, context: torch.Tensor) -> KeyValue:
        k, v = split_projections(self.kv(context), self.num_heads, count=2)
        return self.k_norm(k), v

    def forward(self, x: torch.Tensor, context_kv: KeyValue) -> torch.Tensor:
        k, v = context_kv
        # The r noisy copies share observation K/V because queries never attend to one another.
        q = rearrange(self.q(x), "(b r) t (h d) -> b h (r t) d", b=k.size(0), h=self.num_heads)
        update = F.scaled_dot_product_attention(self.q_norm(q), k, v)
        return self.proj(rearrange(update, "b h (r t) d -> (b r) t (h d)", t=x.size(1)))
