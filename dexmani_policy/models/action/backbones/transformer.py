"""Action transformers with per-observation attention keys and values."""

from collections.abc import Callable

from einops import rearrange
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.layers import split_projections

KeyValue = tuple[Tensor, Tensor]


class ActionTransformer(nn.Module):
    """Share the conditioning path across DiT-X and SAT."""

    def forward(
        self,
        x: Tensor,
        timestep: Tensor | None = None,
        context: Tensor | None = None,
        *,
        cached: tuple[Tensor, tuple[KeyValue, ...]] | None = None,
        **time_kwargs: Tensor,
    ) -> Tensor:
        """Use per-trajectory times in training and cached conditioning during sampling."""
        if cached is None:
            modulation = self.compute_time_modulation(timestep, **time_kwargs)
            context_kv = self.iter_context_kv(context)
        else:
            modulation, context_kv = cached
        return self.forward_conditioned(x, modulation, context_kv)

    def prepare_sampling(
        self, context: Tensor, timesteps: Tensor, **time_kwargs: Tensor
    ) -> Callable[[Tensor, int], Tensor]:
        """Reuse each layer's observation K/V and precompute modulation over the Euler grid."""
        context_kv = tuple(self.iter_context_kv(context))
        grid_modulations = self.compute_time_modulation(timesteps, **time_kwargs)

        def predict(x: Tensor, step: int) -> Tensor:
            # Keep the step axis for broadcasting across trajectories.
            modulation = grid_modulations[step : step + 1]
            # Call the module so compile_backbone covers each denoising step.
            return self(x, cached=(modulation, context_kv))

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

    def prepare_kv(self, context: Tensor) -> KeyValue:
        k, v = split_projections(self.kv(context), self.num_heads, count=2)
        return self.k_norm(k), v

    def forward(self, x: Tensor, context_kv: KeyValue) -> Tensor:
        k, v = context_kv

        # Folding repeats into the query axis shares observation K/V without mixing trajectories.
        q = rearrange(self.q(x), "(b r) t (h d) -> b h (r t) d", b=k.size(0), h=self.num_heads)
        update = F.scaled_dot_product_attention(self.q_norm(q), k, v)

        update = rearrange(update, "b h (r t) d -> (b r) t (h d)", t=x.size(1))
        return self.proj(update)
