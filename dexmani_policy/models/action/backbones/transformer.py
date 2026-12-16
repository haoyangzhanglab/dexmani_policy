"""Action transformers with per-observation attention keys and values."""

from torch import nn
from torch.nn import functional as F


class ActionTransformer(nn.Module):
    """Share the conditioning path across DiT-X and SAT."""

    def forward(self, x, timestep=None, context=None, *, cached=None, **time_kwargs):
        """Use raw times and observations for training or a cached (modulation, K/V) pair for sampling."""
        if cached is None:
            modulation = self.compute_time_modulation(timestep, **time_kwargs)
            context_kv = self.iter_context_kv(context)
        else:
            modulation, context_kv = cached
        return self.forward_conditioned(x, modulation, context_kv)

    def prepare_sampling(self, context, timesteps, **time_kwargs):
        """Cache the observation and time grid for one action chunk."""
        context_kv = tuple(self.iter_context_kv(context))
        modulations = self.compute_time_modulation(timesteps, **time_kwargs)

        def predict(x, step):
            # Call the module so compile_backbone covers each denoising step.
            return self(x, cached=(modulations[step:step + 1], context_kv))

        return predict


def grouped_cross_attention(query, context_kv, q_norm):
    """Attend all R action sequences of an observation to one set of keys and values."""
    k, v = context_kv
    batch, heads, _, head_dim = k.shape
    # Split the batch before joining repeats and tokens so windows never cross samples.
    q = query.unflatten(0, (batch, -1)).flatten(1, 2)
    q = q.unflatten(-1, (heads, head_dim)).transpose(1, 2)
    update = F.scaled_dot_product_attention(q_norm(q), k, v)
    return update.transpose(1, 2).reshape_as(query)


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias, qk_norm):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def prepare_kv(self, context):
        kv = self.kv(context).unflatten(-1, (2, self.num_heads, self.head_dim))
        k, v = kv.transpose(1, 3).unbind(2)
        return self.k_norm(k), v

    def forward(self, x, context_kv):
        return self.proj(grouped_cross_attention(self.q(x), context_kv, self.q_norm))
