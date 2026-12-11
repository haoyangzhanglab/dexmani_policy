import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.modules import initialize_linear
from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.common.config import positive_int


class QKNormAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_norm: bool,
    ) -> None:
        super().__init__()
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        self.heads = (num_heads, channels // num_heads)
        self.query = nn.Linear(channels, channels, bias=False)
        self.kv = nn.Linear(channels, 2 * channels, bias=False)
        self.q_norm = nn.LayerNorm(self.heads[1]) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.heads[1]) if qk_norm else nn.Identity()
        self.output = nn.Linear(channels, channels)
        self.apply(initialize_linear)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.query(x).unflatten(-1, self.heads).transpose(1, 2)
        k, v = self.kv(context).chunk(2, dim=-1)
        k = k.unflatten(-1, self.heads).transpose(1, 2)
        v = v.unflatten(-1, self.heads).transpose(1, 2)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        result = F.scaled_dot_product_attention(q, k, v)
        return self.output(result.transpose(1, 2).flatten(2))


class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_norm: bool,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attention = QKNormAttention(channels, num_heads, qk_norm)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = build_mlp([channels, int(channels * mlp_ratio), channels], normalize=False).apply(initialize_linear)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.norm(x)
        x = x + self.attention(tokens, tokens)
        return x + self.ffn(self.ffn_norm(x))


class ResamplerBlock(nn.Module):
    def __init__(
        self, channels: int, num_heads: int, qk_norm: bool, mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.cross = QKNormAttention(channels, num_heads, qk_norm)
        self.refine = SelfAttentionBlock(channels, num_heads, qk_norm, mlp_ratio)

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.refine(queries + self.cross(self.norm(queries), context))


class GlobalRGBResampler(nn.Module):
    def __init__(
        self,
        input_dim: int,
        channels: int,
        num_queries: int,
        depth: int,
        num_heads: int,
        qk_norm: bool,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, channels), nn.LayerNorm(channels))
        self.project.apply(initialize_linear)
        self.queries = nn.Parameter(torch.empty(1, positive_int(num_queries, "num_queries"), channels))
        nn.init.normal_(self.queries, std=0.02)
        self.blocks = nn.ModuleList(
            ResamplerBlock(channels, num_heads, qk_norm, mlp_ratio)
            for _ in range(positive_int(depth, "RGB resampler depth"))
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        context = self.project(patches)
        queries = self.queries.to(context.dtype).expand(context.size(0), -1, -1)
        for block in self.blocks:
            queries = block(queries, context)
        return self.norm(queries)
