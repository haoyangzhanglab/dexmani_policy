"""Fuse DINOv3 block features and resample each frame with shared visual queries."""

import torch
from timm.layers import Mlp
from torch import nn

from dexmani_policy.models.layers import WEIGHT_INIT_STD


class MultiLayerFusion(nn.Module):
    """Normalize each block independently and project concatenated features per patch."""

    def __init__(self, layer_indices: list[int], feature_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layer_indices = layer_indices
        self.norms = nn.ModuleList(nn.LayerNorm(feature_dim) for _ in layer_indices)
        self.projection = nn.Linear(len(layer_indices) * feature_dim, output_dim)
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        layers = [norm(x) for norm, x in zip(self.norms, features, strict=True)]
        return self.output_norm(self.projection(torch.cat(layers, dim=-1)))


class ResamplerBlock(nn.Module):
    """Update queries through self-attention, cross-attention to patches and an MLP."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.patch_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp_norm = nn.LayerNorm(hidden_dim)
        self.mlp = Mlp(hidden_dim, int(hidden_dim * mlp_ratio), drop=dropout)

    def forward(self, queries: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        q = self.self_norm(queries)
        queries = queries + self.self_attn(q, q, q, need_weights=False)[0]
        q, kv = self.query_norm(queries), self.patch_norm(patches)
        queries = queries + self.cross_attn(q, kv, kv, need_weights=False)[0]
        return queries + self.mlp(self.mlp_norm(queries))


class QueryResampler(nn.Module):
    """Map [BT, P, D] patches to [BT, num_queries, D] without mixing frames."""

    def __init__(
        self, num_queries: int, num_layers: int, num_heads: int, hidden_dim: int,
        mlp_ratio: float, dropout: float,
    ) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.empty(1, num_queries, hidden_dim))
        nn.init.normal_(self.queries, std=WEIGHT_INIT_STD)
        self.blocks = nn.ModuleList(
            ResamplerBlock(hidden_dim, num_heads, mlp_ratio, dropout) for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        queries = self.queries.expand(patches.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, patches)
        return self.output_norm(queries)
