import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.modules import initialize_linear
from dexmani_policy.common.config import positive_int

from .attention import QKNormAttention, SelfAttentionBlock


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
