import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.modules import initialize_linear


def feedforward(channels: int, mlp_ratio: float, dropout: float) -> nn.Sequential:
    hidden = int(channels * mlp_ratio)
    return nn.Sequential(
        nn.Linear(channels, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, channels),
        nn.Dropout(dropout),
    ).apply(initialize_linear)


class QKNormAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_norm: bool = True,
        qkv_bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        self.heads = (num_heads, channels // num_heads)
        self.query = nn.Linear(channels, channels, bias=qkv_bias)
        self.kv = nn.Linear(channels, 2 * channels, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.heads[1]) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.heads[1]) if qk_norm else nn.Identity()
        self.output = nn.Linear(channels, channels)
        self.dropout = dropout
        self.apply(initialize_linear)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor | None = None, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        q = self.query(x).unflatten(-1, self.heads).transpose(1, 2)
        k, v = self.kv(x if context is None else context).chunk(2, dim=-1)
        k = k.unflatten(-1, self.heads).transpose(1, 2)
        v = v.unflatten(-1, self.heads).transpose(1, 2)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        result = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None if bias is None else bias.to(q).contiguous(),
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.output(result.transpose(1, 2).flatten(2))


class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_norm: bool,
        qkv_bias: bool,
        mlp_ratio: float,
        dropout: float,
        residual_gain: float | None = None,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attention = QKNormAttention(channels, num_heads, qk_norm, qkv_bias, dropout)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = feedforward(channels, mlp_ratio, dropout)
        self.attn_gain = self.ffn_gain = None
        if residual_gain is not None:
            self.attn_gain = nn.Parameter(torch.full((channels,), residual_gain))
            self.ffn_gain = nn.Parameter(torch.full((channels,), residual_gain))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.attention(self.norm(x))
        x = x + (update if self.attn_gain is None else update * self.attn_gain.to(update.dtype))
        update = self.ffn(self.ffn_norm(x))
        return x + (update if self.ffn_gain is None else update * self.ffn_gain.to(update.dtype))
