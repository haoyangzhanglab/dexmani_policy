import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.modules import initialize_linear
from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.agents.obs_encoder.hand_query import FourierPositionEncoding

from .attention import QKNormAttention


class GeometryCrossAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_norm: bool,
        num_bands: int,
        geometry_scale: float,
        geometry_hidden_dim: int,
        geometry_frame: str,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        if geometry_frame != "base":
            raise ValueError(f"GLHQ geometry requires the robot base frame, got {geometry_frame!r}")
        self.position = FourierPositionEncoding(num_bands, geometry_scale, include_distance=True)
        self.bias_mlp = build_mlp(
            [self.position.out_dim, geometry_hidden_dim, num_heads], normalize=False
        ).apply(initialize_linear)
        nn.init.zeros_(self.bias_mlp[-1].weight)
        nn.init.zeros_(self.bias_mlp[-1].bias)
        self.norm = nn.LayerNorm(channels)
        self.attention = QKNormAttention(channels, num_heads, qk_norm)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = build_mlp([channels, int(channels * mlp_ratio), channels], normalize=False).apply(initialize_linear)

    def forward(
        self,
        hand: torch.Tensor,
        hand_xyz: torch.Tensor,
        scene: torch.Tensor,
        scene_xyz: torch.Tensor,
    ) -> torch.Tensor:
        offset = scene_xyz.float()[:, None] - hand_xyz.float()[:, :, None]
        features = self.position(offset)
        bias = self.bias_mlp(features).permute(0, 3, 1, 2)
        hand = hand + self.attention(self.norm(hand), scene, bias)
        return hand + self.ffn(self.ffn_norm(hand))
