from collections.abc import Sequence

import torch
from torch import nn

from dexmani_policy.agents.action_decoders.backbones.modules import initialize_linear
from dexmani_policy.agents.modules import build_mlp
from dexmani_policy.common.config import positive_float

from .attention import QKNormAttention
from .hand import FourierPositionEncoding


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
        local_scales: Sequence[float],
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        if geometry_frame not in ("base", "wrist"):
            raise ValueError(f"Unsupported geometry frame: {geometry_frame!r}")
        if len(local_scales) > num_heads:
            raise ValueError("local_scales exceeds the number of geometry heads")
        self.geometry_frame = geometry_frame
        self.use_prior = bool(local_scales)
        inv_variance = [positive_float(s, "local scale") ** -2 for s in local_scales]
        inv_variance += [0.0] * (num_heads - len(local_scales))
        self.register_buffer("inv_variance", torch.tensor(inv_variance).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("query_mask", torch.tensor([False] + [True] * 5).view(1, 1, 6, 1), persistent=False)
        self.position = FourierPositionEncoding(num_bands, geometry_scale)
        self.bias_mlp = build_mlp(
            [self.position.out_dim + 1, geometry_hidden_dim, num_heads], normalize=False
        ).apply(initialize_linear)
        nn.init.zeros_(self.bias_mlp[-1].weight)
        nn.init.zeros_(self.bias_mlp[-1].bias)
        self.norm = nn.LayerNorm(channels)
        self.attention = QKNormAttention(channels, num_heads, qk_norm)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = build_mlp([channels, int(channels * mlp_ratio), channels], normalize=False).apply(initialize_linear)

    def distance_prior(self, squared: torch.Tensor) -> torch.Tensor:
        return -torch.log1p(squared.float().unsqueeze(1) * self.inv_variance.float()) * self.query_mask

    def forward(
        self,
        hand: torch.Tensor,
        hand_xyz: torch.Tensor,
        rotation: torch.Tensor,
        scene: torch.Tensor,
        scene_xyz: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device_type=hand.device.type, enabled=False):
            offset = scene_xyz.float()[:, None] - hand_xyz.float()[:, :, None]
            prior = self.distance_prior(offset.square().sum(-1)) if self.use_prior else None
            if self.geometry_frame == "wrist":
                offset = torch.bmm(offset.flatten(1, 2), rotation.float()).reshape_as(offset)
            features = torch.cat(
                (
                    self.position(offset, scale_xyz=True),
                    offset.norm(dim=-1, keepdim=True) / self.position.scale,
                ),
                dim=-1,
            )
        bias = self.bias_mlp(features).permute(0, 3, 1, 2)
        if prior is not None:
            bias = bias + prior
        hand = hand + self.attention(self.norm(hand), scene, bias)
        return hand + self.ffn(self.ffn_norm(hand))
