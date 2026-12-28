"""Geometry-guided visual fusion for single-frame VO-DP."""

from functools import partial
from typing import Any, cast

import torch
from timm.layers import GELU, LayerNorm2d
from timm.models.resnet import BasicBlock
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.models.layers import merge_heads, split_projections
from dexmani_policy.models.obs.rgb.vodp import FEATURE_DIM, PatchRoPE, VODPFeatureExtractor, patch_grid


class PatchFusion(nn.Module):
    """Let each geometry patch query the semantic grid."""

    def __init__(self, grid: tuple[int, int]) -> None:
        super().__init__()
        dim = FEATURE_DIM
        self.num_heads = 8
        head_dim = dim // self.num_heads

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)

        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

        rows, cols = grid
        positions = torch.cartesian_prod(torch.arange(rows), torch.arange(cols))
        self.rope = PatchRoPE(positions, head_dim)

    def forward(self, semantic: Tensor, geometry: Tensor) -> Tensor:
        (q,) = split_projections(self.q(geometry), self.num_heads, count=1)
        k, v = split_projections(self.kv(semantic), self.num_heads, count=2)
        q = self.rope(self.q_norm(q))
        k = self.rope(self.k_norm(k))

        attn = F.scaled_dot_product_attention(q, k, v)
        fused = geometry + merge_heads(attn)
        return self.norm(fused + self.ffn(fused))


def spatial_block(dim: int) -> BasicBlock:
    """Downsample the patch grid at constant channel width."""
    norm = cast(type[nn.Module], partial(LayerNorm2d, eps=1e-5))
    shortcut = nn.Sequential(nn.Conv2d(dim, dim, 1, stride=2, bias=False), norm(dim))
    return BasicBlock(dim, dim, stride=2, downsample=shortcut, act_layer=GELU, norm_layer=norm)


class VODPObsEncoder(nn.Module):
    """Condition the U-Net on pooled visual features and normalized joints."""

    def __init__(self, state_key: str, state_dim: int, rgb: dict[str, Any]) -> None:
        super().__init__()
        self.state_key = state_key
        self.rgb = rgb
        self.grid = patch_grid(rgb["image_size"])

        visual_dim = FEATURE_DIM
        self.fusion = PatchFusion(self.grid)
        self.adapter = nn.Sequential(
            *(spatial_block(visual_dim) for _ in range(3)),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(visual_dim, visual_dim),
        )
        self.out_dim = visual_dim + state_dim

    def prepare_for_inference(self) -> None:
        self.extractor = VODPFeatureExtractor(self.rgb, self.fusion.q.weight.device)

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        if "rgb" in obs:
            semantic, geometry = self.extractor(obs["rgb"])
        else:
            semantic, geometry = obs["features"].unbind(1)

        tokens = self.fusion(semantic.float(), geometry.float())
        feature_map = tokens.transpose(1, 2).unflatten(2, self.grid)
        visual = self.adapter(feature_map)
        return torch.cat((visual, obs[self.state_key]), dim=-1)
