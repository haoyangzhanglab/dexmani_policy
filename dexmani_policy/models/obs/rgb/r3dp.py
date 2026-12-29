"""VGGT teacher patches and causal temporal feature propagation for single-view R3DP."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.common.io import load_checkpoint
from dexmani_policy.models.layers import merge_heads, split_projections
from dexmani_policy.models.obs.rgb.vodp import FEATURE_DIM, PATCH_SIZE, PatchRoPE, load_aggregator

VGGT_LAYERS = (4, 11, 17, 23)
GEOMETRY_DIM = 2 * FEATURE_DIM
NUM_HEADS = 16
PATCH_START = 5
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def patch_grid(image_size: list[int]) -> tuple[int, int]:
    height, width = image_size
    if height % PATCH_SIZE or width % PATCH_SIZE:
        raise ValueError(f"R3DP image dimensions must be multiples of {PATCH_SIZE}")
    return height // PATCH_SIZE, width // PATCH_SIZE


class VGGTTeacher(nn.Module):
    """Extract the four frame/global feature pairs for a cache or a live keyframe."""

    def __init__(self, rgb: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        self.aggregator = load_aggregator(
            rgb["weights_path"], patch_grid(rgb["image_size"]), device, cached_layer_indices=VGGT_LAYERS
        )
        self.eval().requires_grad_(False)

    def forward(self, rgb: Tensor) -> Tensor:
        layers, start = self.aggregator(rgb[:, None].float() / 255)
        return torch.stack([layers[i][:, 0, start:] for i in VGGT_LAYERS], dim=1)


class HistoryAttention(nn.Module):
    """Query one level of the previous geometry with the current frame/global pair."""

    def __init__(self, mlp_ratio: float) -> None:
        super().__init__()
        dim = GEOMETRY_DIM
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(dim // NUM_HEADS)
        self.k_norm = nn.LayerNorm(dim // NUM_HEADS)
        self.proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, current: Tensor, history: Tensor) -> Tensor:
        history = self.norm1(history)
        (q,) = split_projections(self.q_proj(self.norm1(current)), NUM_HEADS, count=1)
        (k,) = split_projections(self.k_proj(history), NUM_HEADS, count=1)
        (v,) = split_projections(self.v_proj(history), NUM_HEADS, count=1)
        attention = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v)
        x = current + self.proj(merge_heads(attention))
        return x + self.mlp(self.norm2(x))


class TFPNet(nn.Module):
    """Propagate four levels of VGGT features from a single initial history."""

    def __init__(self, image_size: list[int], mlp_ratio: float) -> None:
        super().__init__()
        from vggt.layers.block import Block
        from vggt.layers.vision_transformer import vit_small

        # The released DINOv2-S/14 reg4 positional table has a 37 x 37 patch grid.
        self.dinov2_backbone = (
            vit_small(img_size=518, patch_size=PATCH_SIZE, num_register_tokens=4, block_chunks=0)
            .requires_grad_(False)
            .eval()
        )
        self.register_buffer("mean", torch.tensor(IMAGE_MEAN).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGE_STD).view(3, 1, 1), persistent=False)
        self.feature_adapter = nn.Linear(384, FEATURE_DIM)

        rows, cols = patch_grid(image_size)
        positions = torch.cartesian_prod(torch.arange(rows), torch.arange(cols))
        rope = PatchRoPE(F.pad(positions + 1, (0, 0, PATCH_START, 0)), FEATURE_DIM // NUM_HEADS)

        def attention_blocks() -> nn.ModuleList:
            return nn.ModuleList(
                Block(FEATURE_DIM, NUM_HEADS, mlp_ratio=mlp_ratio, qk_norm=True, init_values=0.01, rope=rope)
                for _ in VGGT_LAYERS
            )

        self.frame_blocks = attention_blocks()
        self.global_blocks = attention_blocks()
        self.cross_attention_blocks = nn.ModuleList(HistoryAttention(mlp_ratio) for _ in VGGT_LAYERS)
        # One camera token followed by four register tokens.
        self.special_tokens = nn.Parameter(torch.empty(1, PATCH_START, FEATURE_DIM))
        nn.init.normal_(self.special_tokens, std=1e-6)

    def load_dinov2(self, path: str) -> None:
        # R3DP uses the VGGT ViT-S without LayerScale.
        weights = load_checkpoint(path)
        self.dinov2_backbone.load_state_dict(
            {k: v for k, v in weights.items() if not k.endswith((".ls1.gamma", ".ls2.gamma"))}
        )

    def train(self, mode: bool = True) -> TFPNet:
        super().train(mode)
        self.dinov2_backbone.eval()
        return self

    def forward(self, rgb: Tensor, history: Tensor) -> Tensor:
        """Map [B, T, 3, H, W] RGB and [B, 4, N, 2048] history to [B, T, 4, 5 + P, 2048].

        Teacher history has P patches per level. Online feedback also includes the five special tokens.
        """
        batch, steps = rgb.shape[:2]
        images = rgb.flatten(0, 1).float() / 255
        with torch.no_grad():
            patches = self.dinov2_backbone((images - self.mean) / self.std)["x_norm_patchtokens"]
        special = self.special_tokens.expand(batch * steps, -1, -1)
        tokens = torch.cat((special, self.feature_adapter(patches)), dim=1)

        # Batch time steps for frame and global attention. Only history attention is recurrent.
        levels = []
        blocks = zip(self.frame_blocks, self.global_blocks, self.cross_attention_blocks, strict=True)
        for (frame_block, global_block, cross), previous in zip(blocks, history.unbind(1), strict=True):
            frame = frame_block(tokens)
            current = torch.cat((frame, global_block(frame)), dim=-1).unflatten(0, (batch, steps))
            sequence = []
            for x in current.unbind(1):
                enhanced = cross(x, previous)
                sequence.append(enhanced)
                # Keep gradients through the patch history during distillation.
                previous = enhanced[:, PATCH_START:]

            level = torch.stack(sequence, dim=1)
            levels.append(level)
            tokens = level.flatten(0, 1)[..., :FEATURE_DIM]
        return torch.stack(levels, dim=2)
