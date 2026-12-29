"""Frozen VGGT features for VO-DP preprocessing and deployment."""

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dexmani_policy.common.io import load_checkpoint, module_state

PATCH_SIZE = 14
FEATURE_DIM = 1024


def patch_grid(image_size: list[int]) -> tuple[int, int]:
    """Round the width to whole patches, then choose the nearest height at the input aspect ratio."""
    height, width = image_size
    cols = round(width / PATCH_SIZE)
    rows = round(height * cols / width)
    return rows, cols


class PatchRoPE(nn.Module):
    """Cache per-axis rotations for a fixed single-view token layout."""

    sin: Tensor
    cos: Tensor

    def __init__(self, positions: Tensor, head_dim: int, *, base: float = 100.0) -> None:
        super().__init__()
        axis_dim = head_dim // 2
        exponents = torch.arange(0, axis_dim, 2, device=positions.device).float() / axis_dim
        inv_freq = 1.0 / (base**exponents)
        angles = (positions[..., None] * inv_freq).repeat(1, 1, 2)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.register_buffer("cos", angles.cos(), persistent=False)

    def forward(self, x: Tensor, _: Tensor | None = None) -> Tensor:
        # Rotating a whole head would mix row and column coordinates.
        axes = x.unflatten(-1, (2, -1))
        first, second = axes.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return (axes * self.cos + rotated * self.sin).flatten(-2)


def load_aggregator(
    path: str, grid: tuple[int, int], device: torch.device, *, cached_layer_indices: tuple[int, ...] = (23,)
) -> nn.Module:
    """Load only the VGGT backbone. Cached training skips these imports."""
    from accelerate import init_empty_weights
    from vggt.models.aggregator import Aggregator

    # VGGT's RGB statistics are nonpersistent buffers, absent from the checkpoint.
    with torch.random.fork_rng(devices=[]), init_empty_weights(include_buffers=False):
        aggregator = Aggregator(cached_layer_indices=cached_layer_indices)

    weights = module_state(load_checkpoint(path), "aggregator")
    aggregator.load_state_dict(weights, assign=True)

    # VGGT reserves (0, 0) for camera and register tokens.
    positions = aggregator.position_getter(1, *grid, device=device)[0]
    positions = F.pad(positions + 1, (0, 0, aggregator.patch_start_idx, 0))
    head_dim = aggregator.frame_blocks[0].attn.head_dim
    aggregator.rope = PatchRoPE(positions, head_dim, base=aggregator.rope.base_frequency)

    # VGGT's int(positions.max()) would synchronize the GPU for every Q and K.
    for block in (*aggregator.frame_blocks, *aggregator.global_blocks):
        block.attn.rope = aggregator.rope

    return aggregator.to(device=device, dtype=torch.float32)


class VODPFeatureExtractor(nn.Module):
    """Extract aligned semantic and geometric patches from a single RGB view."""

    def __init__(self, rgb: dict[str, Any], device: torch.device) -> None:
        super().__init__()
        grid = patch_grid(rgb["image_size"])
        self.aggregator = load_aggregator(rgb["weights_path"], grid, device)
        self.eval().requires_grad_(False)

        rows, cols = grid
        self.size = (rows * PATCH_SIZE, cols * PATCH_SIZE)
        self.interpolation = rgb["interpolation"]
        self.antialias = rgb["antialias"]

    def forward(self, rgb: Tensor) -> tuple[Tensor, Tensor]:
        images = rgb.float() / 255.0
        images = F.interpolate(
            images, self.size, mode=self.interpolation, align_corners=False, antialias=self.antialias
        )

        # Reuse VGGT's DINOv2 pass instead of encoding each image twice.
        semantic: list[Tensor] = []
        with self.aggregator.patch_embed.register_forward_hook(
            lambda module, args, output: semantic.append(output["x_norm_patchtokens"])
        ):
            layers, patch_start = self.aggregator(images[:, None])

        # Average adjacent channels within each half of the concatenated frame and global features.
        geometry = layers[-1][:, 0, patch_start:]
        geometry = geometry.unflatten(-1, (FEATURE_DIM, 2)).mean(-1)
        return semantic[0], geometry
