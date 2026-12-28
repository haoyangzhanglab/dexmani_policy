"""Trainable fusion of GAP visual tokens and robot state."""

from typing import Any

import torch
from torch import Tensor, nn

from dexmani_policy.models.obs.rgb.gap import GAPFeatureExtractor, patch_grids


def patch_positions(grid: tuple[int, int], dim: int) -> Tensor:
    """GAP uses row then column, each with interleaved sine and cosine features."""
    height, width = grid
    y, x = torch.meshgrid(torch.arange(height) / height, torch.arange(width) / width, indexing="ij")

    # Each frequency uses a sine/cosine pair on both image axes.
    num_freqs = dim // 4
    scale = 10000 ** (torch.arange(num_freqs) / num_freqs)
    coords = torch.stack((y, x), dim=-1)[..., None]
    angles = coords * (2 * torch.pi) / scale
    return torch.stack((angles.sin(), angles.cos()), dim=-1).reshape(height * width, dim)


class GAPObsEncoder(nn.Module):
    """Fuse CLS, joint state, DINOv3 patches and Pi3 patches with positions in Q/K only."""

    patch_pos: Tensor

    def __init__(
        self,
        state_key: str,
        state_dim: int,
        rgb: dict[str, Any],
        feature_dim: int,
        encoder_depth: int,
        encoder_heads: int,
        encoder_dim_feedforward: int,
        encoder_dropout: float,
    ) -> None:
        super().__init__()
        self.state_key = state_key
        self.rgb = rgb
        self.state_encoder = nn.Linear(state_dim, feature_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, feature_dim))
        self.cls_pos_embed = nn.Embedding(1, feature_dim)
        self.state_pos_embed = nn.Embedding(1, feature_dim)

        dinov3_grid, self.pi3_grid = patch_grids(rgb["image_size"])
        positions = torch.cat([patch_positions(grid, feature_dim) for grid in (dinov3_grid, self.pi3_grid)])
        self.register_buffer("patch_pos", positions, persistent=False)

        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=encoder_heads,
            dim_feedforward=encoder_dim_feedforward,
            dropout=encoder_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(layer, encoder_depth, enable_nested_tensor=False)

    def prepare_for_inference(self) -> None:
        """Load the frozen vision models only when switching from cached tokens to live RGB."""
        self.extractor = GAPFeatureExtractor(self.rgb, self.cls_token.device)

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        if "rgb" in obs:
            dinov3, pi3 = self.extractor(obs["rgb"])
        else:
            dinov3, pi3 = obs["dinov3_features"], obs["pi3_features"]

        state = self.state_encoder(obs[self.state_key])[:, None]
        cls_token = self.cls_token.expand(len(state), -1, -1)
        memory = torch.cat((cls_token, state, dinov3, pi3), dim=1)
        positions = torch.cat((self.cls_pos_embed.weight, self.state_pos_embed.weight, self.patch_pos))

        for layer in self.context_encoder.layers:
            value = layer.norm1(memory)
            qk = value + positions
            update = layer.self_attn(qk, qk, value, need_weights=False)[0]
            memory = memory + layer.dropout1(update)

            update = layer.norm2(memory)
            update = layer.activation(layer.linear1(update))
            update = layer.linear2(layer.dropout(update))
            memory = memory + layer.dropout2(update)

        # The decoder unpacks [B, 2, N, D] as keys and values. Only keys get the position offset.
        return torch.stack((memory + positions, memory), dim=1)
