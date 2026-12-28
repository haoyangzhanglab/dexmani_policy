"""Frozen DINOv3 and Pi3 features and GAP's trainable semantic-geometric encoder."""

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def patch_grids(image_size: list[int]) -> tuple[tuple[int, int], tuple[int, int]]:
    height, width = image_size
    return (height // 16, width // 16), (round(height / 14), round(width / 14))


def load_dinov3(path: str, image_size: list[int], device: torch.device) -> nn.Module:
    """Load Meta's ViT-L/16 weights and match the reference RoPE on the inference device."""
    import timm
    from timm.layers.pos_embed_sincos import make_coords_dinov3
    from timm.models.eva import checkpoint_filter_fn

    model = timm.create_model(
        "vit_large_patch16_dinov3_qkvb", img_size=tuple(image_size), dynamic_img_size=False, num_classes=0
    )
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(checkpoint_filter_fn(weights, model))
    model.to(device)

    # timm regenerates FP32 periods and builds coordinates on CPU. GAP uses the
    # checkpoint's BF16-rounded periods and constructs the grid on the image device.
    rope = model.rope
    rope.periods.copy_(weights["rope_embed.periods"])
    coords = make_coords_dinov3(*model.patch_embed.grid_size, device=device)
    angles = (2 * torch.pi * coords[..., None] / rope.periods).flatten(1).tile(2)
    rope.pos_embed_cached = torch.cat((angles.sin(), angles.cos()), dim=-1)
    return model


class GAPFeatureExtractor(nn.Module):
    """Load GAP's external vision models only during preprocessing and deployment."""

    pixel_max: torch.Tensor

    def __init__(self, rgb: dict[str, Any], device: torch.device) -> None:
        super().__init__()

        from pi3.models.pi3 import Pi3

        self.pi3 = Pi3.from_pretrained(rgb["pi3_model_name_or_path"]).to(device)
        self.dinov3 = load_dinov3(rgb["dinov3_weights_path"], rgb["image_size"], device)

        _, (height, width) = patch_grids(rgb["image_size"])
        self.pi3_size = (14 * height, 14 * width)

        # Tensor division matches the reference's CPU / 255 before interpolation and BF16 rounding.
        self.register_buffer("pixel_max", torch.tensor(255.0, device=device), persistent=False)
        self.eval().requires_grad_(False)

    def encode_dinov3(self, images: torch.Tensor) -> torch.Tensor:
        images = (images - self.pi3.image_mean) / self.pi3.image_std
        return self.dinov3.forward_features(images)[:, self.dinov3.num_prefix_tokens :]

    def encode_pi3(self, images: torch.Tensor) -> torch.Tensor:
        images = (images - self.pi3.image_mean) / self.pi3.image_std
        with self.pi3_autocast(images.device):
            return self.pi3.encoder(images, is_training=True)["x_norm_patchtokens"]

    @staticmethod
    def pi3_autocast(device: torch.device) -> torch.autocast:
        bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
        return torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16, enabled=device.type == "cuda")

    def decode_pi3(self, frames: torch.Tensor, views: int) -> torch.Tensor:
        """Fuse each history and retain only its last view's point tokens."""
        with self.pi3_autocast(frames.device):
            hidden, pos = self.pi3.decode(frames, views, *self.pi3_size)
            points = self.pi3.point_decoder(hidden, xpos=pos)
        return points.unflatten(0, (-1, views))[:, -1, self.pi3.patch_start_idx :].float()

    def forward(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images = rgb.float() / self.pixel_max
        resized = F.interpolate(images, self.pi3_size, mode="bilinear", align_corners=False)
        return self.encode_dinov3(images), self.decode_pi3(self.encode_pi3(resized.contiguous()), views=1)


def patch_positions(grid: tuple[int, int], dim: int) -> torch.Tensor:
    """GAP uses row then column, each with interleaved sine and cosine features."""
    height, width = grid
    y, x = torch.meshgrid(torch.arange(height) / height, torch.arange(width) / width, indexing="ij")
    scale = 10000 ** (torch.arange(dim // 4) / (dim // 4))
    angles = torch.stack((y, x), dim=-1)[..., None] * (2 * torch.pi) / scale
    return torch.stack((angles.sin(), angles.cos()), dim=-1).reshape(height * width, dim)


class GAPObsEncoder(nn.Module):
    """Fuse CLS, joint state, DINOv3 patches and Pi3 patches with positions in Q/K only."""

    patch_pos: torch.Tensor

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

        grids = patch_grids(rgb["image_size"])
        self.pi3_grid = grids[1]
        positions = torch.cat([patch_positions(grid, feature_dim) for grid in grids])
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

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        if "rgb" in obs:
            dinov3, pi3 = self.extractor(obs["rgb"])
        else:
            dinov3, pi3 = obs["dinov3_features"], obs["pi3_features"]

        state = self.state_encoder(obs[self.state_key])[:, None]
        memory = torch.cat((self.cls_token.expand(len(state), -1, -1), state, dinov3, pi3), dim=1)
        token_positions = torch.cat((self.cls_pos_embed.weight, self.state_pos_embed.weight, self.patch_pos))

        for layer in self.context_encoder.layers:
            value = layer.norm1(memory)
            query = value + token_positions
            memory = memory + layer.dropout1(layer.self_attn(query, query, value, need_weights=False)[0])

            hidden = layer.activation(layer.linear1(layer.norm2(memory)))
            memory = memory + layer.dropout2(layer.linear2(layer.dropout(hidden)))

        # Cross-attention reuses the same observation keys and values at every DDIM step.
        return torch.stack((memory + token_positions, memory), dim=1)
