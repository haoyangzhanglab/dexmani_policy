"""Frozen DINOv3 and Pi3 features for GAP preprocessing and online inference."""

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DINOV3_PATCH_SIZE = 16
PI3_PATCH_SIZE = 14


def patch_grids(image_size: list[int]) -> tuple[tuple[int, int], tuple[int, int]]:
    """DINOv3 uses the original image. Pi3 resizes to the nearest whole patch grid."""
    height, width = image_size
    dinov3_grid = (height // DINOV3_PATCH_SIZE, width // DINOV3_PATCH_SIZE)
    pi3_grid = (round(height / PI3_PATCH_SIZE), round(width / PI3_PATCH_SIZE))
    return dinov3_grid, pi3_grid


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

    # Recomputing RoPE in FP32 would lose the checkpoint's BF16 rounding.
    rope = model.rope
    rope.periods.copy_(weights["rope_embed.periods"])
    coords = make_coords_dinov3(*model.patch_embed.grid_size, device=device)
    angles = (2 * torch.pi * coords[..., None] / rope.periods).flatten(1).tile(2)
    rope.pos_embed_cached = torch.cat((angles.sin(), angles.cos()), dim=-1)
    return model


class GAPFeatureExtractor(nn.Module):
    """Load GAP's external vision models only during preprocessing and deployment."""

    pixel_max: Tensor

    def __init__(self, rgb: dict[str, Any], device: torch.device) -> None:
        super().__init__()

        from pi3.models.pi3 import Pi3

        self.pi3 = Pi3.from_pretrained(rgb["pi3_model_name_or_path"]).to(device)
        self.dinov3 = load_dinov3(rgb["dinov3_weights_path"], rgb["image_size"], device)

        _, (rows, cols) = patch_grids(rgb["image_size"])
        self.pi3_size = (PI3_PATCH_SIZE * rows, PI3_PATCH_SIZE * cols)

        # Match the reference's FP32 division before interpolation and BF16 rounding.
        self.register_buffer("pixel_max", torch.tensor(255.0, device=device), persistent=False)
        self.eval().requires_grad_(False)

    def encode_dinov3(self, images: Tensor) -> Tensor:
        images = (images - self.pi3.image_mean) / self.pi3.image_std
        return self.dinov3.forward_features(images)[:, self.dinov3.num_prefix_tokens :]

    def encode_pi3(self, images: Tensor) -> Tensor:
        images = (images - self.pi3.image_mean) / self.pi3.image_std
        with self.pi3_autocast(images.device):
            return self.pi3.encoder(images, is_training=True)["x_norm_patchtokens"]

    @staticmethod
    def pi3_autocast(device: torch.device) -> torch.autocast:
        bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
        return torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16, enabled=device.type == "cuda")

    def decode_pi3(self, frames: Tensor, views: int) -> Tensor:
        """Fuse each history and retain only its last view's point tokens."""
        with self.pi3_autocast(frames.device):
            hidden, pos = self.pi3.decode(frames, views, *self.pi3_size)
            points = self.pi3.point_decoder(hidden, xpos=pos)
        view_tokens = points.unflatten(0, (-1, views))
        return view_tokens[:, -1, self.pi3.patch_start_idx :].float()

    def forward(self, rgb: Tensor) -> tuple[Tensor, Tensor]:
        """Online inference has one view per sample, even when training used multi-view features."""
        images = rgb.float() / self.pixel_max
        pi3_rgb = F.interpolate(images, self.pi3_size, mode="bilinear", align_corners=False)

        dinov3 = self.encode_dinov3(images)
        view_tokens = self.encode_pi3(pi3_rgb.contiguous())
        return dinov3, self.decode_pi3(view_tokens, views=1)
