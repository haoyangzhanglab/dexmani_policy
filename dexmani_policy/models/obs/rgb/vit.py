"""DINO frame encoders with frozen, full or low-rank adaptation."""

from collections.abc import Sequence
from os.path import expanduser
from typing import Any, Literal

import torch
from safetensors.torch import load_model
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel
from transformers.utils import SAFE_WEIGHTS_NAME, cached_file

from dexmani_policy.models.obs.rgb.base import RGBEncoder


def apply_lora(backbone: nn.Module, kind: str) -> nn.Module:
    from peft import LoraConfig, get_peft_model

    if kind == "dinov2":
        ffn = ["weights_in", "weights_out"] if backbone.config.use_swiglu_ffn else ["fc1", "fc2"]
        targets = ["query", "key", "value", "dense", *ffn]
    else:
        targets = [
            name
            for name, module in backbone.named_modules()
            if name.startswith("blocks.") and isinstance(module, nn.Linear)
        ]

    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, bias="none", use_rslora=True
    )
    return get_peft_model(backbone, lora_config)


class ViTEncoder(RGBEncoder):
    """Read out the class token, the patch grid or its spatial mean."""

    def __init__(
        self,
        kind: Literal["dinov2", "dinov3"],
        *,
        architecture: dict[str, Any],
        image_size: Sequence[int],
        tune_mode: Literal["freeze", "full", "lora"],
        readout: Literal["avg", "cls", "patch"],
        out_dim: int | None,
        weights: str | None = None,
        **preprocess: Any,
    ) -> None:
        super().__init__(**preprocess)
        if readout not in ("avg", "cls", "patch"):
            raise ValueError(f"Unsupported ViT readout: {readout}")

        self.kind = kind
        self.readout = readout

        if kind == "dinov3":
            import timm

            self.backbone = timm.create_model(**architecture, pretrained=False)
            patch_h, patch_w = self.backbone.patch_embed.patch_size
            hidden_dim = self.backbone.num_features
        elif kind == "dinov2":
            config = AutoConfig.for_model(**architecture)
            config._attn_implementation = "sdpa"
            self.backbone = AutoModel.from_config(config, torch_dtype=torch.float32)
            patch_h = patch_w = int(config.patch_size)
            hidden_dim = int(config.hidden_size)
        else:
            raise ValueError(f"Unsupported ViT backbone: {kind}")

        height, width = image_size
        if height % patch_h or width % patch_w:
            raise ValueError(f"RGB image_size {image_size} must be divisible by patch size {(patch_h, patch_w)}")

        self.num_patches = (height // patch_h) * (width // patch_w)
        self.out_dim = hidden_dim if out_dim is None else out_dim
        self.proj = nn.Identity() if self.out_dim == hidden_dim else nn.Linear(hidden_dim, self.out_dim)

        # Load the original backbone before PEFT wraps any of its layers.
        if weights is not None:
            path = cached_file(expanduser(weights), SAFE_WEIGHTS_NAME)
            load_model(self.backbone, path, strict=True)

        if tune_mode == "lora":
            self.tune_mode = tune_mode
            self.backbone = apply_lora(self.backbone, kind).train()
        else:
            self.set_tune_mode(tune_mode)

    def forward(self, rgb: Tensor) -> Tensor:
        rgb = self.preprocess(rgb)
        if self.kind == "dinov3":
            tokens = self.backbone.forward_features(rgb)
        else:
            tokens = self.backbone(pixel_values=rgb, return_dict=True).last_hidden_state

        if self.readout == "cls":
            features = tokens[:, 0]
        else:
            # Taking the final grid excludes both the class token and any DINO register tokens.
            patches = tokens[:, -self.num_patches :]
            features = patches.mean(dim=1) if self.readout == "avg" else patches

        return self.proj(features)
