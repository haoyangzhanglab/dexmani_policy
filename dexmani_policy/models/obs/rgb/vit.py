from os.path import expanduser
from typing import Literal

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModel
from transformers.utils import SAFE_WEIGHTS_NAME, cached_file

from .base import RGBEncoder


def apply_lora(backbone, kind):
    from peft import LoraConfig, get_peft_model

    if kind == "dinov2":
        ffn = ["weights_in", "weights_out"] if backbone.config.use_swiglu_ffn else ["fc1", "fc2"]
        targets = ["query", "key", "value", "dense", *ffn]
    else:
        targets = [
            name for name, module in backbone.named_modules()
            if name.startswith("blocks.") and isinstance(module, nn.Linear)
        ]
    config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, bias="none", use_rslora=True,
    )
    return get_peft_model(backbone, config)


class ViTEncoder(RGBEncoder):
    def __init__(
        self, kind: Literal["dinov2", "dinov3"], *, architecture: dict,
        tune_mode: Literal["freeze", "full", "lora"],
        readout: Literal["avg", "cls", "patches"],
        out_dim: int | None = None, **preprocess,
    ):
        super().__init__(**preprocess)
        if readout not in ("avg", "cls", "patches"):
            raise ValueError(f"Unsupported ViT readout: {readout}")

        self.kind = kind
        self.readout = readout
        if kind == "dinov3":
            import timm

            self.backbone = timm.create_model(**architecture, pretrained=False)
            patch_h, patch_w = self.backbone.patch_embed.patch_size
            hidden_dim = self.backbone.num_features
            self.num_prefix_tokens = self.backbone.num_prefix_tokens
        elif kind == "dinov2":
            config = AutoConfig.for_model(**architecture)
            config._attn_implementation = "sdpa"
            self.backbone = AutoModel.from_config(config, torch_dtype=torch.float32)
            patch_h = patch_w = int(config.patch_size)
            hidden_dim = int(config.hidden_size)
            self.num_prefix_tokens = 1 + int(getattr(config, "num_register_tokens", 0))
        else:
            raise ValueError(f"Unsupported ViT backbone: {kind}")
        height, width = self.image_size
        if height % patch_h or width % patch_w:
            raise ValueError(f"RGB image_size {self.image_size} must be divisible by patch size {(patch_h, patch_w)}")
        self.patch_grid = (height // patch_h, width // patch_w)
        self.out_dim = hidden_dim if out_dim is None else int(out_dim)
        self.proj = nn.Identity() if self.out_dim == hidden_dim else nn.Linear(hidden_dim, self.out_dim)

        if tune_mode == "lora":
            self.tune_mode = tune_mode
            self.backbone = apply_lora(self.backbone, kind).train()
        else:
            self.set_tune_mode(tune_mode)

    def load_pretrained(self, source):
        backbone = self.backbone.get_base_model() if self.tune_mode == "lora" else self.backbone
        path = cached_file(expanduser(source), SAFE_WEIGHTS_NAME)
        with safe_open(path, framework="pt") as weights:
            # PEFT wraps adapted layers in base_layer. Preserve the new LoRA parameters.
            state = {
                key: value if ".lora_" in key else weights.get_tensor(key.replace(".base_layer.", "."))
                for key, value in backbone.state_dict().items()
            }
            backbone.load_state_dict(state)

    def forward_intermediates(self, rgb: torch.Tensor, layer_indices: list[int]) -> list[torch.Tensor]:
        """Return unnormalized DINOv3 patch tokens [BT, P, D] in block order."""
        if self.kind != "dinov3":
            raise ValueError("Intermediate patch features require DINOv3")
        # EVA already strips the CLS and register tokens from each intermediate.
        return self.backbone.forward_intermediates(
            self.preprocess(rgb), indices=layer_indices, output_fmt="NLC",
            norm=False, stop_early=True, intermediates_only=True,
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Read a global vector or a BCHW feature grid from the final normalized tokens."""
        rgb = self.preprocess(rgb)
        if self.kind == "dinov3":
            tokens = self.backbone.forward_features(rgb)
        else:
            tokens = self.backbone(pixel_values=rgb, return_dict=True).last_hidden_state
        if self.readout == "cls":
            return self.proj(tokens[:, 0])
        # Only spatial tokens have image coordinates. Skip CLS and any registers.
        patches = tokens[:, self.num_prefix_tokens:]
        if self.readout == "avg":
            return self.proj(patches.mean(dim=1))
        return self.proj(patches).transpose(1, 2).unflatten(-1, self.patch_grid)
