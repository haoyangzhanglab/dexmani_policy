from os.path import expanduser
from typing import Literal

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModel, SiglipVisionConfig, SiglipVisionModel
from transformers.utils import SAFE_WEIGHTS_NAME, cached_file

from .rgb_encoder import RGBEncoder


def apply_lora(backbone, kind):
    from peft import LoraConfig, get_peft_model

    if kind == "dinov2":
        ffn = ["weights_in", "weights_out"] if backbone.config.use_swiglu_ffn else ["fc1", "fc2"]
        targets = ["query", "key", "value", "dense", *ffn]
    elif kind == "dinov3":
        targets = [
            name for name, module in backbone.named_modules()
            if name.startswith("blocks.") and isinstance(module, nn.Linear)
        ]
    else:
        targets = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
    config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=targets, bias="none", use_rslora=True,
    )
    return get_peft_model(backbone, config)


class ViTEncoder(RGBEncoder):
    def __init__(
        self, kind: str, *, architecture: dict,
        tune_mode: Literal["freeze", "full", "lora"],
        global_token_type: Literal["avg", "cls", "pooler"] = "avg",
        out_dim: int | None = None, **preprocess,
    ):
        super().__init__(**preprocess)
        token_types = {
            "dinov2": ("avg", "cls", "pooler"), "dinov3": ("avg", "cls"), "siglip": ("avg", "pooler"),
        }[kind]
        if global_token_type not in token_types:
            raise ValueError(f"Unsupported global_token_type: {global_token_type}")

        self.kind = kind
        self.global_token_type = global_token_type
        if kind == "dinov3":
            import timm

            self.backbone = timm.create_model(**architecture, pretrained=False)
            self.patch_size = self.backbone.patch_embed.patch_size[0]
            hidden_dim = self.backbone.num_features
            self.num_prefix_tokens = self.backbone.num_prefix_tokens
        else:
            if kind == "dinov2":
                config = AutoConfig.for_model(**architecture)
            else:
                # HF from_dict mutates its input.
                config = SiglipVisionConfig.from_dict(dict(architecture))
                config.vision_use_head = global_token_type == "pooler"
            config._attn_implementation = "sdpa"
            if kind == "dinov2":
                self.backbone = AutoModel.from_config(config, torch_dtype=torch.float32)
            else:
                self.backbone = SiglipVisionModel(config)
            self.patch_size = int(config.patch_size)
            hidden_dim = int(config.hidden_size)
            self.num_prefix_tokens = (
                1 + int(getattr(config, "num_register_tokens", 0)) if kind == "dinov2" else 0
            )
        self.out_dim = hidden_dim if out_dim is None else int(out_dim)
        self.proj = nn.Identity() if self.out_dim == hidden_dim else nn.Linear(hidden_dim, self.out_dim)

        if tune_mode == "lora":
            self.tune_mode = tune_mode
            self.backbone = apply_lora(self.backbone, kind).train()
        else:
            self.set_tune_mode(tune_mode)

    def load_pretrained(self, source):
        """Read only the vision tensors into the already constructed network."""
        backbone = self.backbone.get_base_model() if self.tune_mode == "lora" else self.backbone
        path = cached_file(expanduser(source), SAFE_WEIGHTS_NAME)
        with safe_open(path, framework="pt") as weights:
            # PEFT wraps adapted layers in base_layer. Preserve the new LoRA parameters.
            state = {
                key: value if ".lora_" in key else weights.get_tensor(key.replace(".base_layer.", "."))
                for key, value in backbone.state_dict().items()
            }
            backbone.load_state_dict(state)

    def forward(self, rgb: torch.Tensor, *, return_patches: bool = False) -> torch.Tensor:
        rgb = self.preprocess(rgb)
        if self.kind == "dinov3":
            tokens = self.backbone.forward_features(rgb)
        else:
            options = {"interpolate_pos_encoding": True} if self.kind == "siglip" else {}
            outputs = self.backbone(pixel_values=rgb, return_dict=True, **options)
            if not return_patches and self.global_token_type == "pooler":
                return self.proj(outputs.pooler_output)
            tokens = outputs.last_hidden_state
        if not return_patches and self.global_token_type == "cls":
            return self.proj(tokens[:, 0])
        patches = tokens[:, self.num_prefix_tokens :]
        return self.proj(patches if return_patches else patches.mean(dim=1))
