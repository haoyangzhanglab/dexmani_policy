#!/usr/bin/env bash
exec python - "$0" "$@" <<'PY'
import argparse
import sys
from pathlib import Path

MODELS = {
    "dinov2": ("facebook/dinov2-small", "dinov2-small", ("config.json", "model.safetensors")),
    "dinov3": (
        "timm/vit_small_patch16_dinov3.lvd1689m",
        "dinov3-small",
        ("config.json", "model.safetensors", "LICENSE.md"),
    ),
    "siglip": (
        "google/siglip-base-patch16-224",
        "siglip-base-patch16-224",
        ("config.json", "preprocessor_config.json", "README.md", "model.safetensors"),
    ),
}

script = Path(sys.argv[1]).resolve()
parser = argparse.ArgumentParser(prog=script.name, description="Prepare pretrained RGB weights (default: DINOv2-small).")
parser.add_argument("model", nargs="?", choices=MODELS, default="dinov2")
repo_id, subdirectory, filenames = MODELS[parser.parse_args(sys.argv[2:]).model]
directory = script.parents[1] / "data" / "pretrained" / subdirectory

from huggingface_hub import hf_hub_download

for filename in filenames:
    destination = directory / filename
    if destination.is_file():
        print(f"[download_pretrained] Already exists: {destination}")
        continue
    hf_hub_download(repo_id, filename, local_dir=directory)
    print(f"[download_pretrained] Downloaded: {destination}")
PY
