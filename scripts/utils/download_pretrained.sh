#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)

exec python - "$PROJECT_DIR/data/pretrained" "$@" <<'PY'
import argparse
import sys
from pathlib import Path

models = {
    "dinov2": ("facebook/dinov2-small", "dinov2-small", ("config.json", "model.safetensors")),
    "dinov3": (
        "timm/vit_small_patch16_dinov3.lvd1689m", "dinov3-small", ("config.json", "model.safetensors", "LICENSE.md"),
    ),
    "siglip": (
        "google/siglip-base-patch16-224", "siglip-base-patch16-224",
        ("config.json", "preprocessor_config.json", "README.md", "model.safetensors"),
    ),
}
parser = argparse.ArgumentParser(
    prog="download_pretrained.sh", description="Prepare pretrained RGB weights (default: DINOv2-small).",
)
parser.add_argument("model", nargs="?", choices=models, default="dinov2")
repo_id, subdirectory, filenames = models[parser.parse_args(sys.argv[2:]).model]

from huggingface_hub import hf_hub_download

directory = Path(sys.argv[1]) / subdirectory
for filename in filenames:
    destination = directory / filename
    if destination.is_file():
        print(f"[download_pretrained] Already exists: {destination}")
        continue
    hf_hub_download(repo_id, filename, local_dir=directory)
    print(f"[download_pretrained] Downloaded: {destination}")
PY
