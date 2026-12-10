#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)

exec python - "$PROJECT_DIR/data/pretrained" "$@" <<'PY'
import argparse
import sys
from pathlib import Path

models = {
    "r3d": ("eddie-cui/r3d-weights", "uni3d", ("model.safetensors",)),
    "dinov2": ("facebook/dinov2-small", "dinov2-small", ("config.json", "model.safetensors")),
    "dinov3": (
        "timm/vit_small_patch16_dinov3.lvd1689m", "dinov3-small", ("config.json", "model.safetensors", "LICENSE.md"),
    ),
    "siglip": (
        "google/siglip-base-patch16-224", "siglip-base-patch16-224",
        ("config.json", "preprocessor_config.json", "README.md", "model.safetensors"),
    ),
}
presets = {"all": ("r3d", "dinov2"), "sat": ("dinov2",), "dqrise": ("dinov2",)}
parser = argparse.ArgumentParser(
    prog="download_pretrained.sh", description="Prepare pretrained weights. The default downloads Uni3D and DINOv2.",
)
parser.add_argument("method", nargs="?", choices=(*presets, *models), default="all")
method = parser.parse_args(sys.argv[2:]).method

from huggingface_hub import hf_hub_download

target_dir = Path(sys.argv[1])
for name in presets.get(method, (method,)):
    repo_id, subdirectory, filenames = models[name]
    directory = target_dir / subdirectory
    for filename in filenames:
        destination = directory / filename
        if destination.is_file():
            print(f"[download_pretrained] Already exists: {destination}")
            continue
        hf_hub_download(repo_id, filename, local_dir=directory)
        print(f"[download_pretrained] Downloaded: {destination}")
PY
