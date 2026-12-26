#!/usr/bin/env bash
set -eu

usage() {
    echo "Usage: ${0##*/} [dinov3|dinov2] (default: dinov3)"
    exit "$1"
}

(( $# <= 1 )) || usage 2 >&2
vision=${1-dinov3}
files=(config.json model.safetensors)
case "$vision" in
    dinov2) repo=facebook/dinov2-small ;;
    dinov3) repo=timm/vit_small_patch16_dinov3.lvd1689m; files+=(LICENSE.md) ;;
    -h|--help) usage 0 ;;
    *) usage 2 >&2 ;;
esac

# Read the same weight directory that Hydra passes to the model.
CDPATH= cd -- "$(dirname -- "$0")/.."
directory=$(python -c '
import sys
from pathlib import Path
from omegaconf import OmegaConf
cfg = OmegaConf.load("dexmani_policy/configs/dp.yaml")
cfg.vision = sys.argv[1]
print(Path(cfg.initialization.rgb).resolve())
' "$vision")

for file in "${files[@]}"; do
    path=$directory/$file
    [[ -f "$path" && -s "$path" ]] && continue
    options=()
    # An empty file may still have cached download metadata.
    [[ -e "$path" ]] && options+=(--force-download)
    huggingface-cli download "$repo" "$file" --local-dir "$directory" "${options[@]}" >/dev/null
done
printf '%s\n' "$directory"
