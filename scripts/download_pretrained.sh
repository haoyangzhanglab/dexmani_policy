#!/usr/bin/env bash
set -eu

usage() {
    echo "Usage: ${0##*/} [dinov3|dinov2|gap|vodp|r3dp] (default: dinov3)"
    exit "$1"
}

(( $# <= 1 )) || usage 2 >&2
vision=${1-dinov3}
case "$vision" in
    dinov2|dinov3|gap|vodp|r3dp) ;;
    -h|--help) usage 0 ;;
    *) usage 2 >&2 ;;
esac

CDPATH= cd -- "$(dirname -- "$0")/.."

# Use the model configs as the single source of weight paths.
python - "$vision" <<'PY'
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf


def download(repo: str, directory: Path, *files: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in files:
        path = directory / name
        if path.is_file() and path.stat().st_size:
            continue

        # Publish complete files without keeping Hub metadata in the weights directory.
        with TemporaryDirectory(dir=directory) as temp:
            downloaded = hf_hub_download(repo, name, local_dir=temp)
            Path(downloaded).replace(path)
    print(directory.resolve())


configs = Path("dexmani_policy/configs")
vision = sys.argv[1]
model_files = ("config.json", "model.safetensors")

if vision in ("vodp", "r3dp"):
    config = "vodp.yaml" if vision == "vodp" else "common/r3dp.yaml"
    rgb = OmegaConf.load(configs / config).policy.encoder.rgb
    weights = Path(rgb.weights_path)
    download("facebook/VGGT-1B", weights.parent, weights.name)

    if vision == "r3dp":
        path = Path(OmegaConf.load(configs / "pretrain/r3dp.yaml").initialization.dinov2)
        if not path.is_file() or not path.stat().st_size:
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temp:
                target = Path(temp) / path.name
                urlretrieve(f"https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/{path.name}", target)
                target.replace(path)
        print(path.resolve())
elif vision == "gap":
    rgb = OmegaConf.load(configs / "gap.yaml").policy.encoder.rgb
    weights = Path(rgb.dinov3_weights_path)

    download("PIA-SPACE-LAB/dinov3-vitl-pretrain-lvd1689m", weights.parent, weights.name, "LICENSE.md")
    download("yyfz233/Pi3", Path(rgb.pi3_model_name_or_path), *model_files)
else:
    cfg = OmegaConf.load(configs / "dp.yaml")
    cfg.vision = vision
    directory = Path(cfg.initialization.rgb)

    if vision == "dinov2":
        download("facebook/dinov2-small", directory, *model_files)
    else:
        download("timm/vit_small_patch16_dinov3.lvd1689m", directory, *model_files, "LICENSE.md")
PY
