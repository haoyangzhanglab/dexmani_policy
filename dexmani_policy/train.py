"""Train a policy, action representation or observation encoder with a Hydra recipe."""

from pathlib import Path

import hydra
from hydra.core.config_store import ConfigStore
from hydra.utils import get_method
from omegaconf import OmegaConf

from dexmani_policy.training.setup import build_dataset

__all__ = ["build_dataset", "load_config", "main"]

CONFIG_ROOT = Path(__file__).resolve().with_name("config")

# Keep vision=... and Hydra sweeps while storing all visual backbones in one file.
for vision_name, preset in OmegaConf.load(CONFIG_ROOT / "common" / "vision.yaml").items():
    ConfigStore.instance().store(group="vision", name=vision_name, node=preset, package="_global_")


def load_config(config, overrides=()):
    """Compose a recipe for interactive inspection without starting a run."""
    with hydra.initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base=None):
        return hydra.compose(config_name=config, overrides=list(overrides))


@hydra.main(version_base=None, config_path=str(CONFIG_ROOT))
def main(cfg):
    from dexmani_policy.common.runtime import set_seed

    train = get_method(cfg._target_)
    cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    directory = Path(cfg["workspace"]["output_dir"]).expanduser().resolve()
    for name in ("config.yaml", "metrics.jsonl", "encoder.pt", "codebook.npz"):
        if (directory / name).exists():
            raise FileExistsError(f"Training output already exists: {directory / name}")
    cfg["workspace"]["output_dir"] = str(directory)
    set_seed(cfg["training"]["seed"])
    train(cfg)


if __name__ == "__main__":
    main()
