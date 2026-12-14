"""Hydra recipes shared by the training entry points."""

from copy import deepcopy
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def load_config(config, overrides=()):
    with hydra.initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base=None):
        return hydra.compose(config_name=str(config), overrides=list(overrides))


def prepare_run(cfg: DictConfig | dict, *extra_files, resume=False) -> dict:
    """Resolve a fresh Hydra recipe once or reuse the resolved settings of a checkpoint."""
    from dexmani_policy.common.runtime import set_seed

    cfg = deepcopy(cfg)
    seed = cfg["training"]["seed"]
    if isinstance(cfg, DictConfig):
        # Freeze the seed before dataset.seed, then resolve dependent values in the private recipe.
        cfg.training.seed = seed
        OmegaConf.resolve(cfg)
        cfg = OmegaConf.to_container(cfg)
    if resume:
        return cfg

    workspace = cfg["workspace"]
    directory = Path(workspace["output_dir"]).expanduser().resolve()
    for name in ("config.yaml", "metrics.jsonl", *extra_files):
        path = directory / name
        if path.exists():
            raise FileExistsError(f"Training output already exists: {path}")
    workspace["output_dir"] = str(directory)
    set_seed(seed)
    return cfg
