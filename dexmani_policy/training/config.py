from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from dexmani_policy.common.io_util import atomic_path

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def load_config(config, overrides=()):
    with hydra.initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base=None):
        return hydra.compose(config_name=str(config), overrides=list(overrides))


def start_run(cfg, seed, *extra_files):
    from dexmani_policy.common.pytorch_util import set_seed

    directory = Path(cfg.workspace.output_dir).expanduser().resolve()
    for name in ("config.yaml", "metrics.jsonl", *extra_files):
        path = directory / name
        if path.exists():
            raise FileExistsError(f"Training output already exists: {path}")
    cfg.workspace.output_dir = str(directory)
    set_seed(seed)


def init_run_output(cfg: DictConfig, *, resume=False) -> Path:
    directory = Path(cfg.workspace.output_dir)
    # Hydra may have created the parent. Claim the run before writing any artifacts.
    (directory / "checkpoints").mkdir(parents=True, exist_ok=resume)
    with atomic_path(directory / "config.yaml") as temporary:
        OmegaConf.save(cfg, temporary, resolve=True)
    return directory
