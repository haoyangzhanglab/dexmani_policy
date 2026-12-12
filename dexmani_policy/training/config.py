from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from dexmani_policy.common.config import positive_int
from dexmani_policy.common.io_util import atomic_path

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def save_run_config(cfg: DictConfig) -> None:
    with atomic_path(Path(cfg.workspace.output_dir) / "config.yaml") as temporary:
        OmegaConf.save(cfg, temporary, resolve=True)


def load_config(config, overrides=()):
    path = Path(config)
    if path.is_absolute() or ".." in path.parts or not str(config) or str(config).startswith("~"):
        raise ValueError("Config must be a name or relative path under the config directory")
    name = path.with_suffix("").as_posix() if path.suffix == ".yaml" else path.as_posix()
    with hydra.initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base=None):
        return hydra.compose(config_name=name, overrides=list(overrides))


def normalize_output_dir(cfg) -> Path:
    output_dir = Path(cfg.workspace.output_dir).expanduser().resolve(strict=False)
    cfg.workspace.output_dir = str(output_dir)
    return output_dir


def check_fresh_output(output_dir, *extra_files):
    output_dir = Path(output_dir)
    for name in ("config.yaml", "metrics.jsonl", "checkpoints", *extra_files):
        path = output_dir / name
        if path.exists():
            raise FileExistsError(f"Training output already exists: {path}")


def validate_config(cfg, policy_class):
    if not 0 <= cfg.training.max_grad_norm < float("inf"):
        raise ValueError("training.max_grad_norm must be finite and nonnegative")
    if cfg.training.loop.total_train_steps is None:
        positive_int(cfg.training.num_epochs, "training.num_epochs")
    else:
        positive_int(cfg.training.loop.total_train_steps, "training.loop.total_train_steps")
    for name in ("log_interval_steps", "gradient_accumulation_steps"):
        positive_int(cfg.training.loop[name], f"training.loop.{name}")
    positive_int(cfg.training.save_interval_steps, "training.save_interval_steps")

    if cfg.optimizer.get("obs_lr") is not None and cfg.optimizer.obs_lr < 0:
        raise ValueError("optimizer.obs_lr must be non-negative (0 freezes obs_encoder in eval mode)")

    if cfg.action_key not in policy_class.supported_action_keys:
        raise ValueError(f"{policy_class.__name__} does not support {cfg.action_key}")
    if cfg.agent.get("center_rotvec", False) and cfg.action_key != "action_rotvec":
        raise ValueError("agent.center_rotvec requires action_rotvec")
