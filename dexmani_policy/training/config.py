import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, cast

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict

from dexmani_policy.common.config import positive_int
from dexmani_policy.common.io_util import atomic_path

if TYPE_CHECKING:
    from dexmani_policy.agents.policies.base import Policy

CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def code_revision(source_dir: Path = CONFIG_ROOT.parent.parent) -> dict[str, str | bool | None]:
    commit = os.environ.get("DEXMANI_POLICY_GIT_COMMIT")
    dirty_value = os.environ.get("DEXMANI_POLICY_GIT_DIRTY")
    # An uploaded snapshot can sit inside another checkout's outputs/ directory.
    if commit is None and dirty_value is None and (source_dir / ".git").exists():
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "--verify", "--quiet", "HEAD"], cwd=source_dir, stdout=subprocess.PIPE, text=True,
            ).stdout.strip()
            status = subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=source_dir,
            )
        except FileNotFoundError:
            dirty = None
        else:
            dirty = bool(status)
    else:
        if dirty_value not in (None, "", "true", "false"):
            raise ValueError(f"Invalid DEXMANI_POLICY_GIT_DIRTY: {dirty_value!r}")
        dirty = dirty_value == "true" if dirty_value else None
    return {"git_commit": commit or None, "git_dirty": dirty}


def save_run_config(cfg: DictConfig, *, resuming: bool = False) -> None:
    if not resuming:
        with open_dict(cfg):
            cfg.code_revision = code_revision()
    with atomic_path(Path(cfg.workspace.output_dir) / "config.yaml") as temporary:
        OmegaConf.save(cfg, temporary, resolve=True)


def load_config(config, overrides=()):
    path = Path(config)
    if path.is_absolute() or ".." in path.parts or not str(config) or str(config).startswith("~"):
        raise ValueError("Config must be a name or relative path under the config directory")
    name = path.with_suffix("").as_posix() if path.suffix == ".yaml" else path.as_posix()
    with hydra.initialize_config_dir(config_dir=str(CONFIG_ROOT), version_base=None):
        return hydra.compose(config_name=name, overrides=list(overrides))


def assemble_policy_config(cfg):
    """Assemble the shared dataset, window and environment protocol."""
    with open_dict(cfg):
        action_key = cfg.action_key
        for key in ("horizon", "n_obs_steps", "n_action_steps"):
            cfg.agent[key] = cfg[key]
        cfg.dataset.update(
            action_key=action_key, zarr_path=cfg.zarr_path,
            horizon=cfg.horizon, obs_horizon=cfg.n_obs_steps,
            pad_before=cfg.n_obs_steps - 1, pad_after=cfg.n_action_steps - 1,
        )
        if "pc_dim" in cfg.agent:
            cfg.dataset.pc_dim = cfg.agent.pc_dim
        cfg.env_runner.task_name = cfg.task_name
        if action_key != "action_rotvec":
            cfg.env_runner.env_kwargs = {
                **(cfg.env_runner.env_kwargs or {}),
                "control_mode": "ee" if action_key == "action_ee" else "joint",
            }
    return cfg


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


def validate_config(cfg):
    if not 0 <= cfg.training.max_grad_norm < float("inf"):
        raise ValueError("training.max_grad_norm must be finite and nonnegative")
    for name in ("total_train_steps", "log_interval_steps", "gradient_accumulation_steps"):
        positive_int(cfg.training.loop[name], f"training.loop.{name}")

    if cfg.optimizer.get("obs_lr") is not None and cfg.optimizer.obs_lr < 0:
        raise ValueError("optimizer.obs_lr must be non-negative (0 freezes obs_encoder in eval mode)")

    cls = cast("type[Policy]", hydra.utils.get_class(cfg.agent._target_))
    if cfg.action_key not in cls.supported_action_keys:
        raise ValueError(f"{cls.__name__} does not support {cfg.action_key}")
    if cfg.agent.get("center_rotvec", False) and cfg.action_key != "action_rotvec":
        raise ValueError("agent.center_rotvec requires action_rotvec")
    foresight = cfg.agent.get("foresight_enabled", False)
    if foresight and not cfg.training.use_ema:
        raise ValueError("Hand Query Foresight requires training.use_ema=true")
    if cfg.dataset.get("foresight_enabled", False) != foresight:
        raise ValueError("Dataset and agent foresight_enabled settings must match")
    if "future_horizon" in cfg.dataset and cfg.dataset.future_horizon != cfg.n_action_steps:
        raise ValueError("Hand Query Foresight requires dataset.future_horizon == n_action_steps")
