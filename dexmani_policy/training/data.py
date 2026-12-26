"""Select training demonstrations and bind their observation and action coordinates."""

from typing import Any

from dexmani_policy.common.actions import action_window, validate_action_steps, validate_control_dt
from dexmani_policy.common.observations import rgb_preprocessing
from dexmani_policy.datasets.demonstrations import DemonstrationDataset
from dexmani_policy.datasets.windows import EpisodeWindowDataset


def minimum_frames(cfg: dict[str, Any]) -> int:
    """Allow at most n_action_steps - 1 padded targets in an unmasked action window."""
    _, future = action_window(cfg["horizon"], cfg["n_obs_steps"])
    executed = validate_action_steps(cfg["n_action_steps"], future)
    return future - executed + 1


def training_dataset(cfg: dict[str, Any], *, mask_action_padding: bool) -> DemonstrationDataset:
    """Pass acquisition and window settings to the dataset without model internals."""
    encoder = cfg["policy"].get("encoder", {})
    return DemonstrationDataset(
        cfg["zarr_path"],
        cfg["dataset"],
        action_key=cfg["action_key"],
        horizon=cfg["horizon"],
        n_obs_steps=cfg["n_obs_steps"],
        min_frames=minimum_frames(cfg),
        pc_dim=encoder.get("pc_dim"),
        rgb_config=rgb_preprocessing(encoder),
        mask_action_padding=mask_action_padding,
    )


def bind_training_data(cfg: dict[str, Any], dataset: EpisodeWindowDataset[Any], *, resume: bool) -> None:
    """Bind a fresh split or verify the checkpoint before caching the selected frames."""
    store = dataset.episode_store
    store.validate_task(cfg["task_name"])
    cfg["zarr_path"] = store.path
    metadata = dataset.training_metadata()
    if not resume:
        cfg.update(metadata)
        cfg["normalization"] = {key: cfg["normalization"][key] for key in dataset.shape_meta}
        return

    for key, value in metadata.items():
        if key == "control_dt_s":
            validate_control_dt(value, cfg[key])
        elif cfg[key] != value:
            raise ValueError(f"Dataset or sampling differs from the checkpoint: {key}")
    dataset.cache_episodes()
