"""Open demonstration windows and bind one experiment to the observed training split."""

from pathlib import Path

import numpy as np
import torch
from hydra.utils import get_class, instantiate

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.common.validation import positive_float, positive_int
from dexmani_policy.datasets.loader import WindowLoader
from dexmani_policy.training.config import prepare_run


def action_component(target, key):
    component = get_class(target)
    if key not in component.supported_action_keys:
        raise ValueError(f"{component.__name__} does not support action_key={key!r}")
    return component


def build_dataset(cfg):
    """Inspect the training data without resolving run paths or loading evaluation code."""
    options = cfg["dataset"]
    if "agent" not in cfg:
        return instantiate(options, zarr_path=cfg["zarr_path"], _convert_="all")

    agent = cfg["agent"]
    policy = action_component(agent["_target_"], cfg["action_key"])
    encoder = agent.get("encoder", {})
    modalities = options["sensor_modalities"]
    if encoder.get("use_tactile") is False:
        modalities = [key for key in modalities if key != "finger_tactile_force"]
    dataset = instantiate(
        options, zarr_path=cfg["zarr_path"], action_key=cfg["action_key"], horizon=cfg["horizon"],
        obs_horizon=cfg["n_obs_steps"], n_action_steps=cfg["n_action_steps"],
        sensor_modalities=modalities, mask_action_padding=policy.mask_action_padding,
        pc_dim=encoder.get("pc_dim", options.get("pc_dim")), _convert_="all",
    )
    action_space = "eef_rotvec" if dataset.action_key == "action_rotvec" else "joint"
    if dataset.episode_store.attrs["action_space"] != action_space:
        raise ValueError(f"Dataset action_space must be {action_space} for {dataset.action_key}")
    return dataset


def dataset_metadata(dataset):
    """Describe the actual training windows independently of the requested split."""
    store = dataset.episode_store
    attrs = store.attrs
    episodes = [
        [store.episode_ids[i], int(store.episode_starts[i]), int(store.episode_ends[i])]
        for i in np.flatnonzero(dataset.episode_mask)
    ]
    metadata: dict = {"training_windows": {"episodes": episodes, "num_windows": len(dataset)}}
    if dataset.action_key is None:
        metadata["training_data"] = dataset.sources
    else:
        metadata["control_dt_s"] = positive_float(attrs["dt"], "dataset dt")
        metadata["normalization_dims"] = dataset.normalization_dims

    if dataset.action_key == "action_rotvec":
        if attrs["observation_timing"] != "before_action":
            raise ValueError("DexJoCo requires observations recorded before the corresponding action")
        metadata["data_processing"] = dexjoco_observation_processing(
            attrs["data_processing"], dataset.sensor_modalities,
        )
        metadata["train_group"] = "rand_full" if attrs["randomize"] else "rand_obj"
    else:
        processing = attrs.get("data_processing") or {}
        metadata["data_processing"] = {key: processing[key] for key in store.data if key in processing} or None
    return metadata


def prepare_training(cfg, *extra_files, resume=False):
    """Resolve run settings, then infer model dimensions and step counts from training data."""
    cfg = prepare_run(cfg, *extra_files, resume=resume)
    training = cfg["training"]
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = training.get("cudnn_benchmark", True)
    if "agent" in cfg:
        action_component(cfg["env_runner"]["_target_"], cfg["action_key"])
    dataset = build_dataset(cfg)
    store = dataset.episode_store
    store.check_task(cfg["task_name"])
    cfg["zarr_path"] = store.path
    print(
        f"[Dataset] {Path(store.path).name}: train sources={len(dataset.sources['train_episode_ids'])}, "
        f"val sources={len(dataset.sources['val_episode_ids'])}, windows={len(dataset):,}, "
        f"fields={', '.join(store.data)}"
    )

    metadata = dataset_metadata(dataset)
    if resume:
        for key, value in metadata.items():
            if key == "control_dt_s":
                validate_control_dt(value, cfg[key])
            elif cfg[key] != value:
                raise ValueError(f"Training dataset changed on resume: {key}")
    else:
        cfg.update(metadata)

    if "agent" in cfg:
        cfg["dataset"]["sensor_modalities"] = dataset.sensor_modalities
        agent = cfg["agent"]
        agent["action_dim"] = dataset.width("action", agent["action_dim"])
        encoder = agent.get("encoder", {})
        if "state_dim" in encoder:
            encoder["state_dim"] = dataset.width(encoder["state_key"], encoder["state_dim"])

    loop = training["loop"]
    loader = WindowLoader(
        dataset, seed=training["seed"], accumulation=loop["gradient_accumulation_steps"], **cfg["dataloader"],
    )
    steps = loop["total_train_steps"]
    if steps is None:
        steps = training["num_epochs"] * loader.updates_per_epoch
    loop["total_train_steps"] = positive_int(steps, "total_train_steps")
    return cfg, loader
