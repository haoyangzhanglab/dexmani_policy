from math import prod
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import open_dict
from torch.utils.data import DataLoader, Sampler

from dexmani_policy.common.config import (
    FIXED_OBSERVATION_SHAPES,
    dexjoco_observation_processing,
    positive_float,
    validate_control_dt,
)
from dexmani_policy.common.normalizer import LinearNormalizer, fit_limits, fit_mean_std
from dexmani_policy.common.pytorch_util import rebase_eef_rotvec
from dexmani_policy.datasets.split import format_split_summary


def record_dataset_path(cfg, store):
    if store.attrs["task_name"] != cfg.task_name:
        raise ValueError(f"Dataset task mismatch: dataset={store.attrs['task_name']}, config={cfg.task_name}")
    cfg.zarr_path = store.path


def fit_normalizer(dataset, normalizer: LinearNormalizer, modes, *, inherited=None, center_rotvec=False):
    """Keep pretrained coordinates and fit all remaining fields on training frames."""
    inherited = inherited or {}
    for key, state in inherited.items():
        normalizer[key].load_state_dict(state)
    for key, field in normalizer.fields.items():
        if key in inherited:
            continue
        source = dataset.action_key if key == "action" else key
        if source in dataset.sampler.vectors:
            chunks = (dataset.sampler.vectors[source],)
        else:
            chunks = dataset.episode_store.iter_chunks(source, dataset.train_mask)
        # Preserve structured fields (e.g. five fingertips), pool cloud points across frames.
        values = (torch.as_tensor(chunk).reshape(-1, *field.scale.shape) for chunk in chunks)
        if key == "action" and center_rotvec:
            values = map(rebase_eef_rotvec, values)
        fit = fit_limits if modes[key] == "limits" else fit_mean_std
        scale, offset = fit(values)
        field.scale.copy_(scale)
        field.offset.copy_(offset)
        if source == "action_ee":
            # The 6D rotation is already expressed in a fixed coordinate system.
            field.scale[3:9] = 1
            field.offset[3:9] = 0
    normalizer.validate()


def build_dataset(cfg, *, resume=False):
    encoder = cfg.agent.get("encoder", {})
    if encoder.get("use_tactile") is False:
        cfg.dataset.sensor_modalities = [
            key for key in cfg.dataset.sensor_modalities if key != "finger_tactile_force"
        ]
    dataset = hydra.utils.instantiate(
        cfg.dataset, zarr_path=cfg.zarr_path, action_key=cfg.action_key, horizon=cfg.horizon,
        obs_horizon=cfg.n_obs_steps, n_action_steps=cfg.n_action_steps,
        pc_dim=encoder.get("pc_dim", cfg.dataset.get("pc_dim")), _convert_="all",
    )
    buffer = dataset.episode_store
    action_space = "eef_rotvec" if dataset.action_key == "action_rotvec" else "joint"
    if buffer.attrs["action_space"] != action_space:
        raise ValueError(f"Dataset action_space must be {action_space} for {dataset.action_key}")
    dt = positive_float(buffer.attrs["dt"], "dataset dt")
    dims = {
        key: prod(shape) if key in FIXED_OBSERVATION_SHAPES else shape[-1]
        for key, shape in buffer.frame_shapes.items()
    }
    dims["action"] = dims.pop(dataset.action_key)
    record_dataset(cfg, dataset, resume=resume, normalization_dims=dims)
    if resume:
        validate_control_dt(dt, cfg.control_dt_s)
        return dataset

    widths = [(cfg.agent, "action_dim", "action")]
    if "state_dim" in encoder:
        widths.append((encoder, "state_dim", encoder.state_key))
    for component, setting, field in widths:
        if component[setting] is not None and component[setting] != dims[field]:
            raise ValueError(f"{setting}={component[setting]} does not match dataset {field} width {dims[field]}")
        component[setting] = dims[field]
    with open_dict(cfg):
        cfg.control_dt_s = dt
    return dataset


def record_dataset(cfg, dataset, *, resume, **metadata):
    store = dataset.episode_store
    record_dataset_path(cfg, store)
    split = format_split_summary(store, dataset.train_mask, dataset.val_mask)
    print(f"[Dataset] {Path(store.path).name}: {split}, windows={len(dataset):,}, fields={', '.join(store.data)}")
    episodes = [
        [store.episode_ids[i], int(store.episode_starts[i]), int(store.episode_ends[i])]
        for i in np.flatnonzero(dataset.train_mask)
    ]
    metadata["training_windows"] = {"episodes": episodes, "num_windows": len(dataset)}
    attrs = store.attrs
    if cfg.get("action_key") == "action_rotvec":
        if attrs["observation_timing"] != "before_action":
            raise ValueError("DexJoCo requires observations recorded before the corresponding action")
        metadata["data_processing"] = dexjoco_observation_processing(attrs["data_processing"], dataset.sensor_modalities)
        metadata["train_group"] = "rand_full" if attrs["randomize"] else "rand_obj"
    else:
        processing = attrs.get("data_processing") or {}
        metadata["data_processing"] = {key: processing[key] for key in store.data if key in processing} or None
    if resume:
        for key, value in metadata.items():
            if cfg[key] != value:
                raise ValueError(f"Training dataset changed on resume: {key}")
    else:
        with open_dict(cfg):
            cfg.update(metadata)


def split_sources(store, train_mask, val_mask):
    return {
        "train_episode_ids": sorted(store.source_groups(train_mask)),
        "val_episode_ids": sorted(store.source_groups(val_mask)),
    }


class EpochWindowSampler(Sampler):
    """Recreate an epoch's window order from its seed, starting at any offset."""

    def __init__(self, dataset, *, seed, shuffle):
        self.dataset = dataset
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = self.start = 0

    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = epoch, start

    def __iter__(self):
        size = len(self.dataset)
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(size, generator=generator).numpy()
            indices = map(int, order[self.start:])
        else:
            indices = range(self.start, size)
        if not self.dataset.has_random_augmentation:
            return iter(indices)
        # Augmentation depends on the window and epoch, independent of worker assignment.
        key = np.random.SeedSequence((self.seed, self.epoch)).generate_state(1, dtype=np.uint64).item()
        return ((index, key ^ index) for index in indices)

    def __len__(self):
        return len(self.dataset) - self.start


def build_train_loader(cfg, dataset):
    options = dict(cfg.dataloader)
    if options["num_workers"] == 0:
        options["persistent_workers"] = False
        options.pop("prefetch_factor", None)
    sampler = EpochWindowSampler(dataset, seed=cfg.training.seed, shuffle=options.pop("shuffle"))
    # Creating an iterator draws a worker base seed, even with num_workers=0.
    generator = torch.Generator().manual_seed(cfg.training.seed)
    loader = DataLoader(dataset, sampler=sampler, generator=generator, **options)
    if len(loader) == 0:
        raise ValueError(
            "Training DataLoader is empty; check dataset length, batch_size and drop_last"
        )
    return loader
