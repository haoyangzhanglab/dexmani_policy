from collections.abc import Iterable, Iterator, Mapping
from math import isfinite, prod

import hydra
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from dexmani_policy.common.config import (
    FIXED_OBSERVATION_SHAPES,
    POINT_CLOUD_FIELDS,
    dexjoco_observation_processing,
)
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.pytorch_util import rebase_eef_rotvec
from dexmani_policy.datasets.demonstration import DemonstrationDataset
from dexmani_policy.datasets.variants.hand_query_foresight import (
    HandQueryForesightDataset,
)


def record_dataset_path(cfg, store):
    if store.attrs["task_name"] != cfg.task_name:
        raise ValueError(f"Dataset task mismatch: dataset={store.attrs['task_name']}, config={cfg.task_name}")
    cfg.zarr_path = store.path


def fit_observation_normalizer(
    dataset, normalizer: LinearNormalizer, modes, *,
    inherited_affines: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
) -> None:
    """Load inherited affines and fit the remaining non-identity observations."""
    affines = inherited_affines or {}
    for key, state in affines.items():
        field = normalizer[key]
        field.load_state_dict(state, strict=True)
        field.validate(key)
    for key in dataset.sensor_modalities:
        if key in normalizer.fields and key not in affines:
            normalizer.fit_field(key, dataset.iter_normalization_data(key), mode=modes[key])


def fit_action_normalizer(dataset, normalizer: LinearNormalizer, *, center_rotvec: bool = False) -> None:
    chunks = dataset.iter_normalization_data("action")
    if center_rotvec:
        chunks = (rebase_eef_rotvec(torch.as_tensor(values)) for values in chunks)
    normalizer.fit_field("action", chunks)
    if dataset.action_key == "action_ee":
        field = normalizer["action"]
        field.scale[3:9] = 1
        field.offset[3:9] = 0


def build_dataset(cfg):
    sampling = {}
    encoder = cfg.agent.get("encoder", {})
    if "pc_dim" in encoder:
        sampling["pc_dim"] = encoder.pc_dim
    foresight = cfg.agent.get("foresight", {})
    if issubclass(hydra.utils.get_class(cfg.dataset._target_), HandQueryForesightDataset):
        future_fields = []
        if foresight.get("enabled"):
            if foresight.get("loss_weight", 0) > 0:
                future_fields = list(cfg.dataset.sensor_modalities)
            else:
                future_fields = ["finger_tactile_force"]
        sampling.update(n_action_steps=cfg.n_action_steps, future_fields=future_fields)
    elif foresight.get("enabled"):
        raise ValueError("Foresight supervision requires HandQueryForesightDataset")
    dataset = hydra.utils.instantiate(
        cfg.dataset, zarr_path=cfg.zarr_path, action_key=cfg.action_key, horizon=cfg.horizon,
        obs_horizon=cfg.n_obs_steps, pad_before=cfg.n_obs_steps - 1,
        pad_after=cfg.n_action_steps - 1, _convert_="all", **sampling,
    )
    buffer = dataset.episode_store
    action_space = "eef_rotvec" if dataset.action_key == "action_rotvec" else "joint"
    if buffer.attrs["action_space"] != action_space:
        raise ValueError(f"Dataset action_space must be {action_space} for {dataset.action_key}")
    dt = float(buffer.attrs["dt"])
    if not isfinite(dt) or dt <= 0:
        raise ValueError(f"Invalid dataset dt: {dt}")
    dims = {}
    for key in dataset.sensor_modalities:
        if key in FIXED_OBSERVATION_SHAPES:
            dims[key] = prod(FIXED_OBSERVATION_SHAPES[key])
        elif key in POINT_CLOUD_FIELDS and dataset.pc_dim is not None:
            dims[key] = dataset.pc_dim
        else:
            dims[key] = buffer[key].shape[-1]
    dims["action"] = buffer[dataset.action_key].shape[-1]
    widths = [(cfg.agent, "action_dim", "action")]
    if "state_dim" in encoder:
        widths.append((encoder, "state_dim", encoder.get("state_key", "joint_state")))
    for component, setting, field in widths:
        if component[setting] is not None and component[setting] != dims[field]:
            raise ValueError(f"{setting}={component[setting]} does not match dataset {field} width {dims[field]}")
        component[setting] = dims[field]
    print(f"[Dataset] {dataset.training_summary()}")
    return dataset, dims, dt


def training_windows(dataset):
    store = dataset.episode_store
    sources = store.episode_groups
    if store.attrs.get("format") != "dexmani.real.canonical" and "episode_seeds" in store.meta:
        sources = store.meta["episode_seeds"][:].tolist()
    starts = dataset.sampler.episode_starts
    episodes = [
        [sources[i], int(starts[i]), int(store.episode_ends[i])]
        for i in np.flatnonzero(dataset.train_mask)
    ]
    return {"episodes": episodes, "num_windows": len(dataset)}


class EpochWindowSampler(Sampler[int | tuple[int, int]]):
    def __init__(self, size, *, seed, shuffle, seeded_indices=False):
        self.size = size
        self.seed = seed
        self.seeded_indices = seeded_indices
        self.shuffle = shuffle
        self.epoch = self.start = 0

    def set_epoch(self, epoch, start):
        self.epoch, self.start = epoch, start

    def __iter__(self) -> Iterator[int | tuple[int, int]]:
        indices: Iterable[int]
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(self.size, generator=generator)
            # Iterating the tensor directly would eagerly unbind it into scalar tensors.
            indices = map(int, order[self.start:].numpy())
        else:
            indices = range(self.start, self.size)
        if not self.seeded_indices:
            return iter(indices)
        # XOR with the epoch key gives every window in this epoch a distinct seed.
        epoch_key = np.random.SeedSequence((self.seed, self.epoch)).generate_state(1, dtype=np.uint64)
        mask = int(epoch_key[0])
        return ((index, mask ^ index) for index in indices)

    def __len__(self):
        return self.size - self.start


def build_train_loader(cfg, dataset):
    options = dict(cfg.dataloader)
    if options["num_workers"] == 0:
        options["persistent_workers"] = False
        options.pop("prefetch_factor", None)
    sampler = EpochWindowSampler(
        len(dataset), seed=cfg.training.seed, shuffle=options.pop("shuffle", False),
        seeded_indices=isinstance(dataset, DemonstrationDataset) and dataset.has_random_augmentation,
    )
    # Creating an iterator draws a worker base seed, even with num_workers=0.
    options.setdefault("generator", torch.Generator().manual_seed(cfg.training.seed))
    loader = DataLoader(dataset, sampler=sampler, **options)
    if len(loader) == 0:
        raise ValueError(
            "Training DataLoader is empty; check dataset length, batch_size and drop_last"
        )
    return loader


def epoch_batch_groups(loader, step, updates_per_epoch, accumulation):
    epoch, update = divmod(step, updates_per_epoch)
    loader.sampler.set_epoch(epoch, update * accumulation * loader.batch_size)
    remaining = len(loader)
    return epoch, (min(accumulation, remaining - i) for i in range(0, remaining, accumulation))


def dataset_observation_processing(dataset, *, dexjoco=False):
    attrs = dataset.episode_store.attrs
    if dexjoco:
        if attrs["observation_timing"] != "before_action":
            raise ValueError("DexJoCo requires observations recorded before the corresponding action")
        return dexjoco_observation_processing(attrs["data_processing"], dataset.sensor_modalities)
    processing = attrs.get("data_processing") or {}
    return {key: processing[key] for key in dataset.consumed_fields if key in processing} or None
