from collections.abc import Iterable, Iterator
from math import isfinite, prod

import hydra
import numpy as np
import torch
from omegaconf import open_dict
from torch.utils.data import DataLoader, Sampler

from dexmani_policy.common.config import (
    FIXED_OBSERVATION_SHAPES,
    POINT_CLOUD_FIELDS,
)
from dexmani_policy.common.normalizer import FieldNormalizer, LinearNormalizer
from dexmani_policy.common.pytorch_util import rebase_eef_rotvec
from dexmani_policy.datasets.demonstration import DemonstrationDataset
from dexmani_policy.env_runner.dexjoco_runner import observation_processing


def record_training_data(cfg, store, train, val, *, dexjoco=False, saved=None):
    layout = {"episode_ends": store.episode_ends.tolist(), "episode_groups": store.episode_groups}
    seeds = store.meta.get("episode_seeds")
    if seeds is not None:
        layout["episode_seeds"] = seeds[...].tolist()
    ranges = store.attrs.get("source_row_ranges")
    if ranges is not None:
        layout["source_row_ranges"] = ranges
    record: dict[str, list | str] = {
        "train_source_episodes": sorted(store.source_groups(train)),
        "val_source_episodes": sorted(store.source_groups(val)),
    }
    if dexjoco:
        record["train_group"] = "rand_full" if store.attrs["randomize"] else "rand_obj"
    if saved is not None:
        if store.path != saved["dataset"]["zarr_path"]:
            raise ValueError(f"Resume Zarr path mismatch: {store.path} vs {saved['dataset']['zarr_path']}")
        if record != saved["training_data"]:
            raise ValueError(f"Resume training data mismatch: dataset={record}, checkpoint={saved['training_data']}")
        if layout != saved["episode_layout"]:
            raise ValueError(f"Resume episode layout mismatch for {store.path}")
        return
    with open_dict(cfg):
        cfg.zarr_path = cfg.dataset.zarr_path = store.path
        cfg.training_data = record
        cfg.episode_layout = layout


def fit_observation_normalizer(
    dataset, normalizer: LinearNormalizer, modes, *, fields=None, initial_state=None, inherited_fields=(),
) -> None:
    """Validate selected fields and fit observation affines that were not inherited."""
    if initial_state is not None:
        inherited = LinearNormalizer()
        for key in inherited_fields:
            inherited.fields[key] = normalizer[key]
        inherited.load_state_dict(initial_state, strict=True)
        inherited.validate()
    if fields is None:
        fields = dataset.sensor_modalities
    for key in fields:
        chunks = dataset.iter_normalization_data(key)
        if key in normalizer.fields and key not in inherited_fields:
            normalizer.fit_field(key, chunks, mode=modes[key])
        else:
            for _ in chunks:
                pass


def fit_action_normalizer(
    dataset, normalizer: LinearNormalizer, *, hand_affine=None, encode_hand=None, center_rotvec=False,
) -> None:
    chunks = dataset.iter_normalization_data("action")
    if hand_affine is None:
        if center_rotvec:
            chunks = (rebase_eef_rotvec(torch.as_tensor(values)) for values in chunks)
        normalizer.fit_field("action", chunks)
    else:
        # The hand representation must retain the coordinate system of its prior.
        arm_dim = normalizer["action"].scale.numel() - hand_affine["scale"].numel()
        hand = FieldNormalizer(hand_affine["scale"], hand_affine["offset"])

        def fit_values():
            for chunk in chunks:
                values = torch.as_tensor(chunk)
                arm = values[..., :arm_dim]
                if encode_hand is None:
                    yield arm
                else:
                    latent = encode_hand(hand.normalize(values[..., arm_dim:]))
                    yield torch.cat((arm, latent), dim=-1)

        normalizer.fit_field("action", fit_values())
        fitted = normalizer["action"]
        if encode_hand is not None:
            normalizer.fields["hand_latent"] = FieldNormalizer(fitted.scale[arm_dim:], fitted.offset[arm_dim:])
        normalizer.fields["action"] = FieldNormalizer(
            torch.cat((fitted.scale[:arm_dim], hand.scale)),
            torch.cat((fitted.offset[:arm_dim], hand.offset)),
        )
    field = normalizer["action"]
    if dataset.action_key == "action_ee":
        field.scale[3:9] = 1
        field.offset[3:9] = 0


def build_dataset(cfg):
    dataset = hydra.utils.instantiate(cfg.dataset, _convert_="all")
    buffer = dataset.episode_store
    if buffer.attrs["task_name"] != cfg.task_name:
        raise ValueError(
            f"Dataset task mismatch: dataset={buffer.attrs['task_name']}, config={cfg.task_name}"
        )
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
    dims["action"] = dataset.action_dim
    width_fields = {"action_dim": "action"}
    if "state_dim" in cfg.agent:
        width_fields["state_dim"] = cfg.agent.get("state_key", "joint_state")
    for setting, field in width_fields.items():
        if cfg.agent[setting] is None:
            cfg.agent[setting] = dims[field]
        elif cfg.agent[setting] != dims[field]:
            raise ValueError(f"agent.{setting}={cfg.agent[setting]} does not match dataset {field} width {dims[field]}")
    print(f"[Dataset] {dataset.training_summary()}")
    return dataset, {"field_dims": dims, "control_dt_s": dt}


def close_data_loader(loader, iterator):
    # Persistent workers survive early exits until their iterator is shut down.
    iterator = loader._iterator if iterator is None else iterator
    loader._iterator = None
    if iterator is not None and loader.num_workers > 0:
        iterator._shutdown_workers()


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


def record_data_processing(cfg, dataset, *, dexjoco=False):
    """记录实际读取字段的处理参数。"""
    if dexjoco:
        metadata = observation_processing(dataset.episode_store.attrs["data_processing"], dataset.sensor_modalities)
    else:
        processing = dataset.episode_store.attrs.get("data_processing") or {}
        fields = dataset.episode_store.keys()
        metadata = {key: value for key, value in processing.items() if key in fields}
    with open_dict(cfg):
        cfg.data_processing = metadata or None
