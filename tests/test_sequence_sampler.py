from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.datasets.sampler import SequenceSampler
from dexmani_policy.datasets.variants.hand_query_foresight import (
    HandQueryForesightDataset,
)
from dexmani_policy.datasets.variants.tactile import AdapTacDataset
from dexmani_policy.training.data import (
    EpochWindowSampler,
    build_train_loader,
    epoch_batch_groups,
)


def expected_windows(ends, horizon, before, after, mask):
    rows: list[tuple[int, int, int]] = []
    start = 0
    for end, keep in zip(ends, mask):
        if keep:
            rows.extend((w, start, end) for w in range(start - before, end - horizon + after + 1))
        start = end
    return np.asarray(rows, dtype=np.int64).reshape(-1, 3)


@pytest.mark.parametrize("lengths,horizon,before,after,mask", [
    ([1, 4, 2, 8, 1], 4, 0, 0, [True] * 5),  # Zero counts at both ends and in the middle.
    ([3, 1, 5, 7], 5, 4, 3, [False, True, False, True]),
    ([5, 2, 3], 1, 0, 0, [True, False, True]),
    ([1, 2], 4, 0, 1, [True, True]),
    ([4, 6], 2, 1, 1, [False, False]),
    ([], 1, 0, 0, []),
])
def test_windows_and_source_rows(lengths, horizon, before, after, mask):
    ends = np.cumsum(lengths, dtype=np.int32)
    store = Mock(spec=EpisodeStore, episode_ends=ends)
    store.read_rows_by_chunk.side_effect = lambda key, rows, *, columns: rows
    sampler = SequenceSampler(
        store, horizon, before, after, episode_mask=np.asarray(mask, dtype=bool), fields={"frames": None},
    )
    expected = expected_windows(ends, horizon, before, after, mask)
    assert len(sampler) == len(expected)
    indices = np.arange(len(sampler))
    np.testing.assert_array_equal(np.column_stack(sampler.window_info(indices)), expected)

    batch = np.repeat(indices[::-1], 2)[:, None]
    window, start, end = np.moveaxis(expected[batch], -1, 0)
    for actual, reference in zip(sampler.window_info(batch), (window, start, end)):
        assert actual.dtype == np.int64
        np.testing.assert_array_equal(actual, reference)
    samples = sampler.sample_batch(batch.ravel().tolist())
    for item, rows in zip(samples, np.clip(window + np.arange(horizon), start, end - 1), strict=True):
        np.testing.assert_array_equal(item["frames"], rows)

    for invalid in ([-1], [len(sampler)], [0.5]):
        with pytest.raises(IndexError):
            sampler.window_info(invalid)
    assert all(column.shape == (0,) for column in sampler.window_info([]))


def test_keep_window_ranges_relative_to_retained_windows():
    store = Mock(spec=EpisodeStore, episode_ends=np.array([5, 6, 12]))
    sampler = SequenceSampler(store, 2, episode_mask=np.ones(3, dtype=bool), fields={})
    sampler.keep_window_ranges(first=[1, 5, -1], stop=4)
    sampler.keep_window_ranges(first=1, stop=[2, 0, 99])
    np.testing.assert_array_equal(
        np.column_stack(sampler.window_info(range(len(sampler)))),
        [[2, 0, 5], [7, 6, 12], [8, 6, 12], [9, 6, 12]],
    )
    for first, stop in [([0], 1), (0, [[1, 2, 3]])]:
        with pytest.raises(ValueError):
            sampler.keep_window_ranges(first, stop)


@pytest.mark.parametrize("before,after,obs_horizon,future_horizon", [
    (0, 0, 1, 1), (4, 4, 1, 6), (1, 4, 4, 8), (3, 1, 4, 2),
])
def test_variant_window_filters(make_store, before, after, obs_horizon, future_horizon):
    ends = np.cumsum([1, 7, 2, 3, 12, 1])
    field = "finger_tactile_force"
    force = np.ones((ends[-1], 5, 3), dtype=np.float32)
    path = make_store(ends, **{field: force})
    horizon = 5
    options = {
        "sensor_modalities": [field], "horizon": horizon, "obs_horizon": obs_horizon,
        "pad_before": before, "pad_after": after,
    }
    tactile = AdapTacDataset(path, **options)
    foresight = HandQueryForesightDataset(path, future_horizon=future_horizon, foresight_enabled=True, **options)

    rows = expected_windows(ends, horizon, before, after, tactile.train_mask)
    window, start, end = rows.T
    action = window + obs_horizon - 1
    current = np.clip(action, start, end - 1)
    for dataset, valid in [
        (tactile, current + 1 < end),
        (foresight, (action == current) & (current + future_horizon < end)),
    ]:
        actual = np.column_stack(dataset.sampler.window_info(range(len(dataset))))
        np.testing.assert_array_equal(actual, rows[valid])


@pytest.mark.parametrize("size,seed,epoch,start", [(0, 42, 0, 0), (17, 3, 0, 0), (17, 3, 4, 5), (17, 9, 3, 17)])
@pytest.mark.parametrize("shuffle", [True, False])
def test_epoch_window_sampler(size, seed, epoch, start, shuffle):
    sampler = EpochWindowSampler(size, seed=seed, shuffle=shuffle)
    sampler.set_epoch(epoch, start)
    if shuffle:
        generator = torch.Generator().manual_seed(seed + epoch)
        expected = torch.randperm(size, generator=generator)[start:].tolist()
    else:
        expected = list(range(start, size))
    assert len(sampler) == len(expected)
    assert list(sampler) == expected


def test_augmentation_seeds_are_distinct_for_each_window():
    sampler = EpochWindowSampler(4096, seed=7, shuffle=True, seeded_indices=True)
    keys = dict(sampler)
    assert len(set(keys.values())) == len(sampler)
    sampler.set_epoch(0, 500)
    assert all(seed == keys[index] for index, seed in sampler)
    sampler.set_epoch(1, 0)
    assert all(seed != keys[index] for index, seed in sampler)


@pytest.mark.parametrize("foresight_enabled", [True, False])
def test_resumed_loader_reads_expected_frames(make_store, foresight_enabled):
    row_ids = np.arange(13, dtype=np.float32)[:, None]
    dataset = HandQueryForesightDataset(
        make_store([4, 13], action=row_ids, proprio=row_ids), sensor_modalities=["proprio"],
        horizon=5, obs_horizon=2, pad_before=1, pad_after=3, future_horizon=2, foresight_enabled=foresight_enabled,
    )
    cfg = OmegaConf.create({
        "training": {"seed": 42},
        "dataloader": {"batch_size": 2, "num_workers": 0, "shuffle": True},
    })
    loader = build_train_loader(cfg, dataset)
    epoch, groups = epoch_batch_groups(loader, step=4, updates_per_epoch=3, accumulation=2)
    assert epoch == 1 and list(groups) == [2, 1]
    batches = list(loader)

    # Each current action needs two more real frames in its episode.
    valid_actions = np.array([0, 1, 4, 5, 6, 7, 8, 9, 10])
    order = torch.randperm(len(valid_actions), generator=torch.Generator().manual_seed(43))
    current = valid_actions[order[4:].numpy()]
    start = np.where(current < 4, 0, 4)
    end = np.where(current < 4, 4, 13)
    rows = np.clip(current[:, None] + np.arange(-1, 4), start[:, None], end[:, None] - 1)
    np.testing.assert_array_equal(torch.cat([b["action"] for b in batches]), row_ids[rows])
    np.testing.assert_array_equal(torch.cat([b["obs"]["proprio"] for b in batches]), row_ids[rows[:, :2]])
    assert all(("future_obs" in b) == foresight_enabled for b in batches)
    if foresight_enabled:
        np.testing.assert_array_equal(torch.cat([b["future_obs"]["proprio"] for b in batches]), row_ids[current + 2])


def test_sample_keyed_augmentation(make_store):
    from dexmani_policy.datasets.demonstration import DemonstrationDataset
    from dexmani_policy.datasets.transforms import ImageAugmentation
    from dexmani_policy.training.data import close_data_loader

    rng = np.random.default_rng(12)
    path = make_store(
        [10], rgb=rng.integers(256, size=(10, 8, 9, 3), dtype=np.uint8),
        point_cloud=rng.random((10, 8, 6), dtype=np.float32),
        joint_state=rng.random((10, 19), dtype=np.float32),
    )
    dataset = DemonstrationDataset(
        path, sensor_modalities=["rgb", "point_cloud", "joint_state"], obs_horizon=1,
        rgb_random_crop_size=(5, 6), rgb_color_aug=ImageAugmentation(),
        augmentation_cfg={"state": {"noise": {"prob": 1}}, "pc": {
            key: {"prob": 1} for key in ("coord_noise", "dropout", "color")
        }},
    )
    sampler = EpochWindowSampler(len(dataset), seed=4, shuffle=False, seeded_indices=True)
    expected = []
    for epoch in (0, 1):
        sampler.set_epoch(epoch, 0)
        expected.append({i: dataset[i, seed] for i, seed in sampler})
    for key in dataset.sensor_modalities:
        assert not torch.equal(expected[0][0]["obs"][key], expected[1][0]["obs"][key])
    numpy_state, torch_state = np.random.get_state(), torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    for workers, prefetch in ((0, None), (2, 1), (2, 3)):
        cfg = OmegaConf.create({"training": {"seed": 4}, "dataloader": {
            "shuffle": True, "batch_size": 3, "num_workers": workers,
            "persistent_workers": bool(workers), "prefetch_factor": prefetch,
        }})
        loader = build_train_loader(cfg, dataset)
        try:
            for epoch, start in ((0, 0), (1, 2), (0, 4)):
                loader.sampler.set_epoch(epoch, start)
                order = [i for i, _ in loader.sampler]
                batches = list(loader)
                for key in dataset.sensor_modalities:
                    actual = torch.cat([batch["obs"][key] for batch in batches])
                    reference = torch.stack([expected[epoch][i]["obs"][key] for i in order])
                    assert torch.equal(actual, reference)
        finally:
            close_data_loader(loader, None)
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert torch.equal(torch.get_rng_state(), torch_state)
    if cuda_state is not None:
        assert torch.equal(torch.cuda.get_rng_state(), cuda_state)
