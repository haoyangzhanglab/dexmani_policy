import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import zarr
from torch import nn

from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.agents.policies.dp3 import DP3
from dexmani_policy.common.config import (
    FIXED_OBSERVATION_SHAPES,
    POINT_CLOUD_FIELDS,
    InvalidObservationError,
    validate_point_cloud,
)
from dexmani_policy.common.normalizer import (
    LinearNormalizer,
    normalization_feature_shapes,
)
from dexmani_policy.datasets.demonstration import DemonstrationDataset
from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.datasets.preprocess.contact_map import generate
from dexmani_policy.datasets.pretrain.afro import AFROPretrainDataset
from dexmani_policy.datasets.pretrain.cordvip import CordViPPretrainDataset
from dexmani_policy.datasets.variants.hand_query_foresight import (
    HandQueryForesightDataset,
)
from dexmani_policy.deployment import PolicyRuntime
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.evaluation.artifact import DEXJOCO_RNG_NAMES, load_artifact
from dexmani_policy.training.data import fit_observation_normalizer


@pytest.mark.parametrize("field", sorted(POINT_CLOUD_FIELDS))
@pytest.mark.parametrize("convert", [np.asarray, torch.as_tensor])
def test_frame_contract(field, convert):
    points = np.array([[0, 0, 0, 1, 0, 0], [0.1, 0, -0.5, 0, 1, 0]], dtype=np.float32)
    clouds = np.tile(points[[0, 1, 1]], (2, 3, 1, 1))
    validate_point_cloud(field, convert(clouds))
    frame = clouds[1, 2]
    frame[:, :3] = 0
    frame[:, 3:] = 1
    with pytest.raises(InvalidObservationError, match=rf"{field}.*all XYZ.*1, 2"):
        validate_point_cloud(field, convert(clouds))
    frame[:, 1] = 1
    for channel, bad in [(0, np.inf), (3, np.nan), (5, -np.inf)]:
        frame[2, channel] = bad
        with pytest.raises(InvalidObservationError, match=rf"{field}.*nonfinite.*1, 2"):
            validate_point_cloud(field, convert(clouds))
        frame[2, channel] = 0
    for shape in [(0, 6), (5, 2), (4,)]:
        with pytest.raises(InvalidObservationError, match=field):
            validate_point_cloud(field, convert(np.ones(shape)))


@pytest.mark.parametrize("field", sorted(POINT_CLOUD_FIELDS))
def test_dataset_rejects_zero_xyz_in_training_split(make_store, field):
    clouds = np.ones((8, 4, 6), dtype=np.float32)
    clouds[5, :, :3] = 0
    path = make_store([4, 8], **{field: clouds})
    with pytest.raises(InvalidObservationError, match=rf"{field}.*all XYZ.*{path}.*episode=1.*row=5.*rows=\[3,6\)"):
        DemonstrationDataset(path, sensor_modalities=[field], obs_horizon=2, horizon=2, pc_dim=3).validate_training_data()


def test_pretraining_and_foresight_target_rows(make_store):
    clouds = np.ones((8, 4, 6), dtype=np.float32)
    clouds[..., 5] = np.nan  # Neither dataset consumes this channel.
    clouds[4, 1, 2] = np.inf
    path = make_store([8], point_cloud=clouds)
    expected = r"nonfinite.*point=1, channel=2.*episode=0.*row=4.*rows=\[3,6\)"
    with pytest.raises(InvalidObservationError, match=expected):
        AFROPretrainDataset(path, frame_stride=2, horizon=5, pad_after=0).validate_training_data()
    with pytest.raises(InvalidObservationError, match=expected):
        HandQueryForesightDataset(
            path, sensor_modalities=["point_cloud"], obs_horizon=2, horizon=3, future_horizon=3,
            foresight_enabled=True, pc_dim=3,
        ).validate_training_data()


@pytest.mark.parametrize("field", ["eef_pose", "fingertip_xyz", "camera_intrinsic", "camera_extrinsic",
                                   "finger_tactile_force", "taxel_tactile_force"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_identity_observation(make_store, field, bad):
    values = np.ones((7, *FIXED_OBSERVATION_SHAPES[field]), dtype=np.float32)
    values[4].flat[-1] = bad
    channel = tuple(n - 1 for n in values.shape[1:])
    path = make_store([3, 7], **{field: values})
    with pytest.raises(InvalidObservationError) as exc:
        DemonstrationDataset(path, sensor_modalities=[field], obs_horizon=1).validate_training_data()
    for detail in (f"field={field}", "episode=1", "rows=[3,6)", "row=4", f"channel={channel}"):
        assert detail in str(exc.value)


@pytest.mark.parametrize("mode", ["identity", "limits", "mean_std"])
def test_chunked_preflight_and_padded_samples(make_store, monkeypatch, mode):
    clouds = np.ones((7, 2, 6), dtype=np.float32) * np.arange(1, 8, dtype=np.float32)[:, None, None]
    clouds[..., 5] = np.nan  # XYZ-only training.
    force = np.ones((7, 5, 3), dtype=np.float32)
    rgb = np.ones((7, 2, 2, 3), dtype=np.uint8)
    path = make_store([3, 7], point_cloud=clouds, finger_tactile_force=force, rgb=rgb)
    reads = []
    getitem = zarr.Array.__getitem__

    def record(array, selection):
        if array.path.startswith("data/"):
            rows = selection[0] if isinstance(selection, tuple) else selection
            reads.append((array.basename, rows))
        return getitem(array, selection)

    monkeypatch.setattr(zarr.Array, "__getitem__", record)
    with patch.object(
        EpisodeStore, "validate_chunk", autospec=True, side_effect=EpisodeStore.validate_chunk,
    ) as validate:
        dataset = DemonstrationDataset(
            path, sensor_modalities=["point_cloud", "finger_tactile_force", "rgb"], pc_dim=3,
            horizon=3, obs_horizon=3, pad_before=1, pad_after=1,
        )
        assert reads == []
        modes = {"point_cloud": mode}
        normalizer = LinearNormalizer(normalization_feature_shapes({"point_cloud": 3}, modes))
        fit_observation_normalizer(dataset, normalizer, modes)
        assert reads == [(key, rows) for key in ("point_cloud", "finger_tactile_force")
                         for rows in (slice(0, 3), slice(3, 6), slice(6, 7))]
        for index, rows in [(0, [0, 0, 1]), (2, [1, 2, 2]), (3, [3, 3, 4]), (6, [5, 6, 6])]:
            np.testing.assert_array_equal(dataset[index]["obs"]["point_cloud"], clouds[rows, :, :3])
        assert [(call.args[1], call.args[2]) for call in validate.call_args_list] == [
            (key, start) for key in ("point_cloud", "finger_tactile_force") for start in (0, 3, 6)
        ]


def test_dropout_preserves_the_last_geometric_point(make_store):
    clouds = np.zeros((2, 4, 3), dtype=np.float32)
    clouds[:, 1, 0] = 1
    dataset = DemonstrationDataset(
        make_store([2], point_cloud=clouds), sensor_modalities=["point_cloud"], obs_horizon=1,
        augmentation_cfg={"pc": {"dropout": {"prob": 1, "max_dropout_ratio": 1}}},
    )
    rng = np.random.get_state()
    try:
        np.random.seed(0)
        for _ in range(12):
            assert dataset[0]["obs"]["point_cloud"].any()
    finally:
        np.random.set_state(rng)


@pytest.mark.parametrize("invalid_field", ["hand_pointcloud", "object_pointcloud"])
def test_contact_labels_reject_invalid_geometry(make_store, tmp_path, invalid_field):
    fields = {key: np.ones((4, 5, 3), dtype="f4") for key in ("hand_pointcloud", "object_pointcloud")}
    fields[invalid_field][2] = 0
    path = make_store([2, 4], joint_state=np.ones((4, 19), dtype="f4"), **fields)
    output = tmp_path / "contacts.zarr"
    with pytest.raises(InvalidObservationError, match=rf"{invalid_field}.*{path}.*episode=1.*row=2"):
        generate(path, output)
    assert not output.exists()


def test_integer_cloud_is_consumed_as_fp32(make_store):
    clouds = np.ones((2, 8, 3), dtype=np.int16)
    dataset = DemonstrationDataset(
        make_store([2], point_cloud=clouds), sensor_modalities=["point_cloud"], obs_horizon=1,
        augmentation_cfg={"pc": {"coord_noise": {"prob": 1, "noise_std": 0.1}}},
    )
    sample = dataset[0]["obs"]["point_cloud"]
    assert sample.dtype == torch.float32 and (sample != 1).any()
    assert next(dataset.iter_normalization_data("point_cloud")).dtype == np.float32


@pytest.mark.parametrize("field", sorted(POINT_CLOUD_FIELDS))
def test_online_policy_and_deployment(field):
    policy = Policy(nn.Linear(3, 2), nn.Identity(), 2, 2, 1, 1)
    policy.configure_normalizer({field: 3}, {})
    info = SimpleNamespace(n_obs_steps=2, rgb_preprocessing={}, inference_steps=2)
    runtime = PolicyRuntime(policy, info, seed=1)
    clouds = np.ones((2, 4, 6), dtype=np.float32)
    for value in (0.0, np.nan, np.inf):
        clouds[1, :, :3] = value
        with pytest.raises(InvalidObservationError, match=field):
            runtime.predict({field: clouds})
        with pytest.raises(InvalidObservationError, match=field):
            policy.predict_action({field: torch.from_numpy(clouds[..., :3])[None]})
    with pytest.raises(InvalidObservationError, match=field):
        policy.predict_action({field: torch.ones(2, 2, 3)})
    with pytest.raises(InvalidObservationError, match="nonfinite"):
        policy.predict_action({field: torch.full((1, 2, 4, 3), 1e100, dtype=torch.float64)})


def test_rollout_records_invalid_episode_and_continues(monkeypatch, tmp_path):
    class SensorEnv:
        dt = 0.1

        def __init__(self):
            self.index = 0
            self.unwrapped = SimpleNamespace(**{k: np.random.RandomState(0) for k in DEXJOCO_RNG_NAMES})

        def reset(self):
            self.index += 1
            self.action_cnt = 0
            obs = {"point_cloud": np.ones((4, 3), dtype="f4"), "joint_state": np.ones(19, dtype="f4")}
            if self.index == 1:
                obs["point_cloud"][:] = 0
            elif self.index == 2:
                del obs["point_cloud"]
            elif self.index == 3:
                obs["joint_state"][0] = np.nan
            return obs, {"initial_state": {"index": self.index}}

        def step(self, action):
            self.action_cnt += 1
            if self.index == 4:
                # A changed point count cannot be stacked with the previous frame.
                return {"point_cloud": np.ones((2, 3)), "joint_state": np.ones(19)}, 0, False, False, {"success_condition": False}
            assert np.isfinite(action).all()
            return {}, 0, True, False, {"success": True, "success_condition": True}

        def close(self):
            pass

    policy = DP3(
        horizon=4, n_obs_steps=2, n_action_steps=1, action_dim=19, encoder_type="dp3", pc_dim=3,
        pc_out_dim=8, state_dim=19, state_key="joint_state", num_points=4, state_out_dim=4,
        diffusion_step_embed_dim=8, down_dims=(8,), n_groups=2, num_inference_steps=2,
    ).eval()
    policy.configure_normalizer({"point_cloud": 3, "joint_state": 19, "action": 19}, {"action": (19,)})
    runner = DexJoCoRunner("test", agent=policy, inference_steps=2, action_steps=1, rgb_preprocessing={},
                          control_dt_s=0.1, data_processing={})
    monkeypatch.setitem(sys.modules, "dexjoco.policy_env", SimpleNamespace(DexJoCoEnv=lambda *args, **kwargs: SensorEnv()))
    monkeypatch.setattr(runner, "_validate_env", lambda env: None)
    runner.benchmark = {"simulator_revision": "test"}
    episodes = list(runner.run(eval_dir=tmp_path, eval_seed=0, episodes_per_seed=5))
    for ep in episodes:
        actions, meta = load_artifact(tmp_path / ep["replay_artifact"])
        assert len(actions) == meta["steps"] == ep["total_steps"]
        assert meta["success"] == ep["success"]
    assert [ep["episode_index"] for ep in episodes] == list(range(5))
    assert [ep["total_steps"] for ep in episodes] == [0, 0, 0, 1, 1]
    assert [ep["success"] for ep in episodes] == [False, False, False, False, True]
    for episode, reason in zip(episodes, ["all XYZ are zero", "Missing", "Nonfinite", "rectangular"]):
        assert reason in episode["failure_reason"]
        assert "task_info" not in episode
    assert "failure_reason" not in episodes[-1]


@pytest.mark.parametrize("resume", [False, True])
def test_pretraining_split_scans(make_store, resume):
    clouds = np.ones((8, 3, 3), dtype="f4")
    path = make_store([3, 8], point_cloud=clouds)
    options = {"horizon": 2, "frame_stride": 1, "pad_after": 0, "val_episodes": 1}
    with patch.object(EpisodeStore, "read_chunk", autospec=True, side_effect=EpisodeStore.read_chunk) as reads:
        dataset = AFROPretrainDataset(path, **options)
        val_rows = np.repeat(dataset.val_mask, [3, 5])

        def scanned_rows():
            return [row for call in reads.call_args_list for row in range(*call.args[2:4])]

        assert scanned_rows() == np.flatnonzero(val_rows).tolist()
        reads.reset_mock()
        if resume:
            dataset.validate_training_data()
        else:
            fit_observation_normalizer(dataset, LinearNormalizer({"point_cloud": (3,)}), {"point_cloud": "limits"})
        assert scanned_rows() == np.flatnonzero(~val_rows).tolist()

    row = np.flatnonzero(val_rows)[0]
    zarr.open_group(str(path), mode="a")["data/point_cloud"][row] = 0
    with pytest.raises(InvalidObservationError, match=f"row={row}"):
        AFROPretrainDataset(path, **options)


def test_inherited_field_validated_and_preserved(make_store):
    path = make_store([4], point_cloud=np.ones((4, 3, 3), dtype="f4"))
    dataset = DemonstrationDataset(path, sensor_modalities=["point_cloud"], obs_horizon=1)
    prior = LinearNormalizer({"point_cloud": (3,)})
    prior["point_cloud"].offset.fill_(7)
    target = LinearNormalizer({"point_cloud": (3,)})
    with patch.object(dataset.episode_store, "read_chunk", wraps=dataset.episode_store.read_chunk) as reads:
        fit_observation_normalizer(dataset, target, {}, initial_state=prior.state_dict(),
                                   inherited_fields=("point_cloud",))
    assert [c.args for c in reads.call_args_list] == [("point_cloud", 0, 3), ("point_cloud", 3, 4)]
    assert torch.equal(target["point_cloud"].offset, prior["point_cloud"].offset)


@pytest.mark.parametrize("split", ["train_fit", "train_resume", "val"])
def test_cordvip_checks_enabled_contact_target(make_store, split):
    points = np.ones((6, 4, 3), dtype="f4")
    path = make_store([3, 6], hand_pointcloud=points, object_pointcloud=points,
                      joint_state=np.ones((6, 19), dtype="f4"), contact_map=points[..., 0])
    options = {"obs_horizon": 1, "val_episodes": 1}
    dataset = CordViPPretrainDataset(path, contact_loss_weight=1, **options)
    mask = dataset.val_mask if split == "val" else dataset.train_mask
    row = np.flatnonzero(np.repeat(mask, 3))[1]
    zarr.open_group(str(path), mode="a")["data/contact_map"][row, 2] = np.nan
    with pytest.raises(InvalidObservationError, match=rf"field=contact_map,.*row={row},.*channel=\(2,\)"):
        if split == "val":
            CordViPPretrainDataset(path, contact_loss_weight=1, **options)
        elif split == "train_resume":
            dataset.validate_training_data()
        else:
            fit_observation_normalizer(dataset, LinearNormalizer(), {}, fields=dataset.consumed_fields)

    disabled = CordViPPretrainDataset(path, contact_loss_weight=0, **options)
    assert "contact_map" not in disabled.consumed_fields
    disabled.validate_training_data()
