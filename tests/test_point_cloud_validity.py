from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.agents.policies.dp3 import DP3
from dexmani_policy.common.config import (
    POINT_CLOUD_FIELDS,
    InvalidObservationError,
    validate_point_cloud,
)
from dexmani_policy.common.normalizer import (
    LinearNormalizer,
    normalization_feature_shapes,
)
from dexmani_policy.datasets.demonstration import DemonstrationDataset
from dexmani_policy.datasets.preprocess.contact_map import generate
from dexmani_policy.datasets.pretrain.afro import AFROPretrainDataset
from dexmani_policy.datasets.variants.hand_query_foresight import (
    HandQueryForesightDataset,
)
from dexmani_policy.deployment import PolicyRuntime
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.training.data import fit_observation_normalizer


@pytest.mark.parametrize("field", sorted(POINT_CLOUD_FIELDS))
@pytest.mark.parametrize("convert", [np.asarray, torch.as_tensor])
def test_frame_contract(field, convert):
    clouds = np.zeros((2, 3, 5, 6), dtype=np.float32)
    clouds[:, :, 1, 2] = -0.5  # Includes individual origins and a padded tail.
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
@pytest.mark.parametrize("mode", ["identity", "limits", "mean_std"])
def test_dataset_and_normalizer_boundaries(make_store, field, mode):
    clouds = np.ones((8, 4, 6), dtype=np.float32)
    clouds[5, :, :3] = 0
    path = make_store([4, 8], **{field: clouds})
    dataset = DemonstrationDataset(
        path, sensor_modalities=[field], obs_horizon=2, horizon=2, pc_dim=3,
        augmentation_cfg={"pc": {"coord_noise": {"prob": 1, "noise_std": 0.1}}},
    )
    normalizer = LinearNormalizer(normalization_feature_shapes({field: 3}, {field: mode}))
    expected = rf"{field}.*{path}.*episode=1.*row=5"
    if mode == "identity":
        fit_observation_normalizer(dataset, normalizer, {field: mode})
    else:
        with pytest.raises(InvalidObservationError, match=expected):
            fit_observation_normalizer(dataset, normalizer, {field: mode})
    assert dataset[0]["obs"][field].shape == (2, 4, 3)
    with pytest.raises(InvalidObservationError, match=expected + r".*sample=3.*frame=1"):
        dataset.__getitems__([0, 3])


def test_pretraining_and_foresight_target_rows(make_store):
    clouds = np.ones((8, 4, 6), dtype=np.float32)
    clouds[..., 5] = np.nan  # Neither dataset consumes this channel.
    clouds[4, 1, 2] = np.inf
    path = make_store([8], point_cloud=clouds)
    pretrain = AFROPretrainDataset(path, frame_stride=2, horizon=5, pad_after=0)
    future = HandQueryForesightDataset(
        path, sensor_modalities=["point_cloud"], obs_horizon=2, horizon=3, future_horizon=3,
        foresight_enabled=True, pc_dim=3,
    )
    for dataset in (pretrain, future):
        with pytest.raises(InvalidObservationError, match=r"nonfinite.*episode=0.*row=4.*sample=0"):
            dataset[0]
        assert dataset[1]["obs"]["point_cloud"].isfinite().all()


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


def test_rollout_records_invalid_episode_and_continues(monkeypatch):
    class SensorEnv:
        def reset(self, *, seed):
            self.seed, self.action_cnt = seed, 0
            obs = {"point_cloud": np.ones((4, 3), dtype="f4"), "joint_state": np.ones(19, dtype="f4")}
            if seed == 1:
                obs["point_cloud"][:] = 0
            elif seed == 2:
                del obs["point_cloud"]
            elif seed == 3:
                obs["joint_state"][0] = np.nan
            return obs, {}

        def step(self, action):
            self.action_cnt += 1
            if self.seed == 4:
                # A changed point count cannot be stacked with the previous frame.
                return {"point_cloud": np.ones((2, 3)), "joint_state": np.ones(19)}, 0, False, False, {"success_condition": False}
            assert np.isfinite(action).all()
            return {}, 0, True, False, {"success": True, "success_condition": True}

        def close(self):
            pass

    runner = DexJoCoRunner("test", 2, ["point_cloud", "joint_state"], {}, 0.1, data_processing={})
    monkeypatch.setattr(runner, "make_env", lambda **kwargs: SensorEnv())
    policy = DP3(
        horizon=4, n_obs_steps=2, n_action_steps=1, action_dim=19, encoder_type="dp3", pc_dim=3,
        pc_out_dim=8, state_dim=19, state_key="joint_state", num_points=4, state_out_dim=4,
        diffusion_step_embed_dim=8, down_dims=(8,), n_groups=2, num_inference_steps=2,
    ).eval()
    policy.configure_normalizer({"point_cloud": 3, "joint_state": 19, "action": 19}, {"action": (19,)})
    seeds = [1, 2, 3, 4, 5]
    episodes = list(runner.run(policy, seeds=seeds, inference_steps=2, action_steps=1))
    assert [ep["seed"] for ep in episodes] == seeds
    assert [ep["total_steps"] for ep in episodes] == [0, 0, 0, 1, 1]
    assert [ep["success"] for ep in episodes] == [False, False, False, False, True]
    for episode, reason in zip(episodes, ["all XYZ are zero", "Missing", "Nonfinite", "rectangular"]):
        assert reason in episode["failure_reason"]
    assert "failure_reason" not in episodes[-1]
