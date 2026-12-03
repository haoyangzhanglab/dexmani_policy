import numpy as np
import pytest
import zarr
from omegaconf import OmegaConf

from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.evaluation.rollout import resolve_rollout_options
from dexmani_policy.evaluation.seeds import episode_seeds
from dexmani_policy.training.data import record_training_data


def test_eval_can_switch_group_without_modifying_checkpoint_config():
    env_config = {"_target_": "dexmani_policy.env_runner.dexjoco_runner.DexJoCoRunner", "env_kwargs": None}
    cfg = {
        "env_runner": env_config,
        "action_key": "action_rotvec",
        "agent": {"n_action_steps": 8, "horizon": 16, "n_obs_steps": 2},
        "training_data": {"train_group": "rand_full"},
    }
    options = {"action_steps": None, "skip_intermediate_observations": False, "video": False}
    assert resolve_rollout_options(cfg, **options)[2] == {"randomize": True}
    assert resolve_rollout_options(cfg, randomize=False, **options)[2] == {"randomize": False}
    assert env_config["env_kwargs"] is None


def test_selection_uses_seeds_after_the_official_test_range():
    seed, test, selection = episode_seeds(DexJoCoRunner, "water_plant", None, None, selection_episodes=2)
    assert seed == 1000
    assert test == list(range(1000, 1050))
    assert selection == [1050, 1051]

    with pytest.raises(ValueError, match="episode count"):
        episode_seeds(DexJoCoRunner, "water_plant", None, 50, seeds=[1000])
    with pytest.raises(ValueError, match="Evaluation seed"):
        episode_seeds(DexJoCoRunner, "water_plant", 2**32 - 1, 1, selection_episodes=1)


def test_resume_rejects_different_training_group_at_same_path(tmp_path):
    root = zarr.open_group(str(tmp_path), mode="w")
    root.create_group("data")
    root.create_group("meta").create_dataset("episode_ends", data=[2])
    root.attrs["randomize"] = False
    cfg = OmegaConf.create({"dataset": {}})
    train = np.array([True])
    store = EpisodeStore(tmp_path, keys=[])
    record_training_data(cfg, store, train, ~train, dexjoco=True)
    saved = OmegaConf.to_container(cfg, resolve=True)
    record_training_data(cfg, store, train, ~train, dexjoco=True, saved=saved)
    assert cfg.training_data.train_group == "rand_obj"

    root.attrs["randomize"] = True
    with pytest.raises(ValueError, match="rand_full"):
        record_training_data(cfg, EpisodeStore(tmp_path, keys=[]), train, ~train, dexjoco=True, saved=saved)
