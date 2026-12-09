import json
import random
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import imageio.v3 as iio
import numpy as np
import pytest
import torch

from dexmani_policy import evaluate
from dexmani_policy.common.checkpoint import Checkpoint, save_checkpoint
from dexmani_policy.env_runner import sim_runner
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.env_runner.sim_runner import SimRunner
from dexmani_policy.evaluation import rollout
from dexmani_policy.evaluation.artifact import load_artifact
from dexmani_policy.evaluation.metrics import summarize_episodes, summarize_seed_results
from dexmani_policy.evaluation.seeds import group_episode_seeds


def save_run(run_dir, *, dexjoco_task=None, train_group="rand_obj", env_kwargs=None, step=7, ema=True, latest=True):
    runner = DexJoCoRunner if dexjoco_task else SimRunner
    arms = 2 if dexjoco_task and dexjoco_task.startswith("bimanual_") else 1
    dims = {"proprio": 23 * arms, "action": 22 * arms} if dexjoco_task else {"joint_state": 19, "action": 19}
    cfg: dict[str, Any] = {
        "agent": {"_target_": "dexmani_policy.agents.policies.base.Policy", "horizon": 8,
                  "n_obs_steps": 2, "n_action_steps": 4},
        "env_runner": {"_target_": f"{runner.__module__}.{runner.__name__}",
                       "task_name": dexjoco_task or "multi_grasp",
                       "env_kwargs": env_kwargs if dexjoco_task else {"observation_keys": ["unused"]}},
        "action_key": "action_rotvec" if dexjoco_task else "action", "control_dt_s": 0.05,
        "eval": {"inference_steps": 8, "use_ema": False}, "training_data": {"train_group": train_group},
        "data_processing": {key: {} for key in dims if key != "action"}, "normalization_dims": dims,
    }
    return save_checkpoint(
        run_dir / "checkpoints" / f"step_{step:08d}.pt",
        Checkpoint(step, {"raw": step}, {}, {}, cfg, ema_model_state={"ema": step} if ema else None),
        update_latest=latest,
    )


@pytest.fixture
def restore(monkeypatch):
    def restore_model(cfg, state, device):
        return SimpleNamespace(
            normalization_dims=cfg["normalization_dims"], inference_metadata={}, n_obs_steps=2, n_action_steps=4,
            future_steps=7, parameters=torch.nn.Linear(1, 1).parameters,
        )

    restore = Mock(side_effect=restore_model)
    monkeypatch.setattr(rollout, "restore_policy", restore)
    return restore


def test_default_cli_runs_latest_ema_on_three_disjoint_groups(tmp_path, monkeypatch, restore):
    checkpoint = save_run(tmp_path)
    other_checkpoint = save_run(tmp_path, step=99, latest=False)
    load = Mock(wraps=rollout.load_checkpoint)
    monkeypatch.setattr(rollout, "load_checkpoint", load)
    resets = []
    closed: list[int] = []

    class Rejected(Exception):
        pass

    class Env:
        dt = 0.05

        def __init__(self, *, record_video, render_mode, observation_keys):
            assert (record_video, render_mode, observation_keys) == (False, "rgb_array", ("joint_state",))
            self.count = 0

        def reset(self, *, seed):
            if self.count == 1 and not closed:
                raise Rejected("scene must be rebuilt")
            resets.append(seed)
            self.scene_info = {"reset_replay": {"seed": np.int64(seed)}, "physics": {"mass_scale": 1.1}}
            self.count += 1
            self.action_cnt = 0
            return {"joint_state": np.array([seed])}, {}

        def step(self, action):
            self.action_cnt += 1
            done = self.action_cnt == 2
            info = {"success": done, "success_condition": True, "failed": False,
                    "executed_joint_action": action + self.action_cnt}
            return {"joint_state": action}, 0, done, False, info

        def step_physics(self, action, *, collect_tactile):
            assert not collect_tactile
            return self.step(action)

        def close(self):
            closed.append(self.count)

    def predict(agent, history, *, generator, inference_steps, rgb_preprocessing):
        assert generator.initial_seed() == history["joint_state"][-1].item()
        assert inference_steps == 8
        return [history["joint_state"][-1]] * 3

    pool = list(range(200))
    monkeypatch.setattr(SimRunner, "load_seed_pool", staticmethod(lambda task: list(reversed(pool))))
    monkeypatch.setitem(sys.modules, "dexmani_sim", SimpleNamespace(
        resolve_env_class=lambda task: Env, EpisodeRejected=Rejected, PACKAGE_DIR=Path(rollout.__file__).parents[1],
        TACTILE_OBSERVATION_KEYS=("finger_tactile_force",),
    ))
    monkeypatch.setitem(sys.modules, "dexmani_sim.envs.lifecycle", SimpleNamespace(
        open_env=lambda cls, **kwargs: closing(cls(**kwargs)),
    ))
    monkeypatch.setattr(sim_runner, "predict_actions", predict)
    evaluate.main([str(tmp_path)])
    path, = (tmp_path / "eval").glob("*/result_details.json")
    record = json.loads(path.read_text())
    load.assert_called_once_with(checkpoint)
    restore.assert_called_once()
    assert restore.call_args.args[1:] == ({"ema": 7}, "cuda:0")
    assert (record["schema_version"], record["checkpoint"], record["weights"], record["global_step"]) == (
        3, str(checkpoint.relative_to(tmp_path)), "ema", 7,
    )
    protocol = record["protocol"]
    assert (protocol["eval_seeds"], protocol["episodes_per_seed"], protocol["video"]) == ([0, 1, 2], 50, False)
    assert (protocol["eval_pool_shuffle_seed"], protocol["eval_group_size"]) == (0, 50)
    assert (protocol["action_steps"], protocol["control_dt_s"], protocol["env_rebuild_interval"]) == (4, 0.05, 25)
    groups = {}
    for group in record["seed_results"]:
        seed = group["eval_seed"]
        assert group["statistics"]["n_episodes"] == 50
        assert all(ep["eval_seed"] == seed and "seed" not in ep for ep in group["episodes"])
        assert all("task_info" not in ep for ep in group["episodes"])
        groups[seed] = [ep["episode_seed"] for ep in group["episodes"]]
        for index, ep in enumerate(group["episodes"]):
            assert ep["episode_index"] == index
            assert ep["replay_artifact"] == f"replay/seed_{seed}/episode_{index:03d}.npz"
            actions, meta = load_artifact(path.parent / ep["replay_artifact"])
            assert meta["scene_info"] == {"reset_replay": {"seed": ep["episode_seed"]}, "physics": {"mass_scale": 1.1}}
            assert meta["simulator"] == "dexmani_sim" and meta["action_space"] == "joint"
            assert meta["steps"] == 2 and not meta["failed"]
            np.testing.assert_array_equal(actions[:, 0], np.array([1, 2]) + ep["episode_seed"])
    assert groups == group_episode_seeds(pool, [0, 1, 2], 50)
    assert resets == [seed for group in groups.values() for seed in group]
    assert len(set(resets)) == 150 and closed == [1, 24] + [25] * 5
    assert record["seed_results"][0]["episodes"][1]["reset_rebuilt_after"] == "scene must be rebuilt"
    assert record["completed"] and record["statistics"]["n_episodes"] == 150
    assert (record["statistics"]["avg_steps"], record["statistics"]["avg_steps_all"]) == (1, 2)
    assert record["statistics"]["success_rate_std"] == 0

    other, other_path = rollout.evaluate_policy(
        tmp_path, checkpoint=other_checkpoint, eval_seeds=[2, 0, 1], skip_intermediate_observations=True,
    )
    for group in other["seed_results"]:
        assert [ep["episode_seed"] for ep in group["episodes"]] == groups[group["eval_seed"]]
        ep = group["episodes"][0]
        actions, _ = load_artifact(other_path.parent / ep["replay_artifact"])
        np.testing.assert_array_equal(actions[:, 0], np.array([1, 2]) + ep["episode_seed"])


def test_fixed_episode_seed_groups():
    pool = list(range(200))
    full = group_episode_seeds(pool, [0, 1, 2], 50)
    expected = pool.copy()
    random.Random(0).shuffle(expected)
    assert full == {0: expected[:50], 1: expected[50:100], 2: expected[100:150]}
    assert group_episode_seeds(pool, [0, 1, 2], 50) == full
    assert group_episode_seeds(pool[::-1], [2, 0, 1], 50) == full
    assert group_episode_seeds(pool, [1], 50) == {1: full[1]}
    assert group_episode_seeds(pool, [0, 1, 2], 2) == {seed: group[:2] for seed, group in full.items()}


@pytest.mark.parametrize("absolute", [False, True])
def test_explicit_checkpoint_raw_and_single_seed(tmp_path, monkeypatch, restore, absolute):
    save_run(tmp_path)
    other_run = tmp_path / "outside" if absolute else tmp_path
    path = save_run(other_run, step=3, latest=False)
    run_dir = tmp_path / "custom_run" if absolute else tmp_path
    run_dir.mkdir(exist_ok=True)
    pool = list(range(200))
    monkeypatch.setattr(SimRunner, "load_seed_pool", staticmethod(lambda task: pool))

    def run(self, *, eval_seed, episode_seeds, video, eval_dir):
        assert (eval_seed, self.inference_steps, self.action_steps) == (1, 5, 2)
        seed, = episode_seeds
        yield {"eval_seed": eval_seed, "episode_seed": seed, "success": False, "steps": None, "total_steps": 3}

    monkeypatch.setattr(SimRunner, "run", run)
    record, result_path = rollout.evaluate_policy(
        run_dir, checkpoint=path if absolute else path.relative_to(run_dir), weights="raw",
        inference_steps=5, action_steps=2, eval_seeds=[1], episodes_per_seed=1, device="cpu",
    )
    assert result_path.parents[2] == run_dir and record["run_dir"] == str(run_dir)
    assert record["checkpoint"] == str(path if absolute else path.relative_to(run_dir))
    assert (record["global_step"], record["weights"], restore.call_args.args[1]) == (3, "raw", {"raw": 3})
    assert record["statistics"]["success_rate_std"] is None
    assert record["statistics"]["avg_steps"] is None


def test_missing_ema_and_missing_latest_fail_explicitly(tmp_path, restore):
    save_run(tmp_path, ema=False)
    with pytest.raises(ValueError, match="EMA.*raw"):
        rollout.evaluate_policy(tmp_path)
    (tmp_path / "checkpoints/latest.pt").unlink()
    with pytest.raises(FileNotFoundError, match="latest.pt"):
        rollout.evaluate_policy(tmp_path)
    restore.assert_not_called()


@pytest.mark.parametrize("task_name, success, truncated, diagnostics", [
    ("water_plant", True, False, {}),
    ("pinch_tongs", False, True, {"pinch_count": 2}),
    ("bimanual_hanoi", True, False, {
        "tower_state": {"A": [], "B": [], "C": ["hanoi_disk_large", "hanoi_disk_medium", "hanoi_disk_small"]},
    }),
    ("bimanual_unlock_ipad", False, False, {"unlock_state": "failed", "unlock_index": 0, "failure_reason": "wrong_digit"}),
])
def test_dexjoco_three_seed_rollout(tmp_path, monkeypatch, restore, task_name, success, truncated, diagnostics):
    save_run(tmp_path, dexjoco_task=task_name, env_kwargs={"offsamples": 4})
    bimanual = task_name.startswith("bimanual_")
    observation = {"proprio": np.zeros(46 if bimanual else 23)}
    events = []
    draws = []
    actions = []
    reset_draws = []
    rng_names = ("reset_rng", "dynamics_rng", "visual_rng")

    class Env:
        dt = 0.05
        camera = "back" if bimanual else "front"

        def __init__(self, task, *, seed, sensor_modalities, action_format, record_video, randomize, randomize_dynamics,
                     offsamples):
            assert (task, sensor_modalities, record_video, randomize) == (task_name, ["proprio"], True, True)
            assert offsamples == 4 and randomize_dynamics is False
            assert torch.initial_seed() == seed
            self.unwrapped = SimpleNamespace(action_format=action_format, randomize=randomize, randomize_dynamics=randomize_dynamics)
            self.data_processing: dict[str, dict] = {"proprio": {}}
            for i, name in enumerate(rng_names):
                setattr(self.unwrapped, name, np.random.RandomState(seed + i))
            self.seed = seed
            events.append(("create", seed))

        def reset(self):
            events.append(("reset", self.seed))
            draws.append((random.random(), np.random.rand()))
            reset_draws.append([getattr(self.unwrapped, name).normal() for name in rng_names])
            self.action_cnt = 0
            return observation, {"initial_state": np.zeros(3)}

        def step(self, action):
            actions.append(action)
            self.action_cnt += 1
            if self.action_cnt == 1:
                info = {"success": False, "success_condition": False, "is_success": False, "intermediate_only": True}
                return observation, 0, False, False, info
            info = {"success": success, "success_condition": success, "is_success": success, **diagnostics}
            return {}, 0, not truncated, truncated, info

        def get_video(self):
            return np.zeros((self.action_cnt, 5, 7, 3), dtype=np.uint8)

        def close(self):
            events.append(("close", self.seed))

    def predict(agent, history, *, generator, **kwargs):
        assert generator is None
        return torch.rand(3).numpy()

    monkeypatch.setitem(sys.modules, "dexjoco.policy_env", SimpleNamespace(
        DexJoCoEnv=Env, SIMULATOR_REVISION="test", __file__=tmp_path / "dexjoco/dexjoco/policy_env.py",
    ))
    monkeypatch.setattr(sim_runner, "predict_actions", predict)
    record, path = rollout.evaluate_policy(tmp_path, episodes_per_seed=2, device="cpu", video=True, randomize=True)
    assert json.loads(path.read_text()) == record
    assert record["protocol"]["env_kwargs"] == {"offsamples": 4, "randomize": True, "randomize_dynamics": False}
    assert record["dexjoco"] == {
        "simulator_revision": "test", "task": task_name, "eval_group": "rand_full", "randomize_dynamics": False,
        "camera": Env.camera, "sensor_modalities": ["proprio"], "observation_processing": {"proprio": {}},
        "action_format": "rotvec", "policy_rng": "seed_once_per_eval_seed", "train_group": "rand_obj",
    }
    assert events == [(kind, seed) for seed in [0, 1, 2] for kind in ("create", "reset", "reset", "close")]
    assert record["statistics"] == {
        "success_rate_mean": float(success), "success_rate_std": 0, "n_success": 6 if success else 0,
        "n_episodes": 6, "n_seeds": 3, "avg_steps": 2 if success else None, "avg_steps_all": 2,
    }
    for seed, group in enumerate(record["seed_results"]):
        py, np_rng = random.Random(seed), np.random.RandomState(seed)
        start = 2 * seed
        assert draws[start:start + 2] == [(py.random(), np_rng.rand()) for _ in range(2)]
        expected = torch.rand(2, 3, generator=torch.Generator().manual_seed(seed))[:, :2].flatten().tolist()
        assert actions[4 * seed:4 * (seed + 1)] == expected
        for index, ep in enumerate(group["episodes"]):
            assert (ep["eval_seed"], ep["episode_index"]) == (seed, index)
            assert "episode_seed" not in ep
            artifact = path.parent / ep["replay_artifact"]
            with np.load(artifact, allow_pickle=False) as f:
                assert set(f.files) == {"actions", "metadata"}
            executed, meta = load_artifact(artifact)
            assert meta["episode_seed"] is None and meta["initial_state"] == [0, 0, 0]
            assert meta["action_space"] == "rotvec" and meta["simulator_revision"] == "test"
            assert meta["truncated"] == truncated and ep["truncated"] == truncated
            assert executed.tolist() == expected[index * 2:index * 2 + 2]
            for i, name in enumerate(rng_names):
                rng = np.random.RandomState()
                rng.set_state(tuple(meta["rng_before_reset"][name]))
                assert rng.normal() == reset_draws[start + index][i]
            assert "failure_reason" not in ep
            assert (ep["success"], ep["steps"], ep["total_steps"]) == (success, 2 if success else None, 2)
            if diagnostics:
                assert ep["task_info"] == diagnostics
            else:
                assert "task_info" not in ep
            assert ep["video"] == f"videos/seed_{seed}/episode_{index}.mp4"
            assert iio.improps(path.parent / ep["video"], plugin="pyav").shape == (2, 5, 7, 3)
    with pytest.raises(ValueError, match="env_rebuild_interval=0"):
        rollout.evaluate_policy(tmp_path, env_rebuild_interval=1)


@pytest.mark.parametrize("train_group, env_kwargs, flags, expected", [
    ("rand_obj", None, [], False),
    ("rand_full", None, [], False),
    ("rand_full", {"randomize_dynamics": False}, [], False),
    ("rand_obj", {"randomize": True, "randomize_dynamics": True}, [], False),
    ("rand_obj", {"randomize": False, "randomize_dynamics": True}, ["--randomize"], True),
    ("rand_full", {"randomize": True, "randomize_dynamics": True}, ["--no-randomize"], False),
])
def test_dexjoco_cli_randomization(tmp_path, monkeypatch, restore, train_group, env_kwargs, flags, expected):
    save_run(tmp_path, dexjoco_task="water_plant", train_group=train_group, env_kwargs=env_kwargs)

    def make_env(task, **kwargs):
        assert kwargs["randomize"] is expected
        assert kwargs["randomize_dynamics"] is False
        return SimpleNamespace(
            dt=0.05, camera="front", data_processing={"proprio": {}}, unwrapped=SimpleNamespace(**kwargs, **{key: np.random.RandomState(0) for key in (
                "reset_rng", "dynamics_rng", "visual_rng",
            )}),
            reset=lambda: ({}, {"initial_state": {}}), action_cnt=1, close=lambda: None,
        )

    monkeypatch.setitem(sys.modules, "dexjoco.policy_env", SimpleNamespace(
        DexJoCoEnv=make_env, SIMULATOR_REVISION="test", __file__=tmp_path / "dexjoco/dexjoco/policy_env.py",
    ))

    def run_episode(self, env, observation, episode_seed, actions):
        actions.append(np.zeros(22))
        return 1, {"success": True}, True, False

    monkeypatch.setattr(DexJoCoRunner, "_run_episode", run_episode)
    output = tmp_path / "eval_result"
    evaluate.main([str(tmp_path), "--eval-seeds", "0", "--episodes-per-seed", "1", "--output-dir", str(output), *flags])
    record = json.loads((output / "result_details.json").read_text())
    assert record["protocol"]["env_kwargs"]["randomize"] is expected
    assert record["protocol"]["env_kwargs"]["randomize_dynamics"] is False
    assert record["dexjoco"]["randomize_dynamics"] is False
    assert record["dexjoco"]["eval_group"] == ("rand_full" if expected else "rand_obj")
    assert record["dexjoco"]["train_group"] == train_group


def test_seed_level_statistics():
    def group(steps):
        episodes = [{"success": n is not None, "steps": n, "total_steps": n + 1 if n is not None else 10} for n in steps]
        return {"episodes": episodes, "statistics": summarize_episodes(episodes)}

    groups = [group([None, None]), group([2, None]), group([4, 6])]
    assert groups[1]["statistics"] == {
        "success_rate": 0.5, "avg_steps": 2, "avg_steps_all": 6.5, "n_success": 1, "n_episodes": 2,
    }
    assert summarize_seed_results(groups) == {
        "success_rate_mean": 0.5, "success_rate_std": 0.5, "n_success": 3, "n_episodes": 6, "n_seeds": 3,
        "avg_steps": 4, "avg_steps_all": 7.5,
    }


def test_incomplete_group_preserves_progress(tmp_path, monkeypatch, restore):
    save_run(tmp_path)
    monkeypatch.setattr(SimRunner, "load_seed_pool", staticmethod(lambda task: list(range(200))))
    path = tmp_path / "result/result_details.json"

    def run(self, *, eval_seed, episode_seeds, **kwargs):
        for index, seed in enumerate(episode_seeds):
            yield {"eval_seed": eval_seed, "episode_seed": seed, "success": True, "steps": 1, "total_steps": 1}
            progress = json.loads(path.read_text())
            assert not progress["completed"] and len(progress["seed_results"][-1]["episodes"]) == index + 1
            if eval_seed == 1:
                return

    monkeypatch.setattr(SimRunner, "run", run)
    with pytest.raises(RuntimeError, match="seed 1 produced 1 episodes, expected 2"):
        rollout.evaluate_policy(tmp_path, episodes_per_seed=2, output_dir=path.parent)
    incomplete = json.loads(path.read_text())
    assert [len(g["episodes"]) for g in incomplete["seed_results"]] == [2, 1]
    assert not incomplete["completed"] and incomplete["statistics"] is None


def test_fixed_group_bounds():
    with pytest.raises(ValueError, match="group ID 2: pool of 149 seeds supports 2 complete groups"):
        group_episode_seeds(list(range(149)), [2], 2)
    with pytest.raises(ValueError, match="group ID -1"):
        group_episode_seeds(list(range(200)), [-1], 2)
    for count in (-1, 0, 51):
        with pytest.raises(ValueError, match=r"episodes_per_seed must be in \[1, 50\]"):
            group_episode_seeds(list(range(200)), [0], count)


def test_refuse_duplicate_eval_seeds(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        rollout.evaluate_policy(tmp_path, eval_seeds=[0, 0])
