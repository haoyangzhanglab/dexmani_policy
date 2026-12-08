import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dexmani_policy.common.checkpoint import Checkpoint, save_checkpoint
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.env_runner.sim_runner import SimRunner
from dexmani_policy.evaluation import rollout


@pytest.mark.parametrize("runner_class", [SimRunner, DexJoCoRunner])
def test_result_details_describes_actual_rollout(tmp_path, monkeypatch, runner_class):
    dexjoco = runner_class is DexJoCoRunner
    target = f"{runner_class.__module__}.{runner_class.__name__}"
    fields = ["proprio", "rgb"] if dexjoco else ["joint_state", "point_cloud"]
    task = "water_plant" if dexjoco else "multi_grasp"
    action_key = "action_rotvec" if dexjoco else "action"
    cfg = {
        "agent": {"_target_": "dexmani_policy.agents.policies.base.Policy", "horizon": 8,
                  "n_obs_steps": 2, "n_action_steps": 4},
        "env_runner": {"_target_": target, "task_name": task,
                       "env_kwargs": {"randomize_dynamics": True} if dexjoco else {"observation_keys": ["unused"]}},
        "action_key": action_key, "control_dt_s": 0.05, "eval": {"inference_steps": 8, "use_ema": False},
        "dataset": {"rgb_preprocess_size": [80, 80], "rgb_random_crop_size": [64, 64]},
        "training_data": {"train_group": "rand_obj"}, "data_processing": {"rgb": {"camera": "ego"}, "proprio": {}},
        "normalization_dims": {fields[0]: 23 if dexjoco else 19, fields[1]: 3, "action": 22 if dexjoco else 19},
    }
    checkpoint = save_checkpoint(tmp_path / "checkpoints/step.pt", Checkpoint(7, {}, {}, {}, cfg))
    agent = SimpleNamespace(inference_metadata={})
    monkeypatch.setattr(rollout, "restore_policy", lambda *args: agent)
    env_kwargs: dict[str, str | bool]
    if dexjoco:
        env_kwargs = {"randomize": True, "randomize_dynamics": True}
        raw_env = SimpleNamespace(action_format="rotvec", **env_kwargs)
        make_env = Mock(return_value=SimpleNamespace(
            dt=0.05, camera="front", data_processing=cfg["data_processing"], unwrapped=raw_env,
        ))
        monkeypatch.setitem(sys.modules, "dexjoco.policy_env", SimpleNamespace(DexJoCoEnv=make_env, SIMULATOR_REVISION="test"))
    else:
        env_kwargs = {"render_mode": "rgb_array"}
        monkeypatch.setitem(sys.modules, "dexmani_sim", SimpleNamespace(resolve_env_class=lambda task_name: dict))
    rgb = {"resize_hw": [80, 80], "crop_hw": [64, 64]} if dexjoco else {}
    benchmark = {"simulator_revision": "test", "task": task, "eval_group": "rand_full", "randomize_dynamics": True,
                 "camera": "front", "sensor_modalities": fields, "observation_processing": cfg["data_processing"],
                 "action_format": "rotvec", "policy_rng": "seed_once_per_run"}
    episode = {"seed": 12, "task_name": task, "success": False, "steps": None, "total_steps": 3,
               "video": None, "failure_reason": "invalid observation", "reset_rebuilt_after": "rejected reset"}

    def run(self, policy, *, seeds, inference_steps, action_steps, video_save_dir):
        assert (policy, seeds, inference_steps, action_steps, video_save_dir) == (agent, [12], 8, 4, None)
        assert (self.sensor_modalities, self.env_kwargs, self.rgb_preprocessing) == (fields, env_kwargs, rgb)
        if dexjoco:
            self._validate_env(self._make_env(record_video=False))
        else:
            assert self._make_env(record_video=False) == {
                **env_kwargs, "record_video": False, "observation_keys": tuple(fields),
            }
        yield episode.copy()

    monkeypatch.setattr(runner_class, "run", run)
    record, path = rollout.evaluate_policy(checkpoint, seeds=[12], device="cpu", env_rebuild_interval=7,
                                           randomize=True if dexjoco else None)
    assert path.name == "result_details.json" and json.loads(path.read_text()) == record
    assert record["protocol"] == {"runner": target, "task_name": task, "action_key": action_key,
                                  "sensor_modalities": fields, "env_kwargs": env_kwargs, "rgb_preprocessing": rgb}
    assert record["completed"] and record["env_rebuild_interval"] == 7
    assert record["episodes"] == [episode]
    assert record["statistics"] == rollout.summarize_episodes([episode])
    assert (record["weights"], record["inference_steps"], record["action_steps"], record["control_dt_s"]) == (
        "raw", 8, 4, 0.05,
    )
    if dexjoco:
        make_env.assert_called_once_with(task, sensor_modalities=fields, action_format="rotvec", record_video=False, **env_kwargs)
        assert record["dexjoco"] == {**benchmark, "train_group": "rand_obj"}
