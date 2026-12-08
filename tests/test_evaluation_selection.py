import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from dexmani_policy.common.checkpoint import Checkpoint, save_checkpoint
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.env_runner.sim_runner import SimRunner
from dexmani_policy.evaluation import rollout, selection


@pytest.fixture
def config():
    return {
        "agent": {"_target_": "dexmani_policy.agents.policies.dp.DP", "horizon": 8,
                  "n_obs_steps": 2, "n_action_steps": 4, "action_dim": 22, "num_training_steps": 100,
                  "num_inference_steps": 8, "state_key": "proprio", "state_dim": 23,
                  "rgb_backbone_name": "dino", "rgb_backbone_config": {
                      "tune_mode": "full", "image_size": [64, 64],
                      "architecture": {"model_type": "dinov2", "_name_or_path": "/a/dino"},
                  }},
        "env_runner": {"_target_": "dexmani_policy.env_runner.dexjoco_runner.DexJoCoRunner",
                       "task_name": "water_plant", "env_kwargs": {}},
        "normalization_dims": {"proprio": 23, "rgb": 3, "action": 22},
        "normalization": {"proprio": "limits", "rgb": "identity", "action": "limits", "point_cloud": "identity"},
        "dataset": {"rgb_preprocess_size": [80, 80], "rgb_random_crop_size": [64, 64]},
        "data_processing": {"rgb": {"camera": "front"}, "proprio": {}},
        "action_key": "action_rotvec", "control_dt_s": 0.05,
        "training_data": {"train_group": "rand_obj"}, "training": {"seed": 1},
        "eval": {"inference_steps": 8, "use_ema": False},
    }


def save_candidate(directory, cfg, step):
    return save_checkpoint(directory / f"step_{step}.pt", Checkpoint(step, {}, {}, {}, cfg, ema_model_state={}))


def use_sim_runner(cfg):
    cfg["env_runner"].update(_target_="dexmani_policy.env_runner.sim_runner.SimRunner", task_name="multi_grasp")
    cfg["action_key"] = "action"
    cfg["agent"].update(state_key="joint_state", state_dim=19, action_dim=19)
    cfg["normalization"]["joint_state"] = "limits"
    cfg["normalization_dims"] = {"joint_state": 19, "rgb": 3, "action": 19}


@pytest.mark.parametrize(("setting", "value", "field"), [
    ("action_key", "action_ee", "action_key"),
    ("action_key", "action", "action_key"),
    ("agent._target_", "dexmani_policy.agents.policies.dp3.DP3", "_target_"),
    ("agent._target_", "dexmani_policy.agents.policies.RemovedPolicy", "agent._target_"),
    ("env_runner._target_", "dexmani_policy.env_runner.RemovedRunner", "env_runner._target_"),
    ("agent.rgb_backbone_config.image_size", [32, 32], "image_size"),
    ("agent.rgb_backbone_config.tune_mode", "lora", "tune_mode"),
    ("agent.horizon", 10, "horizon"),
    ("agent.n_obs_steps", 3, "n_obs_steps"),
    ("agent.action_dim", 44, "action_dim"),
    ("agent.center_rotvec", True, "center_rotvec"),
    ("normalization_dims.proprio", 44, "normalization_dims.proprio"),
    ("normalization.proprio", "identity", "normalization.proprio"),
    ("normalization_dims.point_cloud", 3, "point_cloud"),
    ("normalization_dims", {"rgb": 3, "proprio": 23, "action": 22}, "sensor_modalities"),
    ("dataset.rgb_random_crop_size", [60, 60], "crop_hw"),
    ("env_runner.env_rebuild_interval", 5, "env_rebuild_interval"),
    ("env_runner.env_rebuild_interval", True, "env_rebuild_interval"),
    ("env_runner.skip_intermediate_observations", True, "skip-intermediate-observations"),
    ("env_runner.task_name", "another_task", "task_name"),
    ("env_runner.env_kwargs.render_width", 320, "render_width"),
    ("training_data.train_group", "rand_full", "randomize"),
    ("data_processing.rgb.camera", "side", "data_processing"),
    ("control_dt_s", 0.1, "control_dt_s"),
    ("eval.inference_steps", 6, "inference_steps"),
    ("eval.use_ema", True, "weights"),
    ("agent.n_action_steps", 3, "incompatible action_steps:"),
])
def test_incompatible_candidate_stops_before_any_episode(tmp_path, config, setting, value, field):
    if setting == "env_runner.env_rebuild_interval":
        config["env_runner"]["env_rebuild_interval"] = 1
    if setting == "action_key" and value == "action_ee":
        use_sim_runner(config)
    changed = deepcopy(config)
    keys = setting.split(".")
    node = changed
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    candidates = [save_candidate(tmp_path, cfg, i) for i, cfg in enumerate([config, config, changed])]
    with patch.object(selection, "evaluate_policy") as evaluate, pytest.raises(ValueError) as error:
        selection.run_pipeline(candidates, device="cpu")
    assert str(candidates[-1]) in str(error.value)
    assert field in str(error.value)
    evaluate.assert_not_called()


@pytest.mark.parametrize(("runner_class", "skip"), [(DexJoCoRunner, None), (SimRunner, None), (SimRunner, False)])
def test_selection_uses_effective_options_and_only_tests_winner(tmp_path, config, monkeypatch, runner_class, skip):
    dexjoco = runner_class is DexJoCoRunner
    if not dexjoco:
        use_sim_runner(config)
        config["env_runner"]["skip_intermediate_observations"] = True
        monkeypatch.setattr(SimRunner, "load_seed_pool", staticmethod(lambda task: list(range(30))))
    changed = deepcopy(config)
    changed["training"]["seed"] = 99
    changed["optimizer"] = {"lr": 0.2}
    changed["normalization"]["unused_field"] = "identity"
    changed["control_dt_s"] += 1e-9
    changed["agent"].update(num_inference_steps=12, action_repeat=2, center_rotvec=False)
    changed["agent"]["rgb_backbone_config"]["tune_mode"] = "freeze"
    changed["agent"]["rgb_backbone_config"]["architecture"]["_name_or_path"] = "/b/dino"
    changed["eval"].update(inference_steps=12, use_ema=True)
    changed["env_runner"].update(
        env_rebuild_interval=runner_class.default_env_rebuild_interval,
        env_kwargs={"randomize": True} if dexjoco else {"render_mode": "rgb_array", "observation_keys": ["unused"]},
    )
    candidates = [save_candidate(tmp_path, cfg, i) for i, cfg in enumerate([config, config, changed])]

    def run(self, agent, *, seeds, inference_steps, action_steps, video_save_dir):
        assert (inference_steps, action_steps) == (5, 2)
        assert self.skip_intermediate_observations == (not dexjoco and skip is None)
        if dexjoco:
            assert self.env_kwargs["randomize"] is False
            self.benchmark = {"eval_group": "rand_obj"}
        for seed in seeds:
            yield {"seed": seed, "success": True, "steps": 3, "total_steps": 3, "video": None}

    monkeypatch.setattr(rollout, "restore_policy", lambda *args: SimpleNamespace(inference_metadata={}))
    monkeypatch.setattr(runner_class, "run", run)
    with patch.object(selection, "evaluate_policy", wraps=rollout.evaluate_policy) as calls:
        path = selection.run_pipeline(candidates, weights="raw", inference_steps=5, action_steps=2,
                                      randomize=False if dexjoco else None, skip_intermediate_observations=skip, video=skip is False,
                                      test_episodes=2, device="cpu", output_dir=tmp_path / "eval")
    result = json.loads(path.read_text())
    assert result["skip_intermediate_observations"] == (not dexjoco and skip is None)
    assert path.name == "selection_result.json" and result["global_step"] == 2
    assert len(calls.call_args_list) == 4
    for call in calls.call_args_list[:-1]:
        assert call.kwargs["seeds"] == result["selection_seeds"]
    assert len(result["selection_seeds"]) == 25
    assert set(result["selection_seeds"]).isdisjoint(result["test_seeds"])
    assert calls.call_args.args[0].resolve() == candidates[-1]
    assert calls.call_args.kwargs["seeds"] == result["test_seeds"]
    assert result["test_result"] == "test/result_details.json"
    winner = json.loads((path.parent / result["test_result"]).read_text())
    assert winner["skip_intermediate_observations"] == result["skip_intermediate_observations"]
    for candidate in result["candidates"]:
        detail = json.loads((path.parent / candidate["result"]).read_text())
        assert detail["protocol"] == winner["protocol"] and detail["weights"] == winner["weights"] == "raw"


def test_candidate_score_priorities():
    def score(rate, steps, step):
        return selection.candidate_score({"statistics": {"success_rate": rate, "avg_steps": steps},
                                          "global_step": step})

    assert score(1, 10, 1) > score(0.5, 1, 2)
    assert score(1, 5, 1) > score(1, 6, 2)
    assert score(1, 5, 2) > score(1, 5, 1)
    assert score(0, None, 2) > score(0, None, 1)
