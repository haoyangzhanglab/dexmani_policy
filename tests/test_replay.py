import json
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from dexmani_policy.common.io_util import write_json
from dexmani_policy.evaluation.artifact import save_artifact
from dexmani_policy.evaluation.rollout import build_runner
from dexmani_policy.replay_eval import replay_episode


class ReplayTest(unittest.TestCase):
    def test_runner_overrides_conflicting_environment_options(self):
        agent = SimpleNamespace(n_obs_steps=2, n_action_steps=8, normalization_dims={})
        cfg = {"task_name": "test", "control_dt_s": 0.05, "data_processing": {}}
        options = {"action_steps": None, "skip_intermediate_observations": None, "env_rebuild_interval": None}
        cfg["env_runner"] = {
            "_target_": "dexmani_policy.env_runner.dexjoco_runner.DexJoCoRunner",
            "env_kwargs": {"randomize": True, "randomize_dynamics": True, "render_width": 128},
        }
        cfg["action_key"] = "action_rotvec"
        for randomize in (None, False, True):
            with self.subTest(randomize=randomize):
                runner = build_runner(cfg, agent, randomize=randomize, **options)
                self.assertEqual(runner.env_kwargs, {
                    "randomize": bool(randomize), "randomize_dynamics": False, "render_width": 128,
                })

        cfg["env_runner"] = {
            "_target_": "dexmani_policy.env_runner.sim_runner.SimRunner",
            "env_kwargs": {"control_mode": "unused", "randomize_table_height": False},
        }
        for action_key, control_mode in (("action", "joint"), ("action_ee", "ee")):
            with self.subTest(action_key=action_key):
                cfg["action_key"] = action_key
                runner = build_runner(cfg, agent, randomize=None, **options)
                self.assertEqual(runner.env_kwargs["control_mode"], control_mode)
                self.assertIs(runner.env_kwargs["randomize_table_height"], False)

    def test_export_ends_at_actual_terminal_frame(self):
        camera = SimpleNamespace(camera=SimpleNamespace(near=0.1, far=10.0))
        env = SimpleNamespace(robot=SimpleNamespace(dof=2), camera=camera,
                              scene=SimpleNamespace(update_render=Mock()), action_cnt=0)

        def camera_data(fields):
            extrinsic = np.eye(3, 4)
            extrinsic[0, 3] = env.action_cnt
            return {
                "depth": np.full((2, 2), 1000, dtype=np.uint16),
                "camera_intrinsic": np.eye(3), "camera_extrinsic": extrinsic,
            }

        camera.get_data = Mock(side_effect=camera_data)

        def step_physics(action, *, collect_tactile):
            env.action_cnt += 1
            done = env.action_cnt == 2
            return None, 0, done, False, {"success": done, "failed": False}

        env.step_physics = Mock(side_effect=step_physics)

        @contextmanager
        def environment(*args, **kwargs):
            yield env, 0.1, None

        with TemporaryDirectory() as temp:
            directory = Path(temp)
            artifact = "replay/seed_0/episode_000.npz"
            save_artifact(directory / artifact, np.zeros((6, 2)), {"scene_info": {}})
            write_json(directory / "result_details.json", {
                "protocol": {"simulator": "dexmani_sim", "task_name": "pour", "control_dt_s": 0.1},
                "seed_results": [{"eval_seed": 0, "episodes": [{
                    "episode_index": 0, "episode_seed": 9, "replay_artifact": artifact,
                    "success": False, "failed": False, "terminated": False, "truncated": True, "total_steps": 6,
                }]}],
            })

            with (
                patch("dexmani_policy.replay_eval.replay_environment", environment),
                self.assertWarnsRegex(UserWarning, "Replay outcome differs"),
            ):
                output = replay_episode(directory, 0, 0, width=2, height=2, modalities=("depth",), frame_stride=5)

            self.assertEqual(env.step_physics.call_count, 2)
            self.assertEqual(env.scene.update_render.call_count, 2)
            self.assertEqual(camera.get_data.call_count, 2)
            self.assertIn("camera_intrinsic", camera.get_data.call_args_list[0].args[0])
            self.assertNotIn("camera_intrinsic", camera.get_data.call_args_list[1].args[0])
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertTrue(metadata["success"])
            self.assertTrue(metadata["terminated"])
            self.assertEqual(metadata["total_steps"], 2)
            self.assertEqual(metadata["frame_count"], 3)
            self.assertEqual(metadata["keyframe_indices"], [0, 2])
            self.assertNotIn("timestamps", metadata)
            self.assertNotIn("frame_indices", metadata)
            calibration = metadata["calibration"]["single_view_camera"]
            np.testing.assert_array_equal(calibration["intrinsics"], np.eye(3))
            np.testing.assert_array_equal(np.array(calibration["extrinsics"])[:, 0, 3], [0, 2])
            with np.load(output / "depth" / "single_view_camera.npz") as depth:
                np.testing.assert_array_equal(depth["frame_indices"], [0, 2])
                np.testing.assert_array_equal(depth["timestamps"], [0.0, 0.2])
                self.assertEqual(depth["near_m"].item(), 0.1)
                self.assertEqual(depth["far_m"].item(), 10.0)
                self.assertEqual(depth["depth"].shape, (2, 2, 2))
                self.assertTrue(depth["valid_mask"].all())
                self.assertNotIn("intrinsics", depth)
                self.assertNotIn("extrinsics", depth)

    def test_model_point_cloud_only_export(self):
        env = SimpleNamespace(robot=SimpleNamespace(dof=2), action_cnt=0)
        env.get_observation = Mock(return_value={f"{role}_pointcloud": np.ones((3, 6))
                                                 for role in ("hand", "object")})

        def step(action, *, collect_tactile):
            env.action_cnt += 1
            return None, 0, False, True, {"success": False, "failed": False}

        env.step_physics = step

        @contextmanager
        def environment(*args, **kwargs):
            yield env, 0.1, None

        with TemporaryDirectory() as temp:
            directory = Path(temp)
            save_artifact(directory / "episode.npz", np.zeros((1, 2)), {"scene_info": {}})
            write_json(directory / "result_details.json", {
                "protocol": {"simulator": "dexmani_sim", "task_name": "pour", "control_dt_s": 0.1},
                "seed_results": [{"eval_seed": 0, "episodes": [{
                    "episode_index": 0, "episode_seed": 9, "replay_artifact": "episode.npz",
                    "success": False, "failed": False, "terminated": False, "truncated": True, "total_steps": 1,
                }]}],
            })

            with patch("dexmani_policy.replay_eval.replay_environment", environment):
                output = replay_episode(directory, 0, 0, modalities=("model_point_cloud",))

            self.assertEqual(env.get_observation.call_count, 2)
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["frame_count"], 2)
            self.assertEqual(metadata["keyframe_indices"], [0, 1])
            self.assertNotIn("calibration", metadata)
            with np.load(output / "model_point_cloud" / "hand" / "000000.npz") as cloud:
                self.assertEqual(cloud["frame_index"], 0)
                self.assertEqual(cloud["timestamp"], 0.0)
