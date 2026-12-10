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
from dexmani_policy.replay_eval import replay_episode


class ReplayTest(unittest.TestCase):
    def test_export_ends_at_actual_terminal_frame(self):
        camera = SimpleNamespace(
            camera=SimpleNamespace(near=0.1, far=10.0),
            get_data=lambda fields: {
                "depth": np.full((2, 2), 1000, dtype=np.uint16),
                "camera_intrinsic": np.eye(3), "camera_extrinsic": np.eye(3, 4),
            },
        )
        env = SimpleNamespace(robot=SimpleNamespace(dof=2), camera=camera,
                              scene=SimpleNamespace(update_render=lambda: None), action_cnt=0)

        def step_physics(action, *, collect_tactile):
            env.action_cnt += 1
            done = env.action_cnt == 2
            return None, 0, done, False, {"success": done, "failed": False}

        env.step_physics = Mock(side_effect=step_physics)

        @contextmanager
        def environment(*args, **kwargs):
            yield env, 0.1, None, {"success": False, "failed": False}

        with TemporaryDirectory() as temp:
            directory = Path(temp)
            artifact = "replay/seed_0/episode_000.npz"
            save_artifact(directory / artifact, np.zeros((6, 2)), {"scene_info": {}})
            write_json(directory / "result_details.json", {
                "protocol": {"simulator": "dexmani_sim", "task_name": "pour",
                             "replay_action_space": "joint", "control_dt_s": 0.1},
                "seed_results": [{"eval_seed": 0, "episodes": [{
                    "episode_index": 0, "episode_seed": 9, "replay_artifact": artifact,
                    "success": False, "failed": False, "terminated": False, "truncated": True, "total_steps": 6,
                }]}],
            })

            with patch("dexmani_policy.replay_eval.replay_environment", environment):
                with self.assertWarnsRegex(UserWarning, "Replay outcome differs"):
                    output = replay_episode(directory, 0, 0, width=2, height=2, modalities=("depth",), frame_stride=5)

            self.assertEqual(env.step_physics.call_count, 2)
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertTrue(metadata["success"])
            self.assertTrue(metadata["terminated"])
            self.assertEqual(metadata["total_steps"], 2)
            self.assertEqual(metadata["frame_indices"], [0, 1, 2])
            with np.load(output / "depth" / "single_view_camera.npz") as depth:
                np.testing.assert_array_equal(depth["frame_indices"], [0, 2])
                self.assertEqual(depth["depth"].shape, (2, 2, 2))
                self.assertEqual(depth["intrinsics"].shape, (2, 3, 3))
                self.assertEqual(depth["extrinsics"].shape, (2, 3, 4))
