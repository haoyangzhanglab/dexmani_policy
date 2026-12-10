import tempfile
import unittest

import numpy as np
import zarr

from dexmani_policy.common.config import InvalidObservationError
from dexmani_policy.training.config import load_config
from dexmani_policy.training.data import build_dataset


class ForesightSamplingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = zarr.open_group(directory.name, mode="w")
        self.store.attrs.update(task_name="pick_apple_messy", action_space="joint", dt=0.05)
        self.store["meta/episode_ends"] = [13, 29]
        self.cfg = load_config("hand_query_foresight", [f"zarr_path={directory.name}", "horizon=8", "n_action_steps=5"])
        shapes = {"point_cloud": (8, 3), "eef_pose": (9,), "fingertip_xyz": (5, 3),
                  "finger_tactile_force": (5, 3), "action": (19,)}
        for field, shape in shapes.items():
            # Every value identifies its physical Zarr row, including the future target.
            rows = np.arange(1, 30, dtype=np.float32).reshape((-1,) + (1,) * len(shape))
            self.store.create_dataset(f"data/{field}", data=np.broadcast_to(rows, (29, *shape)), chunks=(4, *shape))

    def test_future_targets_and_paired_windows(self):
        k = self.cfg.n_action_steps
        windows = []
        for enabled, query_weight, force_weight, fields in [
            (True, 0.05, None, set(self.cfg.dataset.sensor_modalities)),
            (True, 0.0, 1.0, {"finger_tactile_force"}),
            (False, 0.0, None, set()),
        ]:
            foresight = self.cfg.agent.foresight
            foresight.enabled = enabled
            foresight.loss_weight = query_weight
            foresight.force_loss_weight = force_weight
            dataset, _, _ = build_dataset(self.cfg)
            items = dataset.__getitems__([(i, 42) for i in range(len(dataset))])
            windows.append(np.stack([item["action"][:, 0].numpy() for item in items]))
            self.assertEqual(len(items), (13 - k) + (16 - k))
            for item in items:
                t = item["obs"]["eef_pose"][-1, 0].item()
                start = dataset.action_start_index
                np.testing.assert_array_equal(item["action"][start:start + k, 0], t + np.arange(k))
                future = item.get("future_obs", {})
                self.assertEqual(set(future), fields)
                for label in future.values():
                    self.assertTrue((label == t + k).all())
        for other in windows[1:]:
            np.testing.assert_array_equal(windows[0], other)

    def test_invalid_raw_frames_before_augmentation(self):
        dataset, _, _ = build_dataset(self.cfg)
        future = self.cfg.n_action_steps
        for field, row, invalid in [("point_cloud", 0, 0), ("point_cloud", future, 0),
                                    ("finger_tactile_force", future, np.inf), ("action", 0, np.nan)]:
            with self.subTest(field=field, row=row):
                array = self.store[f"data/{field}"]
                original = array[row]
                array[row] = invalid
                with self.assertRaisesRegex(InvalidObservationError, rf"{field}.*row={row}\b"):
                    dataset[(0, 42)]
                array[row] = original

    def test_force_only_without_query_weight(self):
        cfg = load_config("hand_query_foresight", [
            f"zarr_path={self.cfg.zarr_path}", "~agent.foresight.loss_weight", "agent.foresight.force_loss_weight=1",
        ])
        dataset, _, _ = build_dataset(cfg)
        self.assertEqual(set(dataset[0]["future_obs"]), {"finger_tactile_force"})
