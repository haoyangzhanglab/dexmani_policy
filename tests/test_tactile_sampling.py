import tempfile
import unittest

import numpy as np
import zarr

from dexmani_policy.common.config import TACTILE_FEATURE_SHAPES
from dexmani_policy.datasets.variants.tactile import AdapTacDataset


class TactileSamplingTest(unittest.TestCase):
    def test_history_and_targets_stay_with_their_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            group = zarr.open_group(directory, mode="w")
            group["meta/episode_ends"] = [4, 9]
            frames = np.arange(9, dtype=np.float32)
            group["data/action"] = frames[:, None]
            for key, shape in TACTILE_FEATURE_SHAPES.items():
                with self.subTest(key=key):
                    rows = frames.reshape((9,) + (1,) * len(shape))
                    group["data/" + key] = np.broadcast_to(rows, (9, *shape))
                    dataset = AdapTacDataset(
                        directory, sensor_modalities=[key], horizon=4, obs_horizon=2,
                        pad_before=3, pad_after=3,
                    )
                    batch = dataset.__getitems__([5, 4, 5])
                    last_window = ([1, 2], [3, 3, 3], [1, 2, 3, 3])
                    next_episode = ([4, 4], [5, 6, 7], [4, 4, 4, 4])
                    self.assertEqual(len(batch), 3)
                    for item, (history, future, actions) in zip(batch, (next_episode, last_window, next_episode)):
                        np.testing.assert_array_equal(item["obs"][key].flatten(1)[:, 0], history)
                        np.testing.assert_array_equal(item["future_force"].flatten(1)[:, 0], future)
                        np.testing.assert_array_equal(item["action"][:, 0], actions)
                    self.assertEqual(dataset.__getitems__([]), [])
                    for invalid in ([1.5], [True], [[1]], [-1], [len(dataset)]):
                        with self.assertRaises(IndexError):
                            dataset.sampler.sample_batch(invalid)
