import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from dexmani_policy.common.config import InvalidObservationError
from dexmani_policy.datasets.preprocess.contact_map import generate


class CordViPDataTest(unittest.TestCase):
    def test_nonfinite_joint_state_aborts_contact_dataset_publication(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "demo.zarr"
            output = Path(directory) / "contact.zarr"
            store = zarr.open_group(str(source), mode="w")
            store["meta/episode_ends"] = [2, 4]
            for field in ("object_pointcloud", "hand_pointcloud"):
                store[f"data/{field}"] = np.ones((4, 32, 3), dtype=np.float32)
            states = np.zeros((4, 19), dtype=np.float32)
            states[2, 9] = np.nan
            store["data/joint_state"] = states

            with self.assertRaisesRegex(InvalidObservationError, "joint_state.*row=2"):
                generate(source, output)
            self.assertFalse(output.exists())
