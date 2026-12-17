"""CPU regressions for RGB geometry, augmentation and deployment. No weights or simulator required."""

import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
import zarr

from dexmani_policy.common.camera import project_points_to_grid
from dexmani_policy.common.observations import observation_tensors
from dexmani_policy.datasets.augmentation import build_rgb_augmentation
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.deployment import PolicyRuntime
from dexmani_policy.models.obs.rgb.base import build_rgb_encoder
from dexmani_policy.train import load_config


class RGBTests(unittest.TestCase):
    def test_rgb_ablation_overrides(self):
        cfg = load_config("flowmatch")
        self.assertIsNone(build_rgb_augmentation(**cfg.dataset.rgb_color_aug))
        cfg = load_config("flowmatch", ["dataset.rgb_color_aug.prob=0.1"])
        self.assertIsNotNone(build_rgb_augmentation(**cfg.dataset.rgb_color_aug))
        for extra, count in [([], 32), (["policy.encoder.rgb.num_keypoints=16"], 16)]:
            dp = load_config("dp", ["policy.encoder.rgb.readout=spatial_softmax", *extra])
            encoder = build_rgb_encoder(**dp.policy.encoder.rgb)
            self.assertEqual(encoder.pool.heatmaps.out_channels, count)
            self.assertEqual(encoder.out_dim, 512)

    def test_camera_size_matches_rgb_even_without_point_cloud(self):
        with TemporaryDirectory() as directory:
            group = zarr.open_group(directory, mode="w")
            group.attrs.update(action_space="eef_rotvec", data_processing={"rgb": {"size": [8, 4]}})
            group["meta/episode_ends"] = np.array([1])
            group["data/rgb"] = np.zeros((1, 4, 8, 3), dtype=np.uint8)
            with self.assertRaisesRegex(ValueError, "camera size"):
                EpisodeStore(directory, keys=["rgb"])

    def test_window_color_before_padding(self):
        cfg = load_config("dp", ["policy.encoder.rgb.image_size=[8,8]", "dataset.rgb_color_aug.prob=1"])
        color = build_rgb_augmentation(**cfg.dataset.rgb_color_aug)
        frames = np.full((2, 2, 4, 8, 3), 128, dtype=np.uint8)

        def prepare(seeds):
            return observation_tensors(
                {"rgb": frames.copy()}, cfg.policy.encoder.rgb, color_aug=color, seeds=seeds,
            )["rgb"]

        state = torch.get_rng_state()
        train = prepare([42, 43])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(train[:, 0], train[:, 1]))
        self.assertTrue(torch.equal(train, prepare([43, 42]).flip(0)))
        self.assertFalse(train[:, :, :, [0, 1, 6, 7]].any())
        self.assertFalse(torch.equal(train, prepare(None)))
        self.assertTrue((prepare(None)[:, :, :, 2:6] == 128).all())

    def test_projection_at_pixel_centers(self):
        # An 8x4 image resized to a 2x1 feature grid has centers at (1.5, 1.5) and (5.5, 1.5).
        xyz = torch.tensor([[[1.5, 1.5, 1], [5.5, 1.5, 1], [7.5, 0, 1], [0, 0, -1]]])
        grid, valid = project_points_to_grid(xyz, torch.eye(3)[None], torch.eye(3, 4)[None], (4, 8))
        self.assertEqual(valid.tolist(), [[True, True, False, False]])
        torch.testing.assert_close(grid[valid], torch.tensor([[-0.5, 0.0], [0.5, 0.0]]))

    def test_invalid_camera_rejected_before_sampling(self):
        raw = {
            "rgb": np.zeros((2, 4, 8, 3), dtype=np.uint8),
            "camera_intrinsic": np.tile(np.eye(3, dtype=np.float32).ravel(), (2, 1)),
            "camera_extrinsic": np.tile(np.eye(3, 4, dtype=np.float32).ravel(), (2, 1)),
        }
        cfg = {"shape_meta": {key: v.shape[1:] for key, v in raw.items()}, "policy": {"encoder": {}}}
        info = SimpleNamespace(observation_fields=tuple(raw), n_obs_steps=2)
        runtime = PolicyRuntime(torch.nn.Linear(1, 1), info, config=cfg, global_step=0, seed=42)
        obs = runtime.prepare_observations(raw)
        self.assertEqual(obs["rgb"].shape, (1, 2, 3, 4, 8))
        for name, index, value in (
            ("camera_intrinsic", 0, 0), ("camera_intrinsic", 4, -1), ("camera_intrinsic", 8, 2),
            ("camera_extrinsic", 3, np.nan), ("camera_extrinsic", 10, 0),
        ):
            with self.subTest(field=name, index=index):
                bad = raw[name].copy()
                bad[1, index] = value
                with self.assertRaisesRegex(ValueError, name):
                    runtime.predict({**raw, name: bad})
                with self.assertRaisesRegex(ValueError, name):
                    runtime.predict_batch({**obs, name: torch.from_numpy(bad[None])})
