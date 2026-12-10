import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import zarr
from hydra.errors import InstantiationException
from numpy.typing import NDArray

from dexmani_policy.agents.obs_encoder.pointcloud.ops import sample_point_patches
from dexmani_policy.agents.obs_encoder.pointcloud.point_transformer import (
    LocalPatchEncoder,
)
from dexmani_policy.agents.policies.dqrise import DQRISE
from dexmani_policy.common.config import InvalidObservationError
from dexmani_policy.deployment import load_policy
from dexmani_policy.training.config import load_config
from dexmani_policy.training.data import build_dataset
from dexmani_policy.training.trainer import build_trainer


class TrainingConfigTest(unittest.TestCase):
    def test_dqrise_fits_arm_limits_and_preserves_codebook_normalization(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            codebook = root / "codebook.npz"
            hand_poses = torch.tensor([[-0.5] * 12, [0.5] * 12])
            hand_scale = torch.arange(1, 13, dtype=torch.float32)
            hand_offset = torch.full((12,), 0.25)
            np.savez(
                codebook, hand_prototypes=hand_poses.numpy(),
                hand_normalizer_scale=hand_scale.numpy(), hand_normalizer_offset=hand_offset.numpy(),
                task_name="pick_apple_messy", train_source_episodes=[0], val_source_episodes=[],
            )
            arms = torch.stack((torch.zeros(7), torch.arange(7, dtype=torch.float32)))
            actions = torch.cat((arms, (hand_poses - hand_offset) / hand_scale), dim=-1)
            path = root / "demos.zarr"
            store = zarr.open_group(str(path), mode="w")
            store.attrs.update(task_name="pick_apple_messy", action_space="joint", dt=0.05)
            store["meta/episode_ends"] = [2]
            store["data/action"] = store["data/joint_state"] = actions.numpy()
            store["data/rgb"] = np.zeros((2, 28, 28, 3), dtype=np.uint8)
            store["data/point_cloud"] = np.ones((2, 4, 3), dtype=np.float32)
            store["data/camera_intrinsic"] = np.tile(np.eye(3, dtype=np.float32).ravel(), (2, 1))
            store["data/camera_extrinsic"] = np.tile(np.eye(4, dtype=np.float32)[:3].ravel(), (2, 1))

            cfg = load_config("dqrise", [
                f"zarr_path={path}", f"initialization.codebook={codebook}", "initialization.rgb=null",
                "horizon=2", "n_obs_steps=1", "n_action_steps=1", "agent.n_layers=1", "agent.hidden_dim=16",
                "~agent.rgb_backbone_config",
                (
                    "+agent.rgb_backbone_config={tune_mode:full,image_size:[28,28],architecture:"
                    "{model_type:dinov2,hidden_size:16,intermediate_size:32,num_hidden_layers:1,"
                    "num_attention_heads:2,image_size:28,patch_size:14}}"
                ),
            ])
            dataset, dims, _ = build_dataset(cfg)
            policy = DQRISE.build_for_training(cfg, dataset, dims)
            self.assertEqual(cfg.agent.num_codes, len(hand_poses))
            torch.testing.assert_close(policy.normalizer["action"].scale[7:], hand_scale)
            torch.testing.assert_close(policy.normalizer["action"].offset[7:], hand_offset)
            encoded = policy._encode_actions(actions)
            torch.testing.assert_close(encoded, torch.tensor([[0.0] + [-1.0] * 7, [0.0] + [1.0] * 7]))
            torch.testing.assert_close(policy._decode_actions(encoded), actions)

    def test_hand_query_foresight_keeps_future_observation_in_its_episode(self):
        with TemporaryDirectory() as directory:
            store = zarr.open_group(directory, mode="w")
            store.attrs.update(task_name="pick_apple_messy", action_space="joint", dt=0.05)
            store["meta/episode_ends"] = [4, 9]
            frames: NDArray[np.float32] = np.arange(1, 10, dtype=np.float32)
            for field, shape in (
                ("action", (19,)), ("point_cloud", (4, 6)), ("eef_pose", (9,)),
                ("fingertip_xyz", (5, 3)), ("finger_tactile_force", (5, 3)),
            ):
                rows = frames.reshape((len(frames),) + (1,) * len(shape))
                store[f"data/{field}"] = np.broadcast_to(rows, (len(frames), *shape))

            for enabled in (False, True):
                with self.subTest(foresight_enabled=enabled):
                    cfg = load_config("hand_query_foresight", [
                        f"zarr_path={directory}", "horizon=4", "n_action_steps=2",
                        "dataset.augmentation_cfg=null", f"agent.foresight_enabled={str(enabled).lower()}",
                    ])
                    dataset, _, _ = build_dataset(cfg)
                    self.assertEqual(len(dataset), 5)
                    self.assertEqual(dataset.__getitems__([]), [])
                    batch = dataset.__getitems__([2, 1, 2])
                    second_episode = ([5, 5, 6, 7], 7)
                    first_episode = ([1, 2, 3, 4], 4)
                    for item, (actions, future_frame) in zip(batch, (second_episode, first_episode, second_episode)):
                        self.assertEqual(item["action"][:, 0].tolist(), actions)
                        self.assertEqual(item["obs"]["point_cloud"].shape, (2, 4, 3))
                        self.assertEqual(item["obs"]["finger_tactile_force"][:, 0, 0].tolist(), actions[:2])
                        if enabled:
                            self.assertEqual(item["future_obs"]["finger_tactile_force"][0, 0].item(), future_frame)
                        else:
                            self.assertNotIn("future_obs", item)

    def test_r3d_auxiliary_targets_use_agent_config(self):
        with TemporaryDirectory() as directory:
            store = zarr.open_group(directory, mode="w")
            store.attrs.update(task_name="pick_apple_messy", action_space="joint", dt=0.05)
            store["meta/episode_ends"] = [16]
            store["data/action"] = np.ones((16, 19), dtype=np.float32)
            store["data/action_ee"] = np.full((16, 10), 2, dtype=np.float32)
            store["data/joint_state"] = np.ones((16, 19), dtype=np.float32)
            store["data/point_cloud"] = np.ones((16, 32, 6), dtype=np.float32)
            for enabled in (False, True):
                with self.subTest(enabled=enabled):
                    cfg = load_config("r3d", [f"zarr_path={directory}", f"agent.use_aux_ee={str(enabled).lower()}"])
                    self.assertNotIn("use_aux_ee", cfg)
                    dataset, dims, _ = build_dataset(cfg)
                    expected = [1] * 19 + ([2] * 9 if enabled else [])
                    self.assertEqual((cfg.agent.action_dim, dims["action"]), (len(expected), len(expected)))
                    np.testing.assert_array_equal(dataset[0]["action"][0], expected)
                    np.testing.assert_array_equal(next(dataset.iter_normalization_data("action"))[0], expected)

    def test_patch_sampling_distinguishes_configuration_and_observation_errors(self):
        with self.assertRaisesRegex(ValueError, r"num_points \(3\) must be at least 4"):
            LocalPatchEncoder(num_points=3, num_patches=2, group_size=4)
        with self.assertRaisesRegex(InvalidObservationError, "requires at least 4 points, got 3"):
            sample_point_patches(torch.ones(1, 3, 3), num_patches=4, group_size=2)

    def test_shared_window_and_rgb_architecture_survive_checkpoint(self):
        with TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            path = Path(directory) / "demo.zarr"
            store = zarr.open_group(str(path), mode="w")
            store.attrs.update(task_name="pick_apple_messy", action_space="joint", dt=0.05)
            store["meta/episode_ends"] = [12]
            rng = np.random.default_rng(42)
            for field in ("action", "joint_state"):
                store[f"data/{field}"] = rng.normal(size=(12, 19)).astype(np.float32)
            store["data/rgb"] = rng.integers(0, 256, size=(12, 28, 28, 3), dtype=np.uint8)
            cfg = load_config("dp", [
                f"workspace.output_dir={run}", f"zarr_path={path}", "workspace.wandb_cfg=null",
                "training.device=cpu", "training.use_ema=false", "dataloader.num_workers=0",
                "dataloader.batch_size=2", "horizon=8", "n_obs_steps=3", "n_action_steps=2",
                "agent.down_dims=[16,32]", "agent.diffusion_step_embed_dim=16", "agent.num_inference_steps=2",
                "agent.rgb_backbone_name=dino", "~agent.rgb_backbone_config",
                (
                    "+agent.rgb_backbone_config={tune_mode:full,image_size:[28,28],architecture:"
                    "{model_type:dinov2,hidden_size:16,intermediate_size:32,num_hidden_layers:1,"
                    "num_attention_heads:2,image_size:28,patch_size:14}}"
                ),
            ])
            trainer = build_trainer(cfg)
            try:
                dataset = trainer.train_loader.dataset
                self.assertEqual((dataset.horizon, dataset.obs_horizon, dataset.pad_before, dataset.pad_after),
                                 (8, 3, 2, 1))
                self.assertNotIn("horizon", trainer.cfg.agent)
                self.assertNotIn("horizon", trainer.cfg.dataset)
                trainer.save_checkpoint()
                runtime = load_policy(run, device="cpu", seed=42)
                self.assertEqual((runtime.info.n_obs_steps, runtime.info.n_action_steps), (3, 2))
                self.assertEqual((runtime.info.weights, runtime.info.inference_steps), ("raw", 2))
                torch.testing.assert_close(trainer.model.state_dict(), runtime.agent.state_dict(), rtol=0, atol=0)
                obs = {key: value.unsqueeze(0) for key, value in dataset[0]["obs"].items()}
                outputs = [
                    policy.eval().predict_action(obs, generator=torch.Generator().manual_seed(42))["future_actions"]
                    for policy in (trainer.model, runtime.agent)
                ]
                torch.testing.assert_close(*outputs, rtol=0, atol=0)
                override = load_policy(run, device="cpu", inference_steps=3)
                self.assertEqual(override.info.inference_steps, 3)
                expected = runtime.agent.predict_action(
                    obs, inference_steps=3, generator=torch.Generator().manual_seed(42),
                )["future_actions"]
                overridden = override.agent.predict_action(
                    obs, generator=torch.Generator().manual_seed(42),
                )["future_actions"]
                torch.testing.assert_close(overridden, expected, rtol=0, atol=0)
                with self.assertRaisesRegex(InstantiationException, "must be at least 2"):
                    load_policy(run, device="cpu", inference_steps=1)
            finally:
                trainer.close()
