import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import zarr

from dexmani_policy.deployment import load_policy
from dexmani_policy.training.config import load_config
from dexmani_policy.training.resume import prepare_resume
from dexmani_policy.training.trainer import build_trainer


class DQRISETest(unittest.TestCase):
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

            run = root / "run"
            cfg = load_config("dqrise", [
                f"workspace.output_dir={run}", "workspace.wandb_cfg=null", "training.device=cpu",
                "training.use_ema=false", "training.lr_warmup_steps=0", "training.loop.total_train_steps=2",
                "dataloader.num_workers=0", "dataloader.batch_size=1",
                "agent.pc_encoder_config.num_patches=2", "agent.pc_encoder_config.group_size=2",
                f"zarr_path={path}", f"initialization.codebook={codebook}", "initialization.rgb=null",
                "horizon=2", "n_obs_steps=1", "n_action_steps=1", "agent.n_layers=1", "agent.hidden_dim=16",
                "~agent.rgb_backbone_config",
                (
                    "+agent.rgb_backbone_config={tune_mode:full,image_size:[28,28],architecture:"
                    "{model_type:dinov2,hidden_size:16,intermediate_size:32,num_hidden_layers:1,"
                    "num_attention_heads:2,image_size:28,patch_size:14}}"
                ),
            ])
            with closing(build_trainer(cfg)) as trainer:
                trainer.train(max_updates=1)
                policy = trainer.model
                self.assertEqual(trainer.cfg.agent.num_codes, len(hand_poses))
            self.assertEqual((policy.action_dim, policy.decoder_action_dim), (19, 8))
            torch.testing.assert_close(policy.normalizer["action"].scale[7:], hand_scale)
            torch.testing.assert_close(policy.normalizer["action"].offset[7:], hand_offset)
            encoded = policy._encode_actions(actions)
            torch.testing.assert_close(encoded, torch.tensor([[0.0] + [-1.0] * 7, [0.0] + [1.0] * 7]))
            torch.testing.assert_close(policy._decode_actions(encoded), actions)

            codebook.unlink()
            with closing(load_policy(run, device="cpu")) as runtime:
                torch.testing.assert_close(runtime.agent.state_dict(), policy.state_dict(), rtol=0, atol=0)
            resumed = prepare_resume(run)
            assert resumed is not None
            with closing(resumed):
                self.assertEqual(resumed.global_step, 1)
                torch.testing.assert_close(resumed.model.state_dict(), policy.state_dict(), rtol=0, atol=0)
                resumed.train()
                self.assertEqual(resumed.global_step, 2)

            cfg.initialization.policy = str(run / "checkpoints/latest.pt")
            cfg.workspace.output_dir = str(root / "warm")
            with self.assertRaisesRegex(ValueError, "initialization.codebook"):
                build_trainer(cfg)
            cfg.initialization.codebook = None
            cfg.agent.num_inference_steps = 3
            with closing(build_trainer(cfg)) as warm:
                self.assertEqual(warm.global_step, 0)
                self.assertEqual(warm.cfg.agent.num_codes, len(hand_poses))
                self.assertEqual(warm.model.action_decoder.num_inference_steps, 3)
                self.assertFalse(warm.optimizer.state)
                torch.testing.assert_close(warm.model.hand_codebook.hand_prototypes, hand_poses)
                torch.testing.assert_close(warm.model.normalizer["action"].state_dict(),
                                           policy.normalizer["action"].state_dict(), rtol=0, atol=0)
