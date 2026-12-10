from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import zarr
from hydra.errors import InstantiationException

from dexmani_policy.deployment import load_policy
from dexmani_policy.training.config import load_config
from dexmani_policy.training.trainer import build_trainer


class TrainingConfigTest(unittest.TestCase):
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
                "+agent.rgb_backbone_config={tune_mode:full,image_size:[28,28],architecture:"
                "{model_type:dinov2,hidden_size:16,intermediate_size:32,num_hidden_layers:1,"
                "num_attention_heads:2,image_size:28,patch_size:14}}",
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
