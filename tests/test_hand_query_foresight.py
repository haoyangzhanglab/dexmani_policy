import unittest
from copy import deepcopy
from tempfile import TemporaryDirectory

import numpy as np
import torch
import zarr
from numpy.typing import NDArray

from dexmani_policy.common.config import instantiate_policy
from dexmani_policy.training.config import load_config
from dexmani_policy.training.data import build_dataset
from dexmani_policy.training.optimization import build_optimizer


class HandQueryForesightTest(unittest.TestCase):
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

            for enabled, query in ((False, 0.05), (True, 0.05), (True, 0)):
                with self.subTest(foresight_enabled=enabled, query=query):
                    cfg = load_config("hand_query_foresight", [
                        f"zarr_path={directory}", "horizon=4", "n_action_steps=2",
                        "dataset.augmentation_cfg=null", f"agent.foresight_enabled={str(enabled).lower()}",
                        f"agent.foresight_loss_weight={query}", "agent.foresight_force_loss_weight=0.1",
                    ])
                    dataset, _, _ = build_dataset(cfg)
                    self.assertEqual(len(dataset), 5)
                    self.assertEqual(dataset.__getitems__([]), [])
                    for key in dataset.sensor_modalities:
                        future = enabled and (query > 0 or key == "finger_tactile_force")
                        self.assertEqual(tuple(dataset.sampler.fields[key][1]), (0, 1, 3) if future else (0, 1))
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

    def test_active_losses_and_gradients(self):
        cfg = load_config("hand_query_foresight", [
            "horizon=4", "n_action_steps=2", "agent.action_dim=19", "agent.num_points=8",
            "agent.pc_encoder_config.num_patches=4", "agent.pc_encoder_config.group_size=4",
            "agent.pc_encoder_config.channels=48", "agent.pc_encoder_config.depth=1",
            "agent.hidden_dim=32", "agent.n_layers=1", "agent.action_repeat=1",
        ])
        dims = {"action": 19, "point_cloud": 3, "eef_pose": 9, "fingertip_xyz": 15, "finger_tactile_force": 15}
        obs = {key: torch.randn(2, 2, *shape) for key, shape in (
            ("point_cloud", (8, 3)), ("eef_pose", (9,)), ("fingertip_xyz", (5, 3)), ("finger_tactile_force", (5, 3)),
        )}
        future = {key: torch.randn_like(value[:, 0]) for key, value in obs.items()}
        for enabled, query, force in ((False, 0.05, 0.1), (True, 0.05, 0), (True, 0.05, 0.1), (True, 0, 0.1)):
            with self.subTest(enabled=enabled, query=query, force=force):
                cfg.agent.foresight_enabled = enabled
                cfg.agent.foresight_loss_weight = query
                cfg.agent.foresight_force_loss_weight = force
                model = instantiate_policy(cfg)
                model.configure_normalizer(dims, cfg.normalization)
                self.assertEqual(model.future_query_predictor is not None, enabled)
                self.assertEqual(model.requires_ema_for_loss, enabled and query > 0)
                self.assertEqual(model.future_force_head is not None, enabled and force > 0)
                ema = deepcopy(model).eval() if model.requires_ema_for_loss else None
                batch = {"obs": obs, "action": torch.randn(2, 4, 19)}
                if enabled:
                    batch["future_obs"] = future if query else {"finger_tactile_force": future["finger_tactile_force"]}
                optimizer = build_optimizer(model, **cfg.optimizer)
                # The zero-initialized force head begins passing gradients to the predictor on step two.
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    loss, metrics = model(batch, ema_agent=ema)
                    loss.backward()
                    optimizer.step()
                self.assertEqual("loss_fq" in metrics, enabled and query > 0)
                self.assertEqual("loss_force" in metrics, enabled and force > 0)
                if enabled:
                    self.assertGreater(model.future_query_predictor.residual[-1].weight.grad.abs().sum().item(), 0)
                if ema is not None:
                    self.assertTrue(all(p.grad is None for p in ema.parameters()))
