import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.agents.hand_prior.codebook import (
    DQ_RISE_EXPORT,
    XHAND_EXPORT,
    load_codebook,
)
from dexmani_policy.agents.hand_prior.vqvae import HandVQVAE
from dexmani_policy.datasets.split import split_episodes
from dexmani_policy.training.pretrain.hand_prior.codebook import export_codebook
from dexmani_policy.training.pretrain.hand_prior.vqvae import score_xhand_table


class HandCodebookTest(unittest.TestCase):
    @torch.no_grad()
    def test_export_and_scalar_lookup_in_both_joint_metrics(self):
        model = HandVQVAE(12, [1.0] * 12, latent_dim=2, hidden_dim=2, codebook_size=2, num_layers=1)
        model.quantizer.layers[0].embed.copy_(torch.tensor([[0.0, 0.0], [2.0, 0.25]]))
        model.quantizer.layers[1].embed.copy_(torch.tensor([[0.0, 0.0], [0.0, 1.0]]))
        model.quantizer.layer_weights.copy_(torch.tensor([0.25, 0.75]).log())
        model.decoder[0].weight.copy_(torch.eye(2))
        model.decoder[2].weight.zero_()
        model.decoder[2].weight[:2].copy_(torch.eye(2))
        scale, offset = torch.ones(12), torch.zeros(12)
        scale[:2] = torch.tensor([8.0, 0.125])
        offset[1] = 0.25
        checkpoint = {
            "model_config": model.model_config, "model_state_dict": model.state_dict(),
            "normalizer_state_dict": {"fields.hand.scale": scale, "fields.hand.offset": offset},
            "hand_bounds": torch.stack((-torch.ones(12), torch.ones(12))),
            "epoch": 1, "task_name": "test",
            "training_data": {"train_source_episodes": [0], "val_source_episodes": [1]},
        }
        for mode, weights in ((DQ_RISE_EXPORT, (0.5, 0.5)), (XHAND_EXPORT, (0.25, 0.75))):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                source, dest = Path(directory) / "vq.pt", Path(directory) / "poses.npz"
                torch.save({**checkpoint, "codebook_export": mode}, source)
                self.assertEqual(export_codebook(source, dest), 4)
                book, affine = load_codebook(dest)

                # The second joint dominates PC1 in radians. Its four positions are strictly ordered.
                a, b = weights
                normalized = torch.zeros(4, 12)
                normalized[:, :2] = torch.tensor([[0, 0], [2*a, a/4], [0, b], [2*a, a/4+b]])
                radians = (normalized - offset) / scale
                actual = (book.sorted_hand_poses - affine["offset"]) / affine["scale"]
                torch.testing.assert_close(actual, radians)
                torch.testing.assert_close(book.sorted_hand_poses, radians if mode == XHAND_EXPORT else normalized)
                ranks = book.encode(book.sorted_hand_poses).squeeze(-1)
                torch.testing.assert_close(ranks, torch.linspace(-1, 1, 4))
                torch.testing.assert_close(book.decode(ranks), book.sorted_hand_poses)
                # Same physical hand target, different nearest row in the two labeling metrics.
                target = radians[0].clone()
                target[0], target[1] = radians[1, 0], radians[0, 1]
                rank = book.encode(target * affine["scale"] + affine["offset"]).item()
                self.assertAlmostEqual(rank, -1.0 if mode == XHAND_EXPORT else -1.0 / 3)

    def test_xhand_mae_weights_each_validation_frame_equally(self):
        poses = torch.zeros(2, 12)
        poses[1, 0] = 1
        targets = poses[[0, 0, 0, 1]]
        targets[-1, 1] = 0.6
        metrics = score_xhand_table(poses, targets)
        self.assertEqual(metrics["val_used_codes"], 2)
        self.assertAlmostEqual(metrics["val_mae_rad"], 0.6 / (4 * 12))

    def test_vq_holdout_shares_policy_budget_without_splitting_a_demonstration(self):
        sources = np.array([4, 1, 1, 8, 6, 4, 3, 5, 8, 2, 9])
        fit, val = split_episodes(sources, seed=42, max_train_episodes=3, val_episodes=2, val_after_train=True)
        policy, _ = split_episodes(sources, seed=42, max_train_episodes=5)
        np.testing.assert_array_equal(fit | val, policy)
        self.assertEqual(len(set(sources[fit])), 3)
        self.assertEqual(len(set(sources[val])), 2)
        self.assertTrue(set(sources[fit]).isdisjoint(sources[val]))

    def test_unsupported_table_is_rejected_before_use(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "poses.npz"
            np.savez(path, codebook_export="unsupported")
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                load_codebook(path)
