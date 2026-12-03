import unittest
from unittest.mock import patch

import torch

from dexmani_policy.agents.obs_encoder.hand_query import (
    GeometryAwareCrossAttention,
    GeometryAwareHandQueryObservationEncoder,
    HandKinematicQueryEncoder,
    PerFingerForceGate,
    rotation_6d_to_matrix,
)


class HandQueryEncoderTest(unittest.TestCase):
    def test_rotation_6d_uses_two_rotation_columns(self):
        rotation_6d = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        rotation = rotation_6d_to_matrix(rotation_6d)
        torch.testing.assert_close(rotation, torch.eye(3).unsqueeze(0))

    def test_hand_queries_keep_wrist_and_five_fingertips(self):
        encoder = HandKinematicQueryEncoder(channels=48)
        eef_pose = torch.tensor([[0.4, 0.1, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        fingertip_xyz = torch.randn(2, 5, 3)
        eef_pose = eef_pose.expand(2, -1)
        queries, anchors = encoder(eef_pose, fingertip_xyz)
        self.assertEqual(tuple(queries.shape), (2, 6, 48))
        self.assertEqual(tuple(anchors.shape), (2, 6, 3))
        torch.testing.assert_close(anchors[:, 0], eef_pose[:, :3])

    def test_zero_force_is_a_noop_and_force_never_modulates_wrist_query(self):
        gate = PerFingerForceGate(channels=48)
        queries = torch.randn(2, 6, 48)
        zero_force = torch.zeros(2, 5, 3)
        torch.testing.assert_close(gate(queries, zero_force), queries)

        force = torch.zeros(2, 5, 3)
        force[:, 2] = torch.tensor([0.4, -0.2, 0.1])
        modulated = gate(queries, force)
        torch.testing.assert_close(modulated[:, 0], queries[:, 0])
        for finger_index in (0, 1, 3, 4):
            torch.testing.assert_close(modulated[:, finger_index + 1], queries[:, finger_index + 1])
        self.assertFalse(torch.allclose(modulated[:, 3], queries[:, 3]))

    def test_geometry_attention_consumes_intermediate_scene_features(self):
        attention = GeometryAwareCrossAttention(
            channels=48,
            num_heads=8,
            num_scene_features=3,
        )
        queries = torch.randn(2, 6, 48, requires_grad=True)
        hand_xyz = torch.randn(2, 6, 3)
        scene_xyz = torch.randn(2, 16, 3)
        scene_features = tuple(torch.randn(2, 16, 48) for _ in range(3))
        output = attention(queries, hand_xyz, scene_features, scene_xyz)
        self.assertEqual(tuple(output.shape), (2, 6, 48))
        self.assertTrue(torch.isfinite(output).all())
        output.square().mean().backward()
        self.assertIsNotNone(queries.grad)

    def test_full_encoder_returns_six_tokens_per_observation_frame(self):
        def sample_patches(xyz, num_patches, group_size, *args, **kwargs):
            centers = xyz[:, :num_patches].contiguous()
            neighbors = torch.cdist(centers, xyz).topk(
                group_size, dim=-1, largest=False,
            ).indices
            return centers, neighbors

        encoder = GeometryAwareHandQueryObservationEncoder(
            pc_dim=3,
            num_points=16,
            n_obs_steps=2,
            pc_encoder_config={
                "channels": 48,
                "local_hidden_dim": 16,
                "num_patches": 8,
                "group_size": 8,
                "depth": 2,
                "num_heads": 8,
                "mlp_ratio": 2.0,
                "geometry_scale": 0.1,
                "rope_scale": 0.05,
                "rope_base": 100.0,
            },
            geometry_num_heads=8,
        )
        batch_frames = 4
        eef_pose = torch.zeros(batch_frames, 9)
        eef_pose[:, 3:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        observations = {
            "point_cloud": torch.randn(batch_frames, 16, 3),
            "eef_pose": eef_pose,
            "fingertip_xyz": torch.randn(batch_frames, 5, 3),
            "finger_tactile_force": torch.randn(batch_frames, 5, 3),
        }
        with patch(
            "dexmani_policy.agents.obs_encoder.pointcloud.point_transformer.sample_point_patches",
            side_effect=sample_patches,
        ):
            output = encoder(observations)
        self.assertEqual(tuple(output.shape), (2, 12, 48))
        output.square().mean().backward()
        self.assertIsNotNone(encoder.tactile_gate.force_encoder[0].weight.grad)


if __name__ == "__main__":
    unittest.main()
