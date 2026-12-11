from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from dexmani_policy.agents.obs_encoder.glhq.attention import QKNormAttention
from dexmani_policy.agents.obs_encoder.glhq.encoder import GLHQObservationEncoder
from dexmani_policy.agents.obs_encoder.glhq.geometry import GeometryCrossAttention
from dexmani_policy.agents.obs_encoder.glhq.hand import (
    HandKinematicQueryEncoder,
    PerFingerForceGate,
)
from dexmani_policy.training.config import load_config
from dexmani_policy.training.initialization import prepare_warm_start


class TestGLHQ(TestCase):
    def test_attention(self):
        layer = QKNormAttention(24, 4)
        for batch, nq, nk in [(1, 3, 3), (2, 4, 9)]:
            x = torch.randn(batch, nq, 24, requires_grad=True)
            context = None if nq == nk else torch.randn(batch, nk, 24, requires_grad=True)
            bias = torch.randn(1, 4, 1, nk, requires_grad=True)
            actual = layer(x, context, bias)
            q = layer.q_norm(layer.query(x).reshape(batch, nq, 4, 6).transpose(1, 2))
            k, v = layer.kv(x if context is None else context).reshape(batch, nk, 2, 4, 6).unbind(2)
            scores = q @ layer.k_norm(k.transpose(1, 2)).transpose(-1, -2) / 6**0.5
            result = (scores + bias).softmax(-1) @ v.transpose(1, 2)
            torch.testing.assert_close(actual, layer.output(result.transpose(1, 2).flatten(2)))
            actual.square().mean().backward()
            for tensor in [x, bias] + ([] if context is None else [context]):
                self.assertTrue(tensor.grad.isfinite().all() and tensor.grad.abs().max() > 0)

    def test_hand_geometry(self):
        cfg = load_config("glhq").agent.encoder
        geom = GeometryCrossAttention(192, qk_norm=True, **cfg.geometry_attention_config)
        d2 = torch.tensor([0.0, 0.01, 1.0]).expand(2, 6, 3)
        prior = geom.distance_prior(d2)
        self.assertEqual(prior[:, 4:].count_nonzero(), 0)
        self.assertEqual(prior[:, :, 0].count_nonzero(), 0)
        self.assertTrue((prior[:, :4, 1:].diff(dim=-1) < 0).all())
        self.assertEqual(geom.bias_mlp(torch.randn(2, 6, 3, 28)).count_nonzero(), 0)

        kin = HandKinematicQueryEncoder(24)
        pose = torch.tensor([[0.1, 0.2, 0.3, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0]])
        tips = torch.rand(1, 5, 3)
        queries, xyz, rotation = kin(pose, tips)
        delta = tips - pose[:, None, :3]
        torch.testing.assert_close(
            delta @ rotation, torch.stack((delta[..., 1], -delta[..., 0], delta[..., 2]), -1)
        )
        torch.testing.assert_close(xyz[:, 1:], tips)
        gate = PerFingerForceGate(24)
        forces = torch.zeros_like(tips)
        self.assertTrue(torch.equal(gate(queries, forces), queries))
        forces[:, 2] = 1
        changed = (gate(queries, forces) != queries).any(-1)
        self.assertEqual(changed.tolist(), [[False, False, False, True, False, False]])

    def test_modality_switches(self):
        cfg = load_config(
            "glhq",
            [
                "glhq_rgb=off",
                "glhq_tactile=off",
                "glhq_state=off",
                "agent.encoder.hand_coordination_config.depth=0",
            ],
        )
        self.assertEqual(list(cfg.dataset.sensor_modalities), ["point_cloud", "eef_pose", "fingertip_xyz"])
        self.assertEqual(set(cfg.normalization), set(cfg.dataset.sensor_modalities) | {"action"})
        self.assertNotIn("rgb", cfg.initialization)
        self.assertNotIn("state_dim", cfg.agent.encoder)
        encoder = GLHQObservationEncoder(n_obs_steps=2, **cfg.agent.encoder)
        self.assertIsNone(encoder.rgb_encoder)
        self.assertIsNone(encoder.tactile)
        x = torch.randn(2, 6, 192)
        self.assertIs(encoder.coordination(x), x)

    def test_frame_major_encoder(self):
        # A tiny, locally initialized DINO exercises the image path without a weight file.
        config = OmegaConf.to_container(load_config("glhq").agent.encoder, resolve=True)
        config["state_dim"] = 19
        config["rgb_backbone_config"].update(
            image_size=[28, 28],
            architecture={
                "model_type": "dinov2",
                "image_size": 28,
                "patch_size": 14,
                "hidden_size": 24,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
            },
        )
        config["pc_encoder_config"].update(num_patches=8, group_size=4)
        encoder = GLHQObservationEncoder(n_obs_steps=2, **config).train()
        self.assertFalse(encoder.rgb_encoder.backbone.training)
        obs = {
            "point_cloud": torch.randn(4, 32, 3),
            "eef_pose": torch.randn(4, 9),
            "fingertip_xyz": torch.randn(4, 5, 3),
            "finger_tactile_force": torch.randn(4, 5, 3),
            "rgb": torch.randint(256, (4, 3, 28, 28), dtype=torch.uint8),
            "joint_state": torch.randn(4, 19),
        }
        parts = []

        def capture(module, inputs, output):
            parts.append(output.reshape(4, -1, 192))

        for branch in (encoder.hand_norm, encoder.resampler, encoder.state_norm):
            branch.register_forward_hook(capture)
        condition = encoder(obs)
        self.assertEqual(condition.shape, (2, 30, 192))
        self.assertEqual([x.size(1) for x in parts], [6, 8, 1])
        expected = torch.cat([x + e for x, e in zip(parts, encoder.type_embeddings)], dim=1)
        torch.testing.assert_close(condition.reshape(4, 15, 192), expected)
        (condition * torch.randn_like(condition)).mean().backward()
        for weight in (
            encoder.resampler.queries,
            encoder.geometry.attention.query.weight,
            encoder.tactile.force_projection.weight,
            encoder.state_encoder.mlp[0].weight,
        ):
            self.assertTrue(weight.grad.isfinite().all() and weight.grad.abs().max() > 0)
        self.assertTrue(all(p.grad is None for p in encoder.rgb_encoder.backbone.parameters()))

    def test_warm_start_across_modalities(self):
        full = load_config("glhq", ["workspace.output_dir=/tmp/glhq-test", "initialization.policy=test.pt"])
        lean = load_config("glhq", ["glhq_rgb=off", "glhq_state=off"])
        # Only the effective configuration is read during warm-start preparation.
        saved = OmegaConf.to_container(lean, resolve=False)
        saved["dataset"]["sensor_modalities"] = list(lean.dataset.sensor_modalities)
        with patch(
            "dexmani_policy.training.initialization.load_checkpoint",
            return_value=SimpleNamespace(effective_config=saved),
        ):
            prepare_warm_start(full)
        OmegaConf.resolve(full)
        self.assertEqual(full.dataset.sensor_modalities, lean.dataset.sensor_modalities)
        self.assertEqual(set(full.normalization), {"action", *lean.dataset.sensor_modalities})
        self.assertNotIn("rgb_backbone_name", full.agent.encoder)
        self.assertNotIn("state_dim", full.agent.encoder)
