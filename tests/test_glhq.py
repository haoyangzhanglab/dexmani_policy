from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from dexmani_policy.agents.obs_encoder.glhq.attention import QKNormAttention
from dexmani_policy.agents.obs_encoder.glhq.encoder import GLHQObservationEncoder
from dexmani_policy.agents.obs_encoder.glhq.geometry import GeometryCrossAttention
from dexmani_policy.agents.obs_encoder.glhq.hand import HandKinematicQueryEncoder, PerFingerForceGate
from dexmani_policy.common.checkpoint import Checkpoint, save_checkpoint
from dexmani_policy.common.config import instantiate_policy
from dexmani_policy.deployment import load_policy
from dexmani_policy.training.config import load_config
from dexmani_policy.training.initialization import prepare_warm_start
from dexmani_policy.training.optimization import build_optimizer

MODALITIES = ["point_cloud", "eef_pose", "fingertip_xyz", "finger_tactile_force", "rgb", "joint_state"]


def without_modalities(*fields):
    deletions = {
        "rgb": ["~initialization.rgb", "~agent.encoder.rgb_backbone_name",
                "~agent.encoder.rgb_backbone_config", "~agent.encoder.rgb_resampler_config"],
        "joint_state": ["~agent.encoder.state_key", "~agent.encoder.state_dim", "~agent.encoder.state_hidden_dims"],
        "finger_tactile_force": ["~agent.encoder.tactile_hidden_dim", "~agent.encoder.tactile_force_scale",
                                 "~agent.encoder.tactile_residual_scale"],
    }
    overrides = []
    for field in fields:
        overrides.extend(deletions[field])
        overrides.append(f"~normalization.{field}")
    modalities = ",".join(field for field in MODALITIES if field not in fields)
    return [*overrides, f"dataset.sensor_modalities=[{modalities}]"]


def small_encoder_config(cfg):
    config = OmegaConf.to_container(cfg.agent.encoder, resolve=True)
    # A locally initialized tiny DINO keeps CPU regression tests independent of weight files.
    if "rgb_backbone_name" in config:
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
    return config


def observations():
    return {
        "point_cloud": torch.randn(4, 32, 3),
        "eef_pose": torch.randn(4, 9),
        "fingertip_xyz": torch.randn(4, 5, 3),
        "finger_tactile_force": torch.randn(4, 5, 3),
        "rgb": torch.randint(256, (4, 3, 28, 28), dtype=torch.uint8),
        "joint_state": torch.randn(4, 19),
    }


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
        scales = torch.tensor([0.05, 0.05, 0.12, 0.12]).view(1, 4, 1, 1)
        torch.testing.assert_close(prior[:, :4, 1:], -torch.log1p(d2[:, None, 1:] / scales.square()))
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

    def test_geometry_without_distance_prior(self):
        cfg = load_config("glhq", ["agent.encoder.geometry_attention_config.local_scales=[]"])
        geom = GeometryCrossAttention(24, qk_norm=True, **cfg.agent.encoder.geometry_attention_config)
        hand, scene = torch.randn(2, 6, 24), torch.randn(2, 8, 24)
        xyz, centers = torch.randn(2, 6, 3), torch.randn(2, 8, 3)
        with patch.object(geom, "distance_prior", wraps=geom.distance_prior) as prior:
            actual = geom(hand, xyz, torch.eye(3).expand(2, -1, -1), scene, centers)
            prior.assert_not_called()
        # With the learned bias initialized to zero, all heads use plain cross-attention.
        update = hand + geom.attention(geom.norm(hand), scene)
        torch.testing.assert_close(actual, update + geom.ffn(geom.ffn_norm(update)))
        actual.square().mean().backward()
        grad = geom.bias_mlp[-1].weight.grad
        self.assertTrue(grad.isfinite().all() and grad.abs().max() > 0)

    def test_modality_switches(self):
        for field in ("rgb", "joint_state", "finger_tactile_force"):
            with self.subTest(field=field):
                cfg = load_config("glhq", without_modalities(field))
                fields = [name for name in MODALITIES if name != field]
                self.assertEqual(list(cfg.dataset.sensor_modalities), fields)
                self.assertEqual(set(cfg.normalization), {"action", *fields})
                self.assertEqual("rgb" in cfg.initialization, "rgb" in fields)
                self.assertEqual("state_dim" in cfg.agent.encoder, "joint_state" in fields)
                encoder = GLHQObservationEncoder(n_obs_steps=2, **small_encoder_config(cfg))
                self.assertEqual(encoder.rgb_encoder is not None, "rgb" in fields)
                self.assertEqual(encoder.state_key is not None, "joint_state" in fields)
                self.assertEqual(encoder.tactile is not None, "finger_tactile_force" in fields)
                obs = observations()
                condition = encoder({key: obs[key] for key in fields})
                tokens = 6 + 8 * ("rgb" in fields) + ("joint_state" in fields)
                self.assertEqual(condition.shape, (2, 2 * tokens, 192))

    def test_attention_ablations(self):
        cfg = load_config("glhq", ["agent.encoder.qk_norm=false"])
        encoder = GLHQObservationEncoder(n_obs_steps=2, **small_encoder_config(cfg))
        for layer in encoder.modules():
            if isinstance(layer, QKNormAttention):
                self.assertIsInstance(layer.q_norm, torch.nn.Identity)
                self.assertIsInstance(layer.k_norm, torch.nn.Identity)

        cfg = load_config("glhq", ["agent.encoder.hand_coordination_config.depth=0"])
        encoder = GLHQObservationEncoder(n_obs_steps=2, **small_encoder_config(cfg))
        x = torch.randn(2, 6, 192)
        self.assertIs(encoder.coordination(x), x)

    def test_rgb_query_override(self):
        for queries, tokens in [(4, 22), (16, 46)]:
            cfg = load_config("glhq", [f"agent.encoder.rgb_resampler_config.num_queries={queries}"])
            encoder = GLHQObservationEncoder(n_obs_steps=2, **small_encoder_config(cfg))
            self.assertEqual(encoder(observations()).shape, (2, tokens, 192))

    def test_frame_major_encoder(self):
        encoder = GLHQObservationEncoder(n_obs_steps=2, **small_encoder_config(load_config("glhq"))).train()
        self.assertFalse(encoder.rgb_encoder.backbone.training)
        obs = observations()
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

    def test_policy_step_and_checkpoint(self):
        cfg = load_config("glhq", ["workspace.output_dir=/tmp/glhq-test", "agent.action_dim=19",
                                   "agent.backbone.hidden_dim=64", "agent.backbone.n_layers=1"])
        saved = OmegaConf.to_container(cfg, resolve=True)
        saved["agent"]["encoder"] = small_encoder_config(cfg)
        model = instantiate_policy(saved)
        obs = {key: value[:2].unsqueeze(0) for key, value in observations().items()}
        dims = {"action": 19, "point_cloud": 3, "eef_pose": 9, "fingertip_xyz": 15,
                "finger_tactile_force": 15, "rgb": 3, "joint_state": 19}
        saved["normalization_dims"] = dims
        model.configure_normalizer(dims, cfg.normalization)
        optimizer = build_optimizer(model, **cfg.optimizer)
        loss, _ = model({"obs": obs, "action": torch.randn(1, 16, 19)})
        self.assertTrue(loss.isfinite())
        loss.backward()
        output_weight = model.action_decoder.model.final_layer.ffn_final.fc2.weight
        before = output_weight.detach().clone()
        optimizer.step()
        self.assertFalse(torch.equal(output_weight, before))
        model.eval()

        expected = model.predict_action(obs, generator=torch.Generator().manual_seed(42))["future_actions"]
        self.assertEqual(expected.shape, (1, 15, 19))
        self.assertTrue(expected.isfinite().all())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "step.pt"
            saved.update(control_dt_s=0.05, data_processing=None)
            save_checkpoint(path, Checkpoint(1, model.state_dict(), optimizer.state_dict(), {}, saved))
            runtime = load_policy(path, weights="raw", device="cpu", seed=42)
            history = {key: value[0].numpy() for key, value in obs.items()}
            history["rgb"] = history["rgb"].transpose(0, 2, 3, 1)
            torch.testing.assert_close(torch.from_numpy(runtime.predict(history)), expected[0])

    def test_warm_start_across_modalities(self):
        full = load_config("glhq", ["workspace.output_dir=/tmp/glhq-test", "initialization.policy=test.pt"])
        lean = load_config("glhq", without_modalities("rgb", "joint_state"))
        # Only the effective configuration is read during warm-start preparation.
        saved = OmegaConf.to_container(lean, resolve=False)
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
