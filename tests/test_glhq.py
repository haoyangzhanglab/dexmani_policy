import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from dexmani_policy.agents.obs_encoder.hand_query import (
    GeometryAwareHandQueryObservationEncoder,
)
from dexmani_policy.common.config import instantiate_policy
from dexmani_policy.training.config import load_config


class TestGLHQ(unittest.TestCase):
    def test_shared_config(self) -> None:
        hq, glhq = map(load_config, ("hand_query", "glhq"))
        for key in ("training", "optimizer", "ema", "dataloader", "env_runner"):
            self.assertEqual(glhq[key], hq[key])
        self.assertFalse(glhq.training.use_bfloat16)
        self.assertEqual(glhq.agent.backbone, hq.agent.backbone)
        self.assertEqual(glhq.agent.decoder, hq.agent.decoder)
        for key, value in hq.agent.encoder.items():
            self.assertEqual(glhq.agent.encoder[key], value)
        self.assertEqual(glhq.dataset.augmentation_cfg, hq.dataset.augmentation_cfg)
        self.assertEqual(
            list(glhq.dataset.sensor_modalities), [*hq.dataset.sensor_modalities, "rgb", glhq.agent.encoder.state_key],
        )
        glhq.agent.encoder.state_key = "proprio"
        self.assertIn("proprio", glhq.dataset.sensor_modalities)

    @torch.no_grad()
    def test_geometry_features_and_attention_mask(self) -> None:
        cfg = load_config("hand_query")
        encoder = GeometryAwareHandQueryObservationEncoder(**cfg.agent.encoder)
        geometry = encoder.geometry_attention
        # Same metric coordinates, with a quarter turn around the wrist Z axis in sample 2.
        rotations = torch.tensor([[1., 0., 0., 0., 1., 0.], [0., 1., 0., -1., 0., 0.]])
        wrist_xyz = torch.rand(1, 3).expand(2, -1)
        tips = torch.rand(1, 5, 3).expand(2, -1, -1)
        hand, hand_xyz = encoder.hand_encoder(torch.cat((wrist_xyz, rotations), dim=-1), tips)
        self.assertFalse(torch.equal(hand[0], hand[1]))
        scene = tuple(torch.randn(2, 128, 192) for _ in range(cfg.agent.encoder.pc_encoder_config.depth + 1))
        scene_xyz = torch.rand(1, 128, 3).expand(2, -1, -1)
        offset = scene_xyz[:, None] - torch.cat((wrist_xyz[:, None], tips), dim=1)[:, :, None]
        scale = cfg.agent.encoder.geometry_scale
        frequencies = (torch.pi / scale) * 2.0 ** torch.arange(4)
        angles = offset.unsqueeze(-1) * frequencies
        expected = torch.cat(
            (offset, angles.sin().flatten(-2), angles.cos().flatten(-2), offset.norm(dim=-1, keepdim=True) / scale),
            dim=-1,
        )
        last = geometry.geometry_bias[-1]
        self.assertEqual(torch.count_nonzero(last.weight).item(), 0)
        self.assertEqual(torch.count_nonzero(last.bias).item(), 0)

        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
            output = geometry(hand, hand_xyz, scene, scene_xyz)
            mask = sdpa.call_args.kwargs["attn_mask"]
            self.assertEqual(output.shape, hand.shape)
            self.assertEqual(mask.shape, (2, 8, 6, 128))
            self.assertEqual(torch.count_nonzero(mask).item(), 0)

            # A nonzero projection makes the rotation check meaningful after initialization.
            last.weight.normal_()
            expected_mask = geometry.geometry_bias(expected).permute(0, 3, 1, 2)
            with patch.object(geometry.geometry_bias, "forward", wraps=geometry.geometry_bias.forward) as mlp:
                geometry(hand, hand_xyz, scene, scene_xyz)
                torch.testing.assert_close(mlp.call_args.args[0], expected)
                torch.testing.assert_close(sdpa.call_args.kwargs["attn_mask"], expected_mask)

    @torch.no_grad()
    def test_multimodal_tokens_match_hand_query(self) -> None:
        # Exercise both policy targets without external weights or a full-size action decoder.
        small_policy = ["agent.action_dim=19", "agent.backbone.n_layers=1", "agent.backbone.hidden_dim=64"]
        hand_query = instantiate_policy(load_config("hand_query", small_policy)).eval()
        glhq = load_config("glhq", [
            *small_policy, "agent.encoder.rgb_backbone_config.image_size=[28,28]",
            ("+agent.encoder.rgb_backbone_config.architecture="
             "{model_type:dinov2,hidden_size:48,num_hidden_layers:1,num_attention_heads:4}"),
        ])
        policy = instantiate_policy(glhq).eval()
        encoder = policy.obs_encoder
        # Exercise a learned, nonzero geometry bias as well as ordinary attention.
        hand_query.obs_encoder.geometry_attention.geometry_bias[-1].weight.normal_()
        for name, module in hand_query.obs_encoder.named_children():
            shared = getattr(encoder, name)
            self.assertIs(type(shared), type(module))
            shared.load_state_dict(module.state_dict())

        batch, steps = 2, glhq.n_obs_steps
        frames = batch * steps
        obs = {
            "point_cloud": torch.randn(batch, steps, 256, 3),
            "eef_pose": torch.randn(batch, steps, 9),
            "fingertip_xyz": torch.randn(batch, steps, 5, 3),
            "finger_tactile_force": torch.randn(batch, steps, 5, 3),
            "rgb": torch.randint(256, (batch, steps, 3, 28, 28), dtype=torch.uint8),
            "joint_state": torch.randn(batch, steps, 19),
        }
        tokens = policy.encode_obs(obs)
        self.assertEqual(tokens.shape, (batch, 30, 192))
        hand, rgb, state = tokens.reshape(frames, 15, 192).split((6, 8, 1), dim=1)
        torch.testing.assert_close(hand, hand_query.encode_obs(obs).reshape(frames, 6, 192), rtol=0, atol=0)
        images = encoder.image_processor.process_images(obs["rgb"].flatten(0, 1))
        rgb_expected = encoder.resampler(encoder.rgb_encoder(images, return_patches=True))
        state_expected = encoder.state_norm(encoder.state_encoder(obs["joint_state"].flatten(0, 1))).unsqueeze(1)
        torch.testing.assert_close(rgb, rgb_expected + encoder.type_embeddings[0])
        torch.testing.assert_close(state, state_expected + encoder.type_embeddings[1])
