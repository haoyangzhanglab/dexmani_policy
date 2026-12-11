import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from dexmani_policy.agents.obs_encoder.glhq.attention import SelfAttentionBlock
from dexmani_policy.agents.obs_encoder.glhq.encoder import GLHQObservationEncoder
from dexmani_policy.training.config import load_config


class TestGLHQ(unittest.TestCase):
    def test_ablation_config(self):
        cfg = load_config("glhq")
        self.assertIs(cfg.training.use_bfloat16, False)
        encoder = cfg.agent.encoder
        self.assertEqual(encoder.geometry_attention_config.geometry_frame, "base")
        self.assertNotIn("local_scales", encoder.geometry_attention_config)
        self.assertEqual(encoder.hand_coordination_config.depth, 0)

    @torch.no_grad()
    def test_geometry_features_and_attention_mask(self):
        cfg = load_config("glhq")
        encoder = GLHQObservationEncoder(cfg.n_obs_steps, **dict(cfg.agent.encoder, rgb_backbone_name=None))
        geometry = encoder.geometry
        # Same metric coordinates, with a quarter turn around the wrist Z axis in sample 2.
        rotations = torch.tensor([[1., 0., 0., 0., 1., 0.], [0., 1., 0., -1., 0., 0.]])
        wrist_xyz = torch.rand(1, 3).expand(2, -1)
        tips = torch.rand(1, 5, 3).expand(2, -1, -1)
        hand, hand_xyz = encoder.kinematics(torch.cat((wrist_xyz, rotations), dim=-1), tips)
        self.assertFalse(torch.equal(hand[0], hand[1]))
        scene, scene_xyz = torch.randn(2, 128, 192), torch.rand(1, 128, 3).expand(2, -1, -1)
        offset = scene_xyz[:, None] - torch.cat((wrist_xyz[:, None], tips), dim=1)[:, :, None]
        scale = cfg.agent.encoder.geometry_attention_config.geometry_scale
        frequencies = (torch.pi / scale) * 2.0 ** torch.arange(4)
        angles = offset.unsqueeze(-1) * frequencies
        expected = torch.cat(
            (offset, angles.sin().flatten(-2), angles.cos().flatten(-2), offset.norm(dim=-1, keepdim=True) / scale),
            dim=-1,
        )
        last = geometry.bias_mlp[-1]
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
            expected_mask = geometry.bias_mlp(expected).permute(0, 3, 1, 2)
            with patch.object(geometry.bias_mlp, "forward", wraps=geometry.bias_mlp.forward) as mlp:
                geometry(hand, hand_xyz, scene, scene_xyz)
                torch.testing.assert_close(mlp.call_args.args[0], expected)
                torch.testing.assert_close(sdpa.call_args.kwargs["attn_mask"], expected_mask)

    def test_coordination_depth(self):
        cfg = load_config("glhq")
        encoder_cfg = dict(cfg.agent.encoder, rgb_backbone_name=None)
        encoder = GLHQObservationEncoder(cfg.n_obs_steps, **encoder_cfg)
        self.assertIsInstance(encoder.coordination, nn.Sequential)
        self.assertEqual(len(encoder.coordination), 0)
        self.assertEqual(list(encoder.coordination.parameters()), [])
        hand = torch.randn(2, 6, 192)
        self.assertIs(encoder.coordination(hand), hand)
        self.assertIsInstance(encoder.hand_norm, nn.LayerNorm)

        encoder_cfg["hand_coordination_config"] = dict(encoder_cfg["hand_coordination_config"], depth=1)
        enabled = GLHQObservationEncoder(cfg.n_obs_steps, **encoder_cfg)
        self.assertEqual(len(enabled.coordination), 1)
        self.assertIsInstance(enabled.coordination[0], SelfAttentionBlock)
