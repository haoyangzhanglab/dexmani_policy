"""CPU regression tests for the lightweight semantic point encoder."""

import unittest

import torch
import torch.nn.functional as F

from dexmani_policy.models.obs.fusion.semantic_point import SemanticPointFusion
from dexmani_policy.models.obs.rgb.vit import ViTEncoder


class SemanticPointFusionTest(unittest.TestCase):
    def test_residual_mask_and_gradients(self):
        fusion = SemanticPointFusion(image_channels=4, geometry_channels=3)
        geometry = torch.randn(1, 3, 3, requires_grad=True)
        rgb = torch.randn(1, 2, 2, 4, requires_grad=True)
        grid = torch.tensor([[[-0.5, -0.5], [0.0, 0.0], [0.5, 0.5]]])
        valid = torch.tensor([[True, False, True]])

        output = fusion(geometry, rgb, grid, valid)
        sampled = F.grid_sample(
            rgb.permute(0, 3, 1, 2), grid.unsqueeze(2),
            padding_mode="border", align_corners=False,
        ).squeeze(-1).transpose(1, 2)
        expected = geometry + torch.where(
            valid.unsqueeze(-1),
            0.1 * fusion.semantic_projection(fusion.rgb_norm(sampled)),
            0.0,
        )
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(output[:, 1], geometry[:, 1], rtol=0, atol=0)

        output.sum().backward()
        torch.testing.assert_close(geometry.grad, torch.ones_like(geometry))
        self.assertIsNotNone(rgb.grad)
        self.assertIsNotNone(fusion.semantic_gain.grad)
        self.assertTrue(torch.isfinite(rgb.grad).all())

    def test_bfloat16_preserves_geometry_dtype_and_invalid_tokens(self):
        fusion = SemanticPointFusion(image_channels=4, geometry_channels=3)
        geometry = torch.randn(1, 2, 3).bfloat16()
        rgb = torch.randn(1, 2, 2, 4).bfloat16()
        grid = torch.zeros(1, 2, 2)
        valid = torch.tensor([[True, False]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = fusion(geometry, rgb, grid, valid)
        self.assertEqual(output.dtype, geometry.dtype)
        self.assertTrue(torch.isfinite(output).all())
        torch.testing.assert_close(output[:, 1], geometry[:, 1], rtol=0, atol=0)


class ViTPatchFeaturesTest(unittest.TestCase):
    @torch.no_grad()
    def test_dinov3_uses_normalized_middle_and_final_patches(self):
        encoder = ViTEncoder(
            "dinov3",
            architecture={
                "model_name": "vit_small_patch16_dinov3",
                "img_size": 32,
                "embed_dim": 48,
                "depth": 2,
                "num_heads": 3,
            },
            tune_mode="freeze",
            image_size=(32, 32),
            image_mean=(0.485, 0.456, 0.406),
            image_std=(0.229, 0.224, 0.225),
            interpolation="bilinear",
        ).eval()
        rgb = torch.rand(1, 3, 32, 32)
        inputs = encoder.preprocess(rgb)
        final, (middle,) = encoder.backbone.forward_intermediates(
            inputs, indices=[0], norm=True, output_fmt="NLC",
        )
        final = final[:, encoder.num_prefix_tokens :]
        patches = encoder(rgb, return_patches=True)
        self.assertEqual(patches.shape, (1, 4, 48))
        torch.testing.assert_close(patches, (middle + final) * 0.5)
        # The non-spatial RGB encoder keeps its original final-layer pooling.
        torch.testing.assert_close(encoder(rgb), final.mean(dim=1))


if __name__ == "__main__":
    unittest.main()
