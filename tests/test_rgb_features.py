import unittest

import torch

from dexmani_policy.agents.obs_encoder.pointcloud.camera_projection import (
    project_to_image,
)
from dexmani_policy.agents.obs_encoder.pointcloud.rgb_patch_fusion import RGBPatchFusion
from dexmani_policy.agents.obs_encoder.rgb.image_processor import ImageProcessor
from dexmani_policy.agents.obs_encoder.rgb.vit import ViTEncoder


class RGBFeaturesTest(unittest.TestCase):
    @torch.no_grad()
    def test_siglip_positions_follow_the_image_grid(self):
        encoder = ViTEncoder("siglip", global_token_type="pooler", architecture={
            "image_size": 32, "patch_size": 8, "hidden_size": 32, "intermediate_size": 64,
            "num_attention_heads": 4, "num_hidden_layers": 1,
        }).eval()
        for height, width in ((32, 32), (16, 64), (16, 32)):
            with self.subTest(height=height, width=width):
                rgb = torch.randn(1, 3, height, width)
                reference = encoder.backbone(pixel_values=rgb, interpolate_pos_encoding=True, return_dict=True)
                torch.testing.assert_close(encoder(rgb, return_patches=True), reference.last_hidden_state)
                torch.testing.assert_close(encoder(rgb), reference.pooler_output)

    @torch.no_grad()
    def test_center_sampling_after_resize_masks_invalid_semantics(self):
        processor = ImageProcessor(image_size=4, image_mean=(0, 0, 0), image_std=(1, 1, 1), interpolation="bilinear")
        _, affine = processor.process_images(torch.zeros(1, 3, 2, 2), return_transform=True)
        centers = torch.tensor([[[0, 0, 1], [0.5, 0.5, 1], [1.5, 0, 1], [0, 0, -1]]])
        xy, valid = project_to_image(centers, torch.eye(3)[None], torch.eye(3, 4)[None], affine, (4, 4))
        self.assertEqual(valid.tolist(), [[True, True, False, False]])

        grid = torch.tensor([[[[1., 0., 2.], [2., 5., 0.]], [[3., 1., 4.], [-2., 3., 8.]]]])
        geometry = torch.randn(1, 4, 3)
        fusion = RGBPatchFusion(image_channels=3, geometry_channels=3)
        fusion.semantic_projection.bias.fill_(4)
        # The two visible centers land on the first patch and halfway between all four patches.
        sampled = torch.stack((grid[0, 0, 0], grid.mean((0, 1, 2))))
        semantic = torch.zeros_like(geometry)
        semantic[0, :2] = fusion.semantic_projection(fusion.rgb_norm(sampled))
        expected = fusion.fusion_projection(torch.cat((fusion.geometry_norm(geometry), semantic), dim=-1))
        torch.testing.assert_close(fusion(geometry, grid, xy, valid), expected)
