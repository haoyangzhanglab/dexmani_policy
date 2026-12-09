import numpy as np
import pytest
import torch
import torch.nn.functional as F

from dexmani_policy.agents.obs_encoder.pointcloud.camera_projection import (
    project_to_image,
)
from dexmani_policy.agents.obs_encoder.rgb.image_processor import ImageProcessor
from dexmani_policy.common.image_util import preprocess_rgb, rgb_preprocessing_kwargs
from dexmani_policy.datasets.demonstration import DemonstrationDataset
from dexmani_policy.datasets.transforms import ImageAugmentation
from dexmani_policy.deployment import prepare_observations
from dexmani_policy.training.config import load_config


@pytest.mark.parametrize("overrides", [[], ["+eval=dexjoco_env"]])
def test_flowmatch_rgb_color_augmentation_is_disabled(overrides):
    assert load_config("flowmatch", overrides).dataset.get("rgb_color_aug") is None


def test_resize_intrinsics():
    intrinsic = torch.tensor([[4, 1, 2, 0, 5, 1, 0, 0, 1]], dtype=torch.float32)
    original = intrinsic.clone()
    obs = {"rgb": torch.zeros(1, 6, 8, 3, dtype=torch.uint8), "camera_intrinsic": intrinsic}
    preprocess_rgb(obs, resize_hw=(3, 16))
    # x doubles with a +0.5 shift, y halves with a -0.25 shift.
    expected = torch.tensor([[8, 2, 4.5, 0, 2.5, 0.25, 0, 0, 1]])
    torch.testing.assert_close(obs["camera_intrinsic"], expected)
    torch.testing.assert_close(intrinsic, original)
    assert obs["rgb"].shape == (1, 3, 3, 16) and obs["rgb"].dtype == torch.uint8


def test_window_crop_offsets(monkeypatch):
    rgb = torch.arange(2 * 8 * 10 * 3).to(torch.uint8).reshape(2, 8, 10, 3)
    intrinsic = torch.tensor([[4, 0, 5, 0, 4, 4, 0, 0, 1],
                              [7, 0, 3, 0, 6, 2, 0, 0, 1]], dtype=torch.float32)
    offsets = iter([0, 5, 3, 1])
    monkeypatch.setattr(torch, "randint", lambda high, size: torch.tensor(next(offsets)))
    # Center offsets round 1.5 and 2.5 to 2. Each training window gets a fresh draw.
    for training, top, left in [(False, 2, 2), (True, 0, 5), (True, 3, 1)]:
        obs = {"rgb": rgb, "camera_intrinsic": intrinsic}
        expected = intrinsic.clone()
        expected[:, 2] -= left
        expected[:, 5] -= top
        preprocess_rgb(obs, crop_hw=(5, 5), training=training)
        torch.testing.assert_close(obs["rgb"], rgb[:, top:top + 5, left:left + 5].permute(0, 3, 1, 2))
        torch.testing.assert_close(obs["camera_intrinsic"], expected)


def test_rgb_only_and_color_without_resize():
    rgb = torch.tensor([[[[0, 128, 255]]]], dtype=torch.uint8)
    obs = {"rgb": rgb}
    preprocess_rgb(obs)
    assert obs["rgb"].data_ptr() == rgb.data_ptr()
    torch.testing.assert_close(obs["rgb"].flatten(), rgb.flatten())

    grayscale = ImageAugmentation(brightness=0, contrast=0, saturation=0, hue=0, grayscale_prob=1)
    intrinsic = torch.eye(3).reshape(1, 9)
    obs = {"rgb": rgb, "camera_intrinsic": intrinsic}
    preprocess_rgb(obs, training=True, color_augmentation=grayscale)
    # BT.601 luma for the green and blue channels is approximately 104.
    torch.testing.assert_close(obs["rgb"].flatten(), torch.full((3,), 104, dtype=torch.uint8))
    assert obs["camera_intrinsic"] is intrinsic

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)  # First draw exceeds the default DP probability.
        obs = {"rgb": rgb}
        preprocess_rgb(obs, training=True, color_augmentation=ImageAugmentation(prob=0.25))
        assert obs["rgb"].data_ptr() == rgb.data_ptr()
    with pytest.raises(ValueError, match="crop"):
        preprocess_rgb({"rgb": rgb}, crop_hw=(2, 1))


def test_dataset_and_deployment_projection(make_store, monkeypatch):
    y, x = np.indices((6, 8))
    # Linear color ramps allow pixel coordinates to be checked against actual image samples.
    rgb = np.stack((24 * x, 32 * y, np.zeros_like(x)), axis=-1).astype(np.uint8)
    intrinsic = np.array([4, 0, 1, 0, 2, 1, 0, 0, 1], dtype=np.float32)
    extrinsic = np.eye(3, 4, dtype=np.float32)
    extrinsic[0, 3] = 1
    points = np.array([[0, 1, 2], [-1.5, 1, 2], [0, 0, -1]], dtype=np.float32)
    raw = {"rgb": np.stack([np.zeros_like(rgb), rgb]), "point_cloud": np.stack([points, points]),
           "camera_intrinsic": np.stack([intrinsic, intrinsic]),
           "camera_extrinsic": np.tile(extrinsic.ravel(), (2, 1))}
    config = {"rgb_preprocess_size": (12, 12), "rgb_random_crop_size": (9, 7)}
    dataset = DemonstrationDataset(
        make_store([2], **raw), sensor_modalities=list(raw), obs_horizon=1,
        rgb_preprocess_size=config["rgb_preprocess_size"], rgb_random_crop_size=config["rgb_random_crop_size"],
    )
    # Choose the eval center for this training window so both entry points must agree.
    monkeypatch.setattr(torch, "randint", lambda high, size: torch.tensor(2))
    obs = dataset[1]["obs"]
    runtime = prepare_observations(
        raw, normalization_dims={"rgb": 3, "camera_intrinsic": 9, "point_cloud": 3, "camera_extrinsic": 12},
        n_obs_steps=1, rgb_preprocessing=rgb_preprocessing_kwargs(config),
    )
    for key in raw:
        torch.testing.assert_close(runtime[key][0], obs[key])
    np.testing.assert_array_equal(raw["camera_intrinsic"][1], intrinsic)
    np.testing.assert_array_equal(obs["point_cloud"][0], points)

    processor = ImageProcessor(image_size=(18, 14), image_mean=(0, 0, 0), image_std=(1, 1, 1))
    image, transform = processor.process_images(obs["rgb"], return_transform=True)
    grid, valid = project_to_image(obs["point_cloud"], obs["camera_intrinsic"].reshape(1, 3, 3),
                                   obs["camera_extrinsic"].reshape(1, 3, 4), transform, (image.shape[-2], image.shape[-1]))
    assert valid.tolist() == [[True, False, False]]
    # First point: original (3,2) -> resized (4.75,4.5) -> crop (2.75,2.5) -> model (6,5.5).
    pixel = (grid[0, 0] + 1) * torch.tensor([7, 9]) - 0.5
    torch.testing.assert_close(pixel, torch.tensor([6, 5.5]))
    color = F.grid_sample(image, grid[:, :, None], align_corners=False)[0, :, 0, 0] * 255
    torch.testing.assert_close(color, torch.tensor([72., 64., 0.]), atol=1, rtol=0)
