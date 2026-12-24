"""Point-patch geometry, memory-saving reductions and the FlowMatch data path."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import zarr
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch import nn

from dexmani_policy import train
from dexmani_policy.datasets.demonstrations import DemonstrationDataset
from dexmani_policy.models.action.denoising.flow import RectifiedFlow
from dexmani_policy.models.build import build_policy
from dexmani_policy.models.obs.fusion.point_patch import PointPatchObsEncoder
from dexmani_policy.models.obs.fusion.semantic_point import SemanticPointObsEncoder
from dexmani_policy.models.obs.pointcloud import transformer
from dexmani_policy.models.obs.pointcloud.sampling import gather_points, sample_farthest_points
from dexmani_policy.models.obs.pointcloud.transformer import ContextPointPatchTokenizer, SpatialTransformer


def recipe(*overrides, name="flowmatch_point_patch"):
    with initialize_config_dir(version_base=None, config_dir=str(Path(train.__file__).parent / "configs")):
        cfg = compose(config_name=name, overrides=["output_dir=.", *overrides])
        return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


@pytest.fixture(scope="module")
def point_cfg():
    return recipe()


@pytest.fixture
def encoder(point_cfg):
    torch.manual_seed(42)
    return point_cfg["policy"]["encoder"].copy()


@pytest.mark.parametrize("channels,width", [(3, 384), (6, 384), (6, 192)])
@torch.no_grad()
def test_patch_shapes(encoder, channels, width):
    points = torch.rand(2, 1024, channels)
    sampled = sample_farthest_points(points, 1024, random_start=False)
    assert sampled.shape == (2, 1024, channels)
    tokenizer = ContextPointPatchTokenizer(channels, **dict(encoder["patch"], token_dim=width)).eval()
    tokens, centers = tokenizer(points)
    assert isinstance(tokenizer.projection, nn.Identity if width == 384 else nn.Linear)
    assert centers.shape == (2, 128, 3)
    assert tokens.shape == (2, 128, width)
    assert torch.isfinite(tokens).all() and torch.isfinite(centers).all()


@torch.no_grad()
def test_color_only_affects_features(encoder):
    # Force both the initial subsampling and the FPS for patch centers.
    xyz = torch.rand(1, 1088, 3).expand(2, -1, -1)
    clouds = torch.cat((xyz, torch.stack((xyz[0], 1 - xyz[0]))), dim=-1)
    points, centers, indices = transformer.sample_point_patches(clouds, 1024, 128, 32, random_start=False)
    assert points.shape == (2, 1024, 6) and indices.shape == (2, 128, 32)
    torch.testing.assert_close(points[0, :, :3], points[1, :, :3])
    torch.testing.assert_close(points[1, :, 3:], 1 - points[1, :, :3])
    torch.testing.assert_close(centers[0], centers[1])
    torch.testing.assert_close(indices[0], indices[1])

    tokenizer = ContextPointPatchTokenizer(6, **encoder["patch"]).eval()
    grouped = gather_points(points, indices)
    inputs = []
    tokenizer.point_mlp.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    with patch.object(transformer, "sample_knn_patches", wraps=transformer.sample_knn_patches) as knn:
        tokens, actual_centers = tokenizer(clouds)
    assert knn.call_args.args[0].shape[-1] == 3
    torch.testing.assert_close(actual_centers, centers)
    torch.testing.assert_close(inputs[0][..., :3], (grouped[..., :3] - centers.unsqueeze(2)) / 0.1)
    torch.testing.assert_close(inputs[0][..., 3:], grouped[..., 3:])
    assert not torch.allclose(tokens[0], tokens[1])


@pytest.mark.parametrize("chunk_size,recompute", [(None, False), (7, False), (8, True)])
def test_context_matches_dense_output_and_gradients(encoder, chunk_size, recompute):
    options = dict(encoder["patch"], point_chunk_size=chunk_size, checkpoint_context_mlp=recompute)
    model = ContextPointPatchTokenizer(6, **options).double()
    x = torch.randn(2, 3, 32, 6, dtype=torch.float64)
    x[:, 0] = x[:, 0, :1].clone()  # Ties spanning multiple chunks.
    x.requires_grad_()
    features = model.point_mlp(x)
    context = features.amax(dim=2, keepdim=True)
    conditioned = torch.cat((features, context.expand_as(features)), dim=-1)
    transformed = model.context_mlp(conditioned)
    expected = transformed.max(dim=2).values
    assert features.shape == (2, 3, 32, 128)
    assert context.shape == (2, 3, 1, 128)
    assert conditioned.shape == (2, 3, 32, 256)
    assert transformed.shape == (2, 3, 32, 384)
    assert expected.shape == (2, 3, 384)

    with patch.object(transformer, "checkpoint", wraps=transformer.checkpoint) as checkpoint:
        actual = model.pool_patches(model.point_mlp(x))
        assert checkpoint.call_count == (4 if recompute else 0)
        if recompute:
            checkpoint.reset_mock()
            with torch.no_grad():
                model.pool_patches(features)
            model.eval().pool_patches(features)
            checkpoint.assert_not_called()
    torch.testing.assert_close(actual, expected)
    params = (x, *model.point_mlp.parameters(), *model.context_mlp.parameters())
    grad = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad))


def test_spatial_attention(encoder):
    spatial = SpatialTransformer(channels=384, **encoder["spatial"])
    tokens = torch.randn(2, 128, 384, requires_grad=True)
    centers = torch.randn(2, 128, 3, requires_grad=True)
    cos, sin = spatial.rope(centers)
    assert cos.shape == sin.shape == (2, 1, 128, 24)
    output = spatial(tokens, centers)
    assert output.shape == tokens.shape and torch.isfinite(output).all()
    output.backward(torch.randn_like(output))
    for tensor in (tokens, centers, spatial.blocks[0].qkv.weight):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


@pytest.mark.parametrize("width,heads,error", [
    (0, 8, "token_dim"), (384, 0, "num_heads"), (383, 8, "divisible"), (256, 8, "head_dim"),
])
def test_invalid_spatial_dimensions(encoder, width, heads, error):
    with pytest.raises(ValueError, match=error):
        SpatialTransformer(channels=width, **dict(encoder["spatial"], num_heads=heads))


@torch.no_grad()
def test_frame_order(encoder):
    encoder.pop("type")
    model = PointPatchObsEncoder(state_dim=17, n_obs_steps=2, **encoder).eval()
    obs = {"point_cloud": torch.rand(4, 1024, 6), "joint_state": torch.randn(4, 17)}
    tokens = model(obs)
    assert tokens.shape == (2, 258, 384)
    frames = tokens.unflatten(1, (2, 129))
    state = model.state_encoder(obs["joint_state"]) + model.token_type_embedding[:, 1]
    torch.testing.assert_close(frames[:, :, -1].flatten(0, 1), model.token_norm(state))


@pytest.mark.parametrize("channels", [3, 6])
def test_point_only_dataset(tmp_path, channels):
    cfg = recipe(f"policy.encoder.pc_dim={channels}")
    color = cfg["dataset"]["augmentation_cfg"]["pc"]["color"]
    assert color["prob"] == (0.1 if channels == 6 else 0.0)
    if channels == 6:
        color["prob"] = 1.0
    cfg["zarr_path"] = str(tmp_path / "demo.zarr")
    store = zarr.open_group(cfg["zarr_path"], mode="w")
    store.attrs.update(task_name=cfg["task_name"], action_space="joint", dt=0.05)
    store["meta/episode_ends"] = np.array([16])
    store["meta/episode_seeds"] = np.array([123])
    store["data/joint_state"] = store["data/action"] = np.zeros((16, 19), dtype=np.float32)
    cloud = np.random.default_rng(123).random((16, 128, 6), dtype=np.float32)
    store["data/point_cloud"] = cloud
    dataset = DemonstrationDataset(cfg, mask_action_padding=False)
    dataset.prepare_training(cfg, resume=False)
    obs = dataset.window_batch(np.array([1]), np.uint64(42))["obs"]
    assert set(obs) == {"point_cloud", "joint_state"}
    points = obs["point_cloud"].numpy()[0]
    assert points.shape == (2, 128, channels)
    np.testing.assert_array_equal(points[..., :3], cloud[:2, ..., :3])
    if channels == 6:
        colors = points[..., 3:]
        assert not np.array_equal(colors, cloud[:2, ..., 3:])
        assert colors.min() >= 0 and colors.max() <= 1


def test_flowmatch_point_patch(point_cfg):
    cfg = point_cfg.copy()
    assert cfg["dataset"]["sensor_modalities"] == ["joint_state", "point_cloud"]
    assert cfg["dataset"]["stream_fields"] == []
    assert cfg["normalization"]["point_cloud"] == "identity"
    assert "rgb" not in cfg["policy"]["encoder"] and "rgb" not in cfg["initialization"]
    cfg["shape_meta"] = {"joint_state": [19], "point_cloud": [1024, 6], "action": [19]}
    policy = build_policy(cfg)
    assert isinstance(policy.obs_encoder, PointPatchObsEncoder)
    assert isinstance(policy.action_decoder, RectifiedFlow)
    assert policy.action_backbone.context_embedder.weight.shape == (768, 384)
    obs = {"point_cloud": torch.rand(1, 2, 1024, 6), "joint_state": torch.randn(1, 2, 19)}
    loss, _ = policy({"obs": obs, "action": torch.randn(1, 16, 19)})
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(policy.obs_encoder.patch_encoder.context_mlp[0].weight.grad).all()
    actions = policy.eval().predict_action(obs)
    assert actions.shape == (1, 15, 19) and torch.isfinite(actions).all()


def test_dexjoco_state_and_token_width():
    cfg = recipe("eval=dexjoco", "policy.encoder.pc_dim=3", "policy.encoder.patch.token_dim=288")
    assert cfg["dataset"]["sensor_modalities"] == ["proprio", "point_cloud"]
    cfg["shape_meta"] = {"proprio": [23], "point_cloud": [1024, 3], "action": [22]}
    policy = build_policy(cfg)
    assert policy.obs_encoder.state_encoder[0].in_features == 23
    assert policy.action_backbone.context_embedder.weight.shape == (768, 288)
    with torch.no_grad():
        obs = {"point_cloud": torch.rand(1, 2, 1024, 3), "proprio": torch.randn(1, 2, 23)}
        assert policy.eval().encode_obs(obs).shape == (1, 258, 288)


def test_semantic_point_default_route(point_cfg):
    cfg = recipe(name="flowmatch")
    encoder = cfg["policy"]["encoder"]
    assert "type" not in encoder and encoder["rgb"]["name"] == "dinov3"
    assert cfg["policy"]["decoder"] == point_cfg["policy"]["decoder"]
    assert cfg["policy"]["backbone"] == point_cfg["policy"]["backbone"]
    cfg["shape_meta"] = {
        "joint_state": [19], "point_cloud": [1024, 3], "action": [19],
        "rgb": [224, 224, 3], "camera_intrinsic": [9], "camera_extrinsic": [12],
    }
    model = build_policy(cfg)
    assert isinstance(model.obs_encoder, SemanticPointObsEncoder)
    assert model.action_backbone.context_embedder.in_features == 192
