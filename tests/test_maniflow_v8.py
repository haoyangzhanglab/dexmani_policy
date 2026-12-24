"""Geometry, point-color alignment and policy integration for ManiFlow V8."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from dexmani_policy import train
from dexmani_policy.datasets.augmentation import augment_windows, build_augmentations
from dexmani_policy.models.build import build_policy
from dexmani_policy.models.obs.pointcloud import transformer
from dexmani_policy.policies.maniflow_v8 import ManiFlowV8ObsEncoder, ManiFlowV8Policy
from dexmani_policy.training.optimization import EMA, build_optimizer


def recipe(name="maniflow_v8", *overrides):
    with initialize_config_dir(version_base=None, config_dir=str(Path(train.__file__).parent / "configs")):
        cfg = compose(config_name=name, overrides=["output_dir=.", *overrides])
        cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    assert cfg["policy_name"] == name
    encoder = cfg["policy"]["encoder"]
    state_key = encoder["state_key"]
    cfg["shape_meta"] = {
        "point_cloud": [1024, encoder["pc_dim"]],
        state_key: [23 if state_key == "proprio" else 19],
        "action": [22 if cfg["action_key"] == "action_rotvec" else 19],
    }
    return cfg


def test_pour_defaults():
    cfg = recipe()
    assert cfg["task_name"] == "pour" and cfg["zarr_path"] == "robot_data/dexmani_sim/pour.zarr"
    assert cfg["dataset"]["max_train_episodes"] == 80
    assert cfg["dataset"]["stream_fields"] == []
    assert cfg["policy"]["encoder"]["pc_dim"] == 6
    assert cfg["dataset"]["augmentation_cfg"]["state"]["noise"]["noise_std"] == 0.0002
    assert cfg["policy"]["encoder"]["state_key"] == "joint_state" and cfg["action_key"] == "action"
    assert recipe("maniflow_v8", "eval=dexmani_sim") == cfg


@torch.no_grad()
def test_dexjoco_override():
    cfg = recipe("maniflow_v8", "eval=dexjoco", "policy.backbone.n_layers=1", "policy.backbone.hidden_dim=96")
    assert cfg["task_name"] == "water_plant" and cfg["zarr_path"] == "robot_data/dexjoco/water_plant.zarr"
    assert cfg["dataset"]["sensor_modalities"] == ["proprio", "point_cloud"]
    assert cfg["dataset"]["stream_fields"] == []
    assert cfg["dataset"]["augmentation_cfg"]["state"] is None
    assert cfg["normalization"]["proprio"] == "limits"
    assert cfg["action_key"] == "action_rotvec" and cfg["policy"]["center_rotvec"]
    policy = build_policy(cfg).eval()
    obs = {"point_cloud": torch.rand(2, 2, 1024, 6), "proprio": torch.randn(2, 2, 23)}
    actions = policy.predict_action(obs)
    assert actions.shape == (2, 15, 22) and torch.isfinite(actions).all()


@pytest.fixture
def encoder():
    torch.manual_seed(42)
    return ManiFlowV8ObsEncoder(state_dim=19, n_obs_steps=2, **recipe()["policy"]["encoder"])


@torch.no_grad()
def test_v2_geometry_and_shared_neighborhoods(encoder):
    tokenizer = encoder.eval().patch_encoder
    assert torch.count_nonzero(tokenizer.rgb_projection.weight) == 0
    assert torch.count_nonzero(tokenizer.rgb_projection.bias) == 0

    # Recreate the original V2 tokenizer with the same initialization, without loading weights.
    torch.manual_seed(42)
    v2 = transformer.PointPatchTokenizer(input_channels=3, **recipe()["policy"]["encoder"]["patch"]).eval()
    xyz = torch.rand(4, 1088, 3)  # Exercise support subsampling as well as center FPS.
    cloud = torch.cat((xyz, 1 - xyz), dim=-1)
    geometry, expected_centers = v2(xyz)
    inputs = []
    tokenizer.geometry_embedding.point_mlp.register_forward_pre_hook(lambda m, args: inputs.append(args[0]))
    tokenizer.rgb_mlp.register_forward_pre_hook(lambda m, args: inputs.append(args[0]))
    tokenizer.rgb_projection.register_forward_pre_hook(lambda m, args: inputs.append(args[0]))
    with (
        patch.object(transformer, "subsample_points", wraps=transformer.subsample_points) as support,
        patch.object(transformer, "sample_knn_patches", wraps=transformer.sample_knn_patches) as knn,
    ):
        fused, centers = tokenizer(cloud)
    support.assert_called_once()
    knn.assert_called_once()
    assert knn.call_args.args[0].shape == (4, 1024, 3)
    assert torch.equal(centers, expected_centers)
    assert torch.equal(fused, geometry)
    relative_xyz, appearance, pooled = inputs
    assert relative_xyz.shape == (4, 128, 32, 3)
    grouped_xyz = relative_xyz * 0.10 + centers.unsqueeze(2)
    rgb, deviations = appearance.chunk(2, dim=-1)
    torch.testing.assert_close(rgb, 1 - grouped_xyz)
    torch.testing.assert_close(deviations, rgb - rgb.mean(dim=2, keepdim=True))
    features = tokenizer.rgb_mlp(appearance)
    torch.testing.assert_close(pooled, torch.cat((features.mean(dim=2), features.amax(dim=2)), dim=-1))


def test_rgb_projection_then_mlp_gradients(encoder):
    tokenizer = encoder.patch_encoder
    tokenizer.appearance_dropout_prob = 0
    cloud = torch.rand(4, 128, 6)
    projection = tokenizer.rgb_projection
    optimizer = torch.optim.AdamW(projection.parameters(), lr=1e-4)
    tokens, _ = tokenizer(cloud)
    tokens.square().mean().backward()
    for param in projection.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    assert torch.count_nonzero(tokenizer.rgb_mlp[0].weight.grad) == 0
    optimizer.step()
    tokenizer.zero_grad(set_to_none=True)
    tokens, _ = tokenizer(cloud)
    tokens.square().mean().backward()
    for param in tokenizer.rgb_mlp.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


@torch.no_grad()
def test_modality_dropout_per_window(encoder):
    tokenizer = encoder.patch_encoder
    tokenizer.fps_random_start = False
    cloud = torch.rand(8, 128, 6)
    geometry, _ = tokenizer.eval()(cloud)
    tokenizer.rgb_projection.bias.fill_(1)
    tokenizer.appearance_dropout_prob = 1
    assert torch.equal(tokenizer(cloud)[0], geometry + 1)
    assert torch.equal(tokenizer.train()(cloud)[0], geometry)
    tokenizer.appearance_dropout_prob = 0
    assert torch.equal(tokenizer(cloud)[0], geometry + 1)
    tokenizer.appearance_dropout_prob = 0.5
    torch.manual_seed(42)
    tokens, _ = tokenizer(cloud)
    dropped = (tokens == geometry).reshape(4, -1).all(dim=1)
    kept = (tokens == geometry + 1).reshape(4, -1).all(dim=1)
    assert dropped.any() and kept.any() and (dropped | kept).all()


@pytest.mark.parametrize("channels", [3, 5, 7])
def test_requires_xyzrgb(encoder, channels):
    with pytest.raises(ValueError, match="XYZRGB"):
        encoder({"point_cloud": torch.rand(4, 128, channels), "joint_state": torch.randn(4, 19)})


def test_no_padded_neighbors(encoder):
    with pytest.raises(ValueError, match="neighbors"):
        encoder.patch_encoder(torch.rand(4, 31, 6))


def test_window_color_augmentation():
    data = recipe()["dataset"]
    assert data["sensor_modalities"] == ["joint_state", "point_cloud"]
    assert data["augmentation_cfg"]["pc"]["color"] == {
        "brightness": 0.0625, "contrast": 0.1, "saturation": 0.1, "prob": 0.1,
    }
    cfg = recipe("maniflow_v8", "dataset.color_aug_prob=1", "dataset.augmentation_cfg.pc.coord_noise.prob=0")
    operations = build_augmentations({"point_cloud": (32, 6)}, pc=cfg["dataset"]["augmentation_cfg"]["pc"])
    assert len(operations) == 1
    points = np.random.default_rng(42).random((2, 1, 32, 6), dtype=np.float32).repeat(2, axis=1)
    augmented = points.copy()
    augment_windows({"point_cloud": augmented}, operations, [42, 43])
    np.testing.assert_array_equal(augmented[..., :3], points[..., :3])
    np.testing.assert_array_equal(augmented[:, 0], augmented[:, 1])
    assert not np.array_equal(augmented[..., 3:], points[..., 3:])
    assert augmented[..., 3:].min() >= 0 and augmented[..., 3:].max() <= 1


@pytest.mark.parametrize("name,shape", [
    ("maniflow", (2, 512, 192)), ("maniflow_v4", (2, 256, 384)), ("maniflow_v8", (2, 256, 256)),
])
@torch.no_grad()
def test_policy_forward(name, shape):
    cfg = recipe(name, "policy.backbone.n_layers=1", "policy.backbone.hidden_dim=96")
    policy = build_policy(cfg).eval()
    obs = {"point_cloud": torch.rand(2, 2, *cfg["shape_meta"]["point_cloud"]), "joint_state": torch.randn(2, 2, 19)}
    tokens = policy.encode_obs(obs)
    assert tokens.shape == shape and torch.isfinite(tokens).all()
    if name == "maniflow_v8":
        assert isinstance(policy, ManiFlowV8Policy) and policy.requires_ema_for_loss
        state = policy.obs_encoder.state_encoder(obs["joint_state"]).unsqueeze(2)
        torch.testing.assert_close(tokens[..., 192:].reshape(2, 2, 128, 64), state.expand(-1, -1, 128, -1))
    actions = policy.predict_action(obs)
    assert actions.shape == (2, 15, 19) and torch.isfinite(actions).all()


def test_consistency_loss_reaches_rgb():
    torch.manual_seed(42)
    cfg = recipe(
        "maniflow_v8", "policy.backbone.n_layers=1", "policy.backbone.hidden_dim=96",
        "policy.encoder.appearance_dropout_prob=0",
    )
    policy = build_policy(cfg).train()
    optimizer = build_optimizer(policy, **cfg["optimizer"])
    teacher = EMA(policy, cfg["ema"])
    obs = {"point_cloud": torch.rand(4, 2, 128, 6), "joint_state": torch.randn(4, 2, 19)}
    batch = {"obs": obs, "action": torch.randn(4, 16, 19)}
    # DiT-X's output and AdaLN projections also start at zero. Let their gradients propagate first.
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = policy(batch, ema_decoder=teacher.model.action_decoder)
        assert torch.isfinite(loss)
        torch.testing.assert_close(loss, metrics["loss_flow"] + metrics["loss_consistency"])
        loss.backward()
        optimizer.step()
        teacher.step(step)
    assert all(p.grad is None for p in teacher.model.parameters())
    tokenizer = policy.obs_encoder.patch_encoder
    for layer in (tokenizer.rgb_projection, tokenizer.rgb_mlp[0]):
        grad = layer.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@torch.inference_mode()
def test_cuda_default_policy():
    policy = build_policy(recipe()).cuda().eval()
    obs = {"point_cloud": torch.rand(2, 2, 1024, 6, device="cuda"), "joint_state": torch.randn(2, 2, 19, device="cuda")}
    tokens = policy.encode_obs(obs)
    assert tokens.shape == (2, 256, 256) and torch.isfinite(tokens).all()
    actions = policy.predict_action(obs)
    assert actions.shape == (2, 15, 19) and torch.isfinite(actions).all()
