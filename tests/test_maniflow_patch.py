"""ManiFlow patch ablations, independent of which variant recipes are installed."""

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from dexmani_policy import train
from dexmani_policy.datasets.augmentation import augment_windows, build_augmentations
from dexmani_policy.models.build import build_policy
from dexmani_policy.models.obs.fusion.point_patch import PointPatchObsEncoder
from dexmani_policy.models.obs.pointcloud.transformer import ContextPointPatchTokenizer
from dexmani_policy.policies.maniflow_patch import ConcatPointPatchObsEncoder
from dexmani_policy.training.optimization import EMA

CONFIGS = Path(train.__file__).parent / "configs"
VARIANTS = sorted(path.stem for path in CONFIGS.glob("maniflow_v[456].yaml"))


@pytest.fixture(scope="module", params=VARIANTS)
def recipe(request):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        cfg = compose(config_name=request.param, overrides=["output_dir=."])
    assert cfg.policy_name == request.param
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


@pytest.fixture(scope="module")
def policy(recipe):
    # Keep the real context projection and both time embeddings, with one action block for CPU tests.
    torch.manual_seed(42)
    channels = recipe["policy"]["encoder"]["pc_dim"]
    shapes = {"point_cloud": [1024, channels], "joint_state": [19], "action": [19]}
    backbone = dict(recipe["policy"]["backbone"], n_layers=1)
    return build_policy(dict(recipe, shape_meta=shapes, policy=dict(recipe["policy"], backbone=backbone)))


def test_point_color(recipe):
    channels = recipe["policy"]["encoder"]["pc_dim"]
    pc = recipe["dataset"]["augmentation_cfg"]["pc"]
    assert recipe["dataset"]["sensor_modalities"] == ["joint_state", "point_cloud"]
    assert recipe["normalization"]["point_cloud"] == "identity"
    if recipe["policy_name"] != "maniflow_v6":
        assert channels == 3 and "color" not in pc
        return

    assert channels == 6 and pc["color"]["prob"] == 0.1
    # Force just the color operation to isolate it from the configured XYZ jitter.
    color = dict(pc["color"], prob=1.0)
    transforms = build_augmentations({"point_cloud": (32, channels)}, pc={"color": color})
    points = np.random.default_rng(42).random((1, 2, 32, channels), dtype=np.float32)
    augmented = points.copy()
    augment_windows({"point_cloud": augmented}, transforms, [42])
    np.testing.assert_array_equal(augmented[..., :3], points[..., :3])
    rgb = augmented[..., 3:]
    assert not np.array_equal(rgb, points[..., 3:])
    assert rgb.min() >= 0 and rgb.max() <= 1


@torch.no_grad()
def test_original_max_pooling(policy):
    tokenizer = policy.eval().obs_encoder.patch_encoder
    assert type(tokenizer) is ContextPointPatchTokenizer
    features = tokenizer.point_mlp(torch.rand(2, 3, 32, tokenizer.input_channels))
    context = features.amax(dim=2, keepdim=True).expand_as(features)
    expected = tokenizer.context_mlp(torch.cat((features, context), dim=-1)).max(dim=2).values
    torch.testing.assert_close(tokenizer.pool_patches(features), expected)


@torch.no_grad()
def test_frame_state_fusion(recipe, policy):
    encoder = policy.eval().obs_encoder
    channels = recipe["policy"]["encoder"]["pc_dim"]
    # The same scene with four distinct states exposes cross-frame mixing.
    cloud = torch.rand(1, 1024, channels).expand(4, -1, -1)
    states = torch.randn(4, 19)
    tokens = encoder({"point_cloud": cloud, "joint_state": states})
    state = encoder.state_encoder(states)
    assert policy.action_backbone.context_embedder.weight.shape == (768, 384)
    if recipe["policy_name"] == "maniflow_v5":
        assert isinstance(encoder, PointPatchObsEncoder)
        assert tokens.shape == (2, 258, 384)
        frames = tokens.reshape(4, 129, 384)
        scene = frames[:, :-1]
        expected = encoder.token_norm(state + encoder.token_type_embedding[:, 1])
        torch.testing.assert_close(frames[:, -1], expected)
        assert not torch.equal(frames[0, -1], frames[1, -1])
    else:
        assert isinstance(encoder, ConcatPointPatchObsEncoder)
        assert encoder.scene_projection.weight.shape == (288, 384)
        assert state.shape == (4, 96) and tokens.shape == (2, 256, 384)
        scene, broadcast = tokens.reshape(4, 128, 384).split((288, 96), dim=-1)
        torch.testing.assert_close(broadcast, state[:, None].expand_as(broadcast))
        if recipe["policy_name"] == "maniflow_v6":
            recolored = cloud.clone()
            recolored[..., 3:] = 1 - recolored[..., 3:]
            changed = encoder({"point_cloud": recolored, "joint_state": states})
            assert not torch.allclose(tokens[..., :288], changed[..., :288])
            assert torch.equal(tokens[..., 288:], changed[..., 288:])
    torch.testing.assert_close(scene, scene[:1].expand_as(scene))


def test_consistency_training(recipe, policy):
    policy.train()
    assert policy.requires_ema_for_loss
    teacher = EMA(policy, recipe["ema"]).model
    channels = recipe["policy"]["encoder"]["pc_dim"]
    obs = {"point_cloud": torch.rand(4, 2, 128, channels), "joint_state": torch.randn(4, 2, 19)}
    batch = {"obs": obs, "action": torch.randn(4, 16, 19)}
    loss, metrics = policy(batch, ema_decoder=teacher.action_decoder)
    torch.testing.assert_close(loss, metrics["loss_flow"] + metrics["loss_consistency"])
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(policy.obs_encoder.patch_encoder.context_mlp[0].weight.grad).all()
    assert all(p.grad is None for p in teacher.parameters())
