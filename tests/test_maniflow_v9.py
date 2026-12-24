"""V9 pooling statistics, initial V4 equivalence and action integration."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch import nn

from dexmani_policy import train
from dexmani_policy.models.build import build_policy
from dexmani_policy.models.obs.pointcloud import mean_max_patch
from dexmani_policy.models.obs.pointcloud.mean_max_patch import MeanMaxPointPatchTokenizer, MeanMaxProjection
from dexmani_policy.models.obs.pointcloud.transformer import ContextPointPatchTokenizer
from dexmani_policy.policies.maniflow_v9 import ManiFlowV9ObsEncoder, ManiFlowV9Policy


def recipe(name="maniflow_v9", *overrides):
    with initialize_config_dir(version_base=None, config_dir=str(Path(train.__file__).parent / "configs")):
        cfg = compose(config_name=name, overrides=["output_dir=.", *overrides])
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


def test_inherits_v4_recipe():
    v4 = recipe("maniflow_v4")
    v9 = recipe()
    assert v9.pop("policy_name") == "maniflow_v9"
    assert v4.pop("policy_name") == "maniflow_v4"
    assert v9["policy"].pop("_target_") == "dexmani_policy.policies.maniflow_v9.ManiFlowV9Policy"
    assert v4["policy"].pop("_target_") == "dexmani_policy.policies.maniflow_patch.ManiFlowPatchPolicy"
    assert v9["policy"]["encoder"].pop("final_pooling") == "mean_max"
    assert v9 == v4


@pytest.mark.parametrize("name", ["maniflow_v8", "maniflow_v9", "maniflow_v10"])
def test_dexmani_sim_pour_recipe(name):
    cfg = recipe(name, "eval=dexmani_sim_pour")
    assert cfg["policy_name"] == name
    assert cfg["task_name"] == "pour" and cfg["zarr_path"] == "robot_data/dexmani_sim/pour.zarr"
    assert cfg["dataset"]["max_train_episodes"] == 80
    assert cfg["dataset"]["seed"] == cfg["training"]["seed"] == 42
    assert cfg["training"]["total_steps"] == 50_000
    assert cfg["policy"] == recipe(name)["policy"]


def test_max_identity_and_mean_gradient():
    torch.manual_seed(42)
    projection = MeanMaxProjection(384)
    mean = torch.randn(2, 3, 384, requires_grad=True)
    maximum = torch.randn_like(mean)
    output = projection(torch.cat((mean, maximum), dim=-1))
    assert torch.equal(output, maximum)
    assert torch.count_nonzero(projection.bias) == 0

    optimizer = torch.optim.AdamW(projection.parameters(), lr=1e-4)
    output.square().mean().backward()
    grad = projection.weight.grad[:, :384]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert torch.count_nonzero(mean.grad) == 0
    optimizer.step()
    projection(torch.cat((mean, maximum), dim=-1)).square().mean().backward()
    assert torch.isfinite(mean.grad).all() and mean.grad.abs().sum() > 0


def test_masked_statistics_and_order():
    model = MeanMaxPointPatchTokenizer(
        3, num_points=8, num_patches=1, group_size=5, context_dim=2, hidden_dim=4, token_dim=4,
        geometry_scale=0.1, fps_random_start=False, point_chunk_size=2, checkpoint_context_mlp=False,
    )
    # Expose [point, context] directly to pooling. The first chunk has no valid points.
    model.context_mlp = nn.Identity()
    features = torch.tensor([[[[100., 80.], [20., 50.], [-3., -8.], [-5., -1.], [-4., -6.]]]])
    mask = torch.tensor([[[False, False, True, True, True]]])
    pooled = []
    model.pool_projection.register_forward_pre_hook(lambda module, args: pooled.append(args[0]))
    output = model.pool_patches(features, mask)
    mean = torch.tensor([[[-4., -5., -3., -1.]]])
    maximum = torch.tensor([[[-3., -1., -3., -1.]]])
    assert torch.equal(pooled[0], torch.cat((mean, maximum), dim=-1))
    assert torch.equal(output, maximum)
    with pytest.raises(ValueError, match="valid neighbor"):
        model.pool_patches(features, torch.zeros_like(mask))


@pytest.mark.parametrize("chunk_size,masked,recompute", [(None, False, False), (3, False, True), (3, True, True)])
def test_chunked_pooling_matches_dense_gradients(chunk_size, masked, recompute):
    torch.manual_seed(42)
    model = MeanMaxPointPatchTokenizer(
        3, num_points=16, num_patches=3, group_size=7, context_dim=4, hidden_dim=10, token_dim=12,
        geometry_scale=0.1, fps_random_start=False, point_chunk_size=chunk_size, checkpoint_context_mlp=recompute,
    ).double()
    assert model.pool_projection.weight.shape == (10, 20)
    # Exercise both statistics after the mean weights have moved away from zero.
    nn.init.normal_(model.pool_projection.weight[:, :10])
    points = torch.randn(2, 2, 3, 7, 4, dtype=torch.float64)
    points[:, :, 0] = points[:, :, 0, :1].clone()  # Maxima tied across chunks.
    points.requires_grad_()
    valid = torch.ones(points.shape[:-1], dtype=torch.bool)
    if masked:
        valid[..., 1::2] = False
        valid[:, 0, 1, :3] = False
    invalid = ~valid.unsqueeze(-1)
    context = points.masked_fill(invalid, -torch.inf).amax(dim=-2, keepdim=True)
    h = model.context_mlp(torch.cat((points, context.expand_as(points)), dim=-1))
    mean = h.masked_fill(invalid, 0).sum(dim=-2) / valid.sum(dim=-1, keepdim=True)
    maximum = h.masked_fill(invalid, -torch.inf).max(dim=-2).values
    expected = model.pool_projection(torch.cat((mean, maximum), dim=-1))
    with patch.object(mean_max_patch, "checkpoint", wraps=mean_max_patch.checkpoint) as checkpoint:
        actual = model.pool_patches(points, valid if masked else None)
        assert checkpoint.call_count == (3 if recompute else 0)
    torch.testing.assert_close(actual, expected)
    params = (points, *model.context_mlp.parameters(), *model.pool_projection.parameters())
    grad = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, params, grad)
    torch.testing.assert_close(actual_grads, torch.autograd.grad(expected, params, grad))
    assert torch.count_nonzero(actual_grads[0][~valid]) == 0


def small_policy(name, *overrides):
    cfg = recipe(name, "policy.backbone.n_layers=1", "policy.backbone.hidden_dim=96", *overrides)
    cfg["shape_meta"] = {"point_cloud": [1024, 3], "joint_state": [19], "action": [19]}
    torch.manual_seed(42)
    return build_policy(cfg).eval()


@torch.no_grad()
def test_v9_policy_and_v4_initial_equivalence():
    v4 = small_policy("maniflow_v4")
    v9 = small_policy("maniflow_v9")
    assert isinstance(v9, ManiFlowV9Policy) and isinstance(v9.obs_encoder, ManiFlowV9ObsEncoder)
    assert type(v4.obs_encoder.patch_encoder) is ContextPointPatchTokenizer
    assert isinstance(v9.obs_encoder.patch_encoder, MeanMaxPointPatchTokenizer)
    assert v9.obs_encoder.patch_encoder.pool_projection.weight.shape == (384, 768)
    assert v9.state_dict().keys() - v4.state_dict().keys() == {
        "obs_encoder.patch_encoder.pool_projection.weight", "obs_encoder.patch_encoder.pool_projection.bias",
    }
    assert v9.obs_encoder.scene_projection.weight.shape == (288, 384)
    obs = {"point_cloud": torch.rand(2, 2, 1024, 3), "joint_state": torch.randn(2, 2, 19)}
    spatial = []
    v9.obs_encoder.spatial_encoder.register_forward_hook(lambda module, args, output: spatial.append(output))
    tokens = v9.encode_obs(obs)
    assert spatial[0].shape == (4, 128, 384) and torch.isfinite(spatial[0]).all()
    assert tokens.shape == (2, 256, 384) and torch.isfinite(tokens).all()
    assert torch.equal(tokens, v4.encode_obs(obs))
    actions = v9.predict_action(obs)
    assert actions.shape == (2, 15, 19) and torch.isfinite(actions).all()


def test_max_ablation_uses_v4_tokenizer():
    policy = small_policy("maniflow_v9", "policy.encoder.final_pooling=max")
    assert type(policy.obs_encoder.patch_encoder) is ContextPointPatchTokenizer
