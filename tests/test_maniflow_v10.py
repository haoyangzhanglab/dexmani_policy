"""V10 frame alignment, action conditioning, EMA targets and cached sampling."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch import nn

from dexmani_policy import train
from dexmani_policy.common.io import save_checkpoint
from dexmani_policy.deployment import load_policy
from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX, DiTXBlock
from dexmani_policy.models.action.backbones.ditx_state_film import StateFiLMConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency_flow import ConsistencyFlow
from dexmani_policy.models.action.denoising.consistency_flow_state_film import StateFiLMConsistencyFlow
from dexmani_policy.models.action.denoising.rtc import RTCGuidance
from dexmani_policy.models.build import build_policy
from dexmani_policy.models.layers import StateEncoder
from dexmani_policy.models.obs.pointcloud.mean_max_patch import MeanMaxPointPatchTokenizer
from dexmani_policy.policies.maniflow_v10 import ManiFlowV10ObsEncoder, ManiFlowV10Policy
from dexmani_policy.training.optimization import EMA, build_optimizer


def recipe(*overrides, name="maniflow_v10"):
    with initialize_config_dir(version_base=None, config_dir=str(Path(train.__file__).parent / "configs")):
        cfg = compose(config_name=name, overrides=["output_dir=.", *overrides])
    cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    cfg["shape_meta"] = {"point_cloud": [1024, 3], "joint_state": [19], "action": [19]}
    return cfg


def small_recipe(*overrides):
    return recipe(
        "policy.backbone.hidden_dim=96", "policy.backbone.n_layers=2",
        "policy.encoder.patch.num_patches=8", "policy.encoder.patch.group_size=4", *overrides,
    )


def observations(batch=2, points=32):
    return {"point_cloud": torch.rand(batch, 2, points, 3), "joint_state": torch.randn(batch, 2, 19)}


def activate_projections(model):
    # Exercise the path that opens after the first few optimization steps.
    nn.init.normal_(model.adaln_modulation.projection.weight, std=0.02)
    nn.init.normal_(model.final_layer.ffn_final.fc2.weight, std=0.02)


def test_recipe_inherits_v9_protocol():
    cfg = recipe()
    v9 = recipe(name="maniflow_v9")
    assert cfg["policy_name"] == "maniflow_v10"
    assert cfg["policy"]["_target_"] == "dexmani_policy.policies.maniflow_v10.ManiFlowV10Policy"
    for key in ("dataset", "dataloader", "training", "optimizer", "normalization", "ema",
                "horizon", "n_obs_steps", "n_action_steps"):
        assert cfg[key] == v9[key]
    assert cfg["policy"]["decoder"] == v9["policy"]["decoder"]
    for key, value in v9["policy"]["backbone"].items():
        assert cfg["policy"]["backbone"][key] == value
    for key in ("pc_dim", "state_key", "patch", "spatial"):
        assert cfg["policy"]["encoder"][key] == v9["policy"]["encoder"][key]


@torch.no_grad()
def test_dexjoco_infers_state_width():
    cfg = small_recipe("eval=dexjoco")
    cfg["shape_meta"] = {"point_cloud": [32, 3], "proprio": [23], "action": [22]}
    policy = build_policy(cfg).eval()
    assert policy.center_rotvec and policy.action_backbone.state_conditioner[0].in_features == 23
    obs = {"point_cloud": torch.rand(2, 2, 32, 3), "proprio": torch.randn(2, 2, 23)}
    _, state = policy.encode_obs(obs)
    assert torch.equal(state, obs["proprio"][:, -1])
    actions = policy.predict_action(obs)
    assert actions.shape == (2, 15, 22) and torch.isfinite(actions).all()


@torch.no_grad()
def test_geometry_frame_order_and_normalized_current_state():
    torch.manual_seed(42)
    policy = build_policy(recipe("policy.backbone.n_layers=1", "policy.backbone.hidden_dim=96")).eval()
    assert isinstance(policy, ManiFlowV10Policy) and policy.requires_ema_for_loss and policy.supports_rtc
    encoder = policy.obs_encoder
    assert isinstance(encoder, ManiFlowV10ObsEncoder)
    assert isinstance(encoder.patch_encoder, MeanMaxPointPatchTokenizer)
    assert not any(isinstance(m, StateEncoder) for m in encoder.modules())
    assert set(dict(encoder.named_children())) == {"patch_encoder", "spatial_encoder"}
    pool = encoder.patch_encoder.pool_projection
    assert pool.weight.shape == (384, 768)
    assert "obs_encoder.patch_encoder.pool_projection.weight" in policy.state_dict()
    pooled = torch.randn(2, 8, 768)
    assert torch.equal(pool(pooled), pooled[..., 384:])

    obs = observations(points=1024)
    obs["joint_state"] = torch.arange(4 * 19, dtype=torch.float32).view(2, 2, 19)
    policy.normalizer["joint_state"].scale.fill_(0.5)
    policy.normalizer["joint_state"].offset.fill_(-3)
    frames = []
    encoder.spatial_encoder.register_forward_hook(lambda module, args, out: frames.append(out))
    geometry, state = policy.encode_obs(obs)
    assert geometry.shape == (2, 256, 384) and torch.isfinite(geometry).all()
    assert torch.equal(geometry[:, :128], frames[0][::2])
    assert torch.equal(geometry[:, 128:], frames[0][1::2])
    assert state.shape == (2, 19) and torch.equal(state, obs["joint_state"][:, -1] * 0.5 - 3)
    obs["joint_state"][:, 0] += 100
    assert torch.equal(policy.encode_obs(obs)[1], state)
    obs["joint_state"][:, 1] += 100
    assert torch.equal(policy.encode_obs(obs)[0], geometry)


def test_reject_misaligned_observations_and_conditions():
    cfg = small_recipe()
    with pytest.raises(ValueError, match="n_obs_steps=2"):
        ManiFlowV10ObsEncoder(n_obs_steps=1, state_dim=19, **cfg["policy"]["encoder"])
    encoder = cfg["policy"]["encoder"]
    with pytest.raises(ValueError, match="token_dim"):
        ManiFlowV10ObsEncoder(n_obs_steps=2, state_dim=19, **dict(encoder, patch=dict(encoder["patch"], token_dim=288)))
    policy = build_policy(cfg)
    obs = observations()
    with pytest.raises(ValueError, match="requires .*B,T"):
        policy.encode_obs({k: x[:, :1] for k, x in obs.items()})
    with pytest.raises(ValueError, match="pc_dim=3"):
        policy.encode_obs(dict(obs, point_cloud=torch.rand(2, 2, 32, 6)))
    decoder = policy.action_decoder
    context = torch.rand(2, 16, 384)
    actions = torch.rand(2, 16, 19)
    with pytest.raises(ValueError, match="batch sizes differ"):
        decoder(context[:1], actions, state_condition=torch.rand(2, 19), ema_decoder=decoder)
    for state in (torch.rand(1, 19), torch.rand(2, 38), torch.rand(2, 2, 19)):
        with pytest.raises(ValueError, match="state_condition"):
            decoder(context, actions, state_condition=state, ema_decoder=decoder)
        with pytest.raises(ValueError, match="state_condition"):
            decoder.conditional_sample(context, state_condition=state)


def test_reject_incomplete_training_actions():
    policy = build_policy(small_recipe())
    decoder = policy.action_decoder
    context, state = torch.rand(2, 16, 384), torch.rand(2, 19)
    for shape in ((2, 19), (2, 1, 19), (2, 15, 19), (2, 16, 18)):
        with pytest.raises(ValueError, match="Expected actions"):
            decoder(context, torch.rand(*shape), state_condition=state, ema_decoder=decoder)


@torch.no_grad()
def test_reject_broadcast_film_in_backbone_and_sampler():
    model = build_policy(small_recipe()).eval().action_backbone
    context, state = torch.rand(2, 16, 384), torch.rand(2, 19)
    actions, time = torch.rand(2, 16, 19), torch.rand(2)
    for batch, conditions in ((2, 1), (1, 2)):
        t, geometry, current = time[:conditions], context[:conditions], state[:conditions]
        with pytest.raises(ValueError, match="modulation batch"):
            model(actions[:batch], timestep=t, target_t=t, context=geometry, state_condition=current)
        predict = model.prepare_sampling(geometry, time, target_t=time, state_condition=current)
        with pytest.raises(ValueError, match="modulation batch"):
            predict(actions[:batch], 0)


@torch.no_grad()
def test_default_adaln_initialization_and_modulation_grid():
    torch.manual_seed(42)
    policy = build_policy(recipe()).eval()
    assert isinstance(policy.action_decoder, StateFiLMConsistencyFlow)
    model = policy.action_backbone
    assert isinstance(model, StateFiLMConsistencyDiTX)
    assert model.context_embedder.weight.shape == (768, 384)
    assert model.state_condition_scale == 1.0
    conditioner = model.state_conditioner
    assert [type(m) for m in conditioner] == [nn.Linear, nn.Mish, nn.Linear]
    assert conditioner[0].weight.shape == (768, 19) and conditioner[2].weight.shape == (768, 768)
    for layer in (conditioner[0], conditioner[2]):
        assert layer.weight.count_nonzero() and not layer.bias.count_nonzero()
    state = torch.stack((torch.zeros(19), torch.ones(19)))
    embedding = conditioner(state)
    assert embedding.shape == (2, 768) and torch.isfinite(embedding).all()
    t = torch.tensor([0.2, 0.2])
    dt = torch.full_like(t, 0.1)
    initial = model.compute_time_modulation(t, dt, state)
    assert initial.shape == (2, 12, 9, 768) and not initial.count_nonzero()
    assert not model.final_layer.ffn_final.fc2.weight.count_nonzero()
    activate_projections(model)
    train_grid = model.compute_time_modulation(t, dt, state)
    assert torch.isfinite(train_grid).all() and not torch.equal(train_grid[0], train_grid[1])
    captured = []
    model.adaln_modulation.register_forward_hook(lambda module, args, out: captured.append(out))
    geometry = torch.randn(2, 256, 384)
    predict = policy.action_decoder.prepare_sampling(geometry, torch.arange(10) / 10, 0.1, state_condition=state)
    grid, = captured
    assert grid.shape == (10, 2, 12, 9, 768) and torch.isfinite(grid).all()
    torch.testing.assert_close(grid[2], train_grid)
    assert (grid[:, 0] != grid[:, 1]).any(dim=-1).all()

    # Each unchanged DiTXBlock must receive all nine groups in projection order.
    received = []
    for block in model.ditx_blocks:
        assert type(block) is DiTXBlock
        block.register_forward_pre_hook(lambda module, args: received.append(args[1]))
    output = predict(torch.randn(2, 16, 19), 2)
    assert output.shape == (2, 16, 19) and torch.isfinite(output).all()
    assert torch.equal(torch.stack(received, dim=1), grid[2])
    time = model.timestep_and_target_t_fusion(torch.cat((model.timestep_embedder(t), model.target_t_embedder(dt)), -1))
    raw = model.adaln_modulation.projection(nn.functional.silu(time + embedding))
    torch.testing.assert_close(train_grid, raw.view(2, 12, 9, 768))


def test_action_repeat_teacher_and_gradient_alignment():
    torch.manual_seed(42)
    cfg = small_recipe("policy.decoder.action_repeat=2")
    policy = build_policy(cfg).train()
    model, decoder = policy.action_backbone, policy.action_decoder
    activate_projections(model)
    policy.normalizer["joint_state"].offset.fill_(0.25)
    policy.normalizer["action"].scale.fill_(0.5)
    optimizer = build_optimizer(policy, **cfg["optimizer"])
    ema = EMA(policy, cfg["ema"])
    teacher = ema.model.action_backbone
    assert teacher.state_conditioner[0].weight is not model.state_conditioner[0].weight
    calls = []

    def capture(module, args, kwargs):
        calls.append((module, kwargs, torch.is_grad_enabled()))

    model.register_forward_pre_hook(capture, with_kwargs=True)
    teacher.register_forward_pre_hook(capture, with_kwargs=True)
    batch = {"obs": observations(8), "action": torch.randn(8, 16, 19)}
    with (
        patch.object(decoder, "sample_flow_targets", wraps=decoder.sample_flow_targets) as flow,
        patch.object(decoder, "sample_consistency_targets", wraps=decoder.sample_consistency_targets) as consistency,
    ):
        loss, metrics = policy(batch, ema_decoder=ema.model.action_decoder)
    assert torch.isfinite(loss) and torch.equal(loss, metrics["loss_flow"] + metrics["loss_consistency"])
    # Six flow and two consistency observations, each repeated twice in action space.
    actions = (batch["action"] * 0.5).repeat_interleave(2, dim=0)
    states = (batch["obs"]["joint_state"][:, -1] + 0.25).repeat_interleave(2, dim=0)
    assert torch.equal(flow.call_args.args[0], actions[:12])
    assert torch.equal(consistency.call_args.args[0], actions[12:])
    (target_model, target, target_grad), (student_model, student, student_grad) = calls
    assert target_model is teacher and not target_grad and student_model is model and student_grad
    assert torch.equal(student["state_condition"], states)
    assert torch.equal(target["state_condition"], student["state_condition"][12:])
    assert student["context"].shape == (8, 16, 384)
    assert torch.equal(target["context"], student["context"][6:])
    assert len(student["x"]) == 16 and len(target["x"]) == 4

    loss.backward()
    for layer in (model.state_conditioner[0], model.state_conditioner[2], model.adaln_modulation.projection,
                  model.ditx_blocks[0].cross_attn.kv, policy.obs_encoder.patch_encoder.pool_projection,
                  policy.obs_encoder.patch_encoder.point_mlp[0]):
        grad = layer.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert all(p.grad is None for p in ema.model.parameters())
    before = teacher.state_conditioner[0].weight.clone()
    optimizer.step()
    ema.step(0)
    assert not torch.equal(before, teacher.state_conditioner[0].weight)
    torch.testing.assert_close(teacher.state_conditioner[0].weight, model.state_conditioner[0].weight)


@torch.no_grad()
def test_zero_state_scale_matches_original_consistency_flow():
    cfg = small_recipe(
        "policy.backbone.state_input_dim=19", "policy.backbone.state_condition_scale=0", "policy.decoder.action_repeat=2",
    )["policy"]
    base = {k: v for k, v in cfg["backbone"].items() if not k.startswith("state_")}
    # Independent, identically seeded action models, both with nonzero AdaLN and output weights.
    torch.manual_seed(42)
    reference = ConsistencyDiTX(horizon=16, action_dim=19, n_obs_steps=2, obs_token_dim=384, **base)
    torch.manual_seed(42)
    model = StateFiLMConsistencyDiTX(horizon=16, action_dim=19, n_obs_steps=2, obs_token_dim=384, **cfg["backbone"])
    for backbone in (reference, model):
        torch.manual_seed(43)
        activate_projections(backbone)
    plain = ConsistencyFlow(reference, **cfg["decoder"]).eval()
    film = StateFiLMConsistencyFlow(model, **cfg["decoder"]).eval()
    context, state = torch.randn(4, 16, 384), torch.randn(4, 19)
    actions, noise = torch.randn(4, 16, 19), torch.randn(4, 16, 19)
    torch.manual_seed(44)
    expected = plain(context, actions, ema_decoder=plain)
    torch.manual_seed(44)
    actual = film(context, actions, ema_decoder=film, state_condition=state)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for rtc in (None, RTCGuidance(actions[:, :4], offset=1, delay=2, cap=1.5)):
        expected = plain.conditional_sample(context, noise=noise, rtc=rtc)
        actual = film.conditional_sample(context, noise=noise, rtc=rtc, state_condition=state)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("rtc", [False, True])
def test_sampling_caches_and_each_velocity_condition(rtc):
    torch.manual_seed(42)
    cfg = small_recipe("policy.backbone.state_condition_scale=0.35")
    policy = build_policy(cfg).eval()
    model = policy.action_backbone
    activate_projections(model)
    obs = observations()
    obs["joint_state"][:, 0] = 20
    policy.normalizer["joint_state"].scale.fill_(0.5)
    policy.normalizer["action"].offset.fill_(1.0)
    current = obs["joint_state"][:, 1] * 0.5
    noise = torch.randn(2, 16, 19)
    prefix = torch.randn(2, 4, 19)
    options = {"rtc_prefix": prefix, "delay_steps": 2, "rtc_guidance_cap": 1.5} if rtc else {}
    with torch.no_grad():
        times = torch.arange(10) / 10
        time = model.time_condition(times, torch.full_like(times, 0.1))
        embedding = model.state_conditioner(current)
        expected = model.adaln_modulation(time[:, None] + 0.35 * embedding[None])

    layers, cached = [], []
    for layer in (policy.obs_encoder.patch_encoder, model.state_conditioner, model.adaln_modulation,
                  model.context_embedder, *(block.cross_attn.kv for block in model.ditx_blocks)):
        layer.register_forward_hook(lambda module, args, out: layers.append(module))
    model.register_forward_pre_hook(lambda module, args, kwargs: cached.append(kwargs["cached"]), with_kwargs=True)
    with torch.inference_mode():
        actions = policy.predict_action(obs, noise=noise, **options)
    assert actions.shape == (2, 15, 19) and torch.isfinite(actions).all()
    assert len(layers) == len(set(layers)) == 4 + len(model.ditx_blocks)
    assert len(cached) == 10
    assert all(kv is cached[0][1] for _, kv in cached)
    torch.testing.assert_close(torch.stack([modulation for modulation, _ in cached]), expected)
    assert not noise.requires_grad and all(p.grad is None for p in policy.parameters())
    if rtc:
        disabled = policy.predict_action(obs, noise=noise, rtc_prefix=prefix, delay_steps=2, rtc_guidance_cap=0)
        assert not torch.allclose(disabled, actions)
        with pytest.raises(ValueError, match="delay_steps"):
            policy.predict_action(obs, noise=noise, rtc_prefix=prefix, delay_steps=5, rtc_guidance_cap=1)
        with pytest.raises(ValueError, match="rtc_guidance_cap"):
            policy.predict_action(obs, noise=noise, rtc_prefix=prefix, rtc_guidance_cap=-1)


@torch.no_grad()
def test_generator_noise_and_euler_against_uncached_forward():
    torch.manual_seed(42)
    policy = build_policy(small_recipe()).eval()
    activate_projections(policy.action_backbone)
    policy.normalizer["action"].scale.fill_(2)
    policy.normalizer["action"].offset.fill_(0.5)
    obs = observations()
    noise = torch.randn(2, 16, 19, generator=torch.Generator().manual_seed(123))
    generated = policy.predict_action(obs, generator=torch.Generator().manual_seed(123))
    assert torch.equal(generated, policy.predict_action(obs, noise=noise))
    geometry, state = policy.encode_obs(obs)
    x = noise.clone()
    for step in range(10):
        velocity = policy.action_backbone(
            x=x, timestep=torch.full((2,), step / 10), target_t=torch.full((2,), 0.1),
            context=geometry, state_condition=state,
        )
        x = torch.add(x, velocity, alpha=0.1)
    torch.testing.assert_close(generated, ((x - 0.5) / 2)[:, 1:])
    # Changing one current state must affect only its own trajectory, even with identical noise.
    obs["joint_state"][0, 1] += 2
    updated = policy.predict_action(obs, noise=noise)
    assert not torch.allclose(updated[0], generated[0])
    torch.testing.assert_close(updated[1], generated[1])


def test_restore_ema_for_deployment_and_rtc(tmp_path):
    cfg = small_recipe()
    cfg.update(control_dt_s=0.0625, data_processing=None)
    policy = build_policy(cfg)
    activate_projections(policy.action_backbone)
    ema = EMA(policy, cfg["ema"])
    save_checkpoint(tmp_path / "checkpoints/latest.pt", {
        "global_step": 0, "effective_config": cfg, "ema_model_state": ema.model.state_dict(),
    })
    runtime = load_policy(tmp_path, device="cpu")
    assert runtime.info.supports_rtc and runtime.info.weights == "ema" and runtime.info.n_action_steps == 8
    torch.testing.assert_close(runtime.model.action_backbone.state_conditioner.state_dict(),
                               ema.model.action_backbone.state_conditioner.state_dict())
    obs = observations(batch=1)
    history = {k: v[0].numpy() for k, v in obs.items()}
    noise = torch.zeros(1, 16, 19)
    prefix = torch.ones(1, 4, 19)
    actions = runtime.predict(history, noise=noise[0], rtc_prefix=prefix[0], delay_steps=2, rtc_guidance_cap=1.0)
    expected = ema.model.predict_action(obs, noise=noise, rtc_prefix=prefix, delay_steps=2, rtc_guidance_cap=1.0)
    torch.testing.assert_close(torch.from_numpy(actions), expected[0])
