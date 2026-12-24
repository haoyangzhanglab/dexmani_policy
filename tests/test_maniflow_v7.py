"""CPU checks for the RGB-only ManiFlow recipe, without downloading weights."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from timm.layers import PatchEmbed
from torch import nn

from dexmani_policy import train
from dexmani_policy.common.io import load_checkpoint, save_checkpoint
from dexmani_policy.common.observations import observation_tensors
from dexmani_policy.deployment import load_policy
from dexmani_policy.models.action.backbones.ditx import ConsistencyDiTX
from dexmani_policy.models.action.denoising.consistency_flow import ConsistencyFlow
from dexmani_policy.models.build import build_policy
from dexmani_policy.models.obs.rgb.base import build_rgb_encoder
from dexmani_policy.models.obs.rgb.resampler import MultiLayerFusion, QueryResampler
from dexmani_policy.policies.maniflow_v7 import ManiFlowV7ObsEncoder, ManiFlowV7Policy
from dexmani_policy.training.optimization import EMA, build_optimizer
from dexmani_policy.training.trainer import restore_optimizer


def recipe(*overrides, name="maniflow_v7"):
    with initialize_config_dir(version_base=None, config_dir=str(Path(train.__file__).parent / "configs")):
        cfg = compose(config_name=name, overrides=["output_dir=.", *overrides])
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


class FakeDINO(nn.Module):
    """Keep the patch grid and a real frozen parameter for training and restore tests."""

    num_features = 384
    num_prefix_tokens = 5

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=None, patch_size=16, embed_dim=self.num_features)
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(12))

    def forward_intermediates(self, images, *, indices, **kwargs):
        assert not torch.is_grad_enabled()
        patches = self.patch_embed(images)
        return [patches.roll(i, dims=-1) for i in indices]


@pytest.fixture
def small_config(monkeypatch):
    torch.manual_seed(42)
    monkeypatch.setattr("timm.create_model", lambda **kwargs: FakeDINO())
    cfg = recipe("policy.encoder.rgb.image_size=[32,48]", "policy.encoder.vision_batch_size=3")
    cfg["policy"]["backbone"].update(hidden_dim=64, n_layers=1)
    cfg["shape_meta"] = {"joint_state": [19], "rgb": [16, 48, 3], "action": [19]}
    cfg.update(control_dt_s=0.05, data_processing=None)
    return cfg


def check_gradients(module):
    for name, param in module.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), name


@pytest.mark.parametrize("field, value", [
    ("rgb.out_dim", 512),
    ("rgb.out_dim", -1),
    ("fusion.feature_dim", 512),
    ("fusion.output_dim", 256),
    ("state_out_dim", 256),
    ("resampler.num_heads", 7),
    ("resampler.num_heads", 0),
    ("resampler.num_queries", 0),
    ("resampler.num_layers", -1),
    ("resampler.mlp_ratio", 0),
    ("resampler.dropout", -0.1),
    ("resampler.dropout", 1.0),
    ("vision_batch_size", 0),
    ("vision_batch_size", -1),
    ("vision_batch_size", 1.5),
    ("vision_batch_size", True),
    ("fusion.layer_indices", 3),
    ("fusion.layer_indices", []),
    ("fusion.layer_indices", [6, 6, 10]),
    ("fusion.layer_indices", [8, 6, 10]),
    ("fusion.layer_indices", [-1, 8, 10]),
    ("fusion.layer_indices", [6, 8, 12]),
    ("fusion.layer_indices", [6, 8, 10.0]),
])
def test_invalid_encoder_config(small_config, field, value):
    cfg = small_config["policy"]["encoder"]
    section, _, key = field.rpartition(".")
    target = cfg[section] if section else cfg
    target[key] = value
    with pytest.raises(ValueError, match=field):
        ManiFlowV7ObsEncoder(state_dim=19, n_obs_steps=2, **cfg)


@pytest.mark.parametrize("native_dim, out_dim", [(384, 512), (512, 384), (512, 512)])
def test_native_intermediate_width(small_config, monkeypatch, native_dim, out_dim):
    monkeypatch.setattr(FakeDINO, "num_features", native_dim)
    cfg = small_config["policy"]["encoder"]
    # Hydra ties these two widths together even when the backbone width differs.
    cfg["rgb"]["out_dim"] = cfg["fusion"]["feature_dim"] = out_dim
    with pytest.raises(ValueError, match="native DINOv3 intermediate features"):
        ManiFlowV7ObsEncoder(state_dim=19, n_obs_steps=2, **cfg)


def test_boundary_layers_without_chunking(small_config):
    cfg = small_config["policy"]["encoder"]
    cfg["vision_batch_size"] = None
    cfg["fusion"]["layer_indices"] = [0, 11]
    encoder = ManiFlowV7ObsEncoder(state_dim=19, n_obs_steps=2, **cfg)
    assert len(encoder.fusion.norms) == 2
    assert encoder.encode_images(torch.zeros(2, 3, 32, 48, dtype=torch.uint8)).shape == (2, 64, 384)


@pytest.mark.parametrize("rgb_shape, state_shape, field", [
    ((2, 32, 48), (2, 19), "rgb"),
    ((2, 1, 32, 48), (2, 19), "rgb"),
    ((2, 3, 32, 48), (2, 1, 19), "joint_state"),
    ((2, 3, 32, 48), (2, 18), "joint_state"),
    ((2, 3, 32, 48), (4, 19), "same BT"),
    ((3, 3, 32, 48), (3, 19), "n_obs_steps"),
    ((2, 3, 48, 32), (2, 19), "image_size"),
    ((2, 3, 32, 47), (2, 19), "patch size"),
])
def test_invalid_observation_shapes(small_config, rgb_shape, state_shape, field):
    encoder = ManiFlowV7ObsEncoder(state_dim=19, n_obs_steps=2, **small_config["policy"]["encoder"])
    obs = {"rgb": torch.zeros(rgb_shape, dtype=torch.uint8), "joint_state": torch.zeros(state_shape)}
    with pytest.raises(ValueError, match=field):
        encoder(obs)


@torch.no_grad()
def test_dinov3_intermediates():
    # Run the installed timm EVA itself with random weights and a rectangular grid.
    cfg = recipe("policy.encoder.rgb.image_size=[48,64]")["policy"]["encoder"]
    encoder = build_rgb_encoder(**cfg["rgb"])
    backbone = encoder.backbone
    assert len(backbone.blocks) == 12 and backbone.num_prefix_tokens == 5
    blocks = []
    for block in backbone.blocks:
        block.register_forward_hook(lambda module, args, output: blocks.append(output))
    rgb = torch.randint(256, (2, 3, 48, 64), dtype=torch.uint8)
    with patch.object(backbone, "forward_intermediates", wraps=backbone.forward_intermediates) as forward:
        features = encoder.forward_intermediates(rgb, cfg["fusion"]["layer_indices"])
    assert forward.call_args.kwargs == {
        "indices": [6, 8, 10], "output_fmt": "NLC", "norm": False, "stop_early": True, "intermediates_only": True,
    }
    assert len(blocks) == 11 and len(features) == 3
    for feature, index in zip(features, (6, 8, 10), strict=True):
        assert feature.shape == (2, 12, 384)
        torch.testing.assert_close(feature, blocks[index][:, 5:])


def test_multi_layer_fusion():
    fusion = MultiLayerFusion(**recipe()["policy"]["encoder"]["fusion"])
    assert len(set(fusion.norms)) == 3 and fusion.projection.weight.shape == (384, 1152)
    features = [torch.randn(2, 12, 384) for _ in range(3)]
    with pytest.raises(ValueError):
        fusion(features[:-1])
    fused = fusion(features)
    assert fused.shape == (2, 12, 384)
    fused.backward(torch.randn_like(fused))
    check_gradients(fusion)


def test_query_resampler():
    resampler = QueryResampler(**recipe()["policy"]["encoder"]["resampler"])
    assert resampler.queries.shape == (1, 64, 384) and len(resampler.blocks) == 2
    tokens = resampler(torch.randn(2, 12, 384))
    assert tokens.shape == (2, 64, 384) and torch.isfinite(tokens).all()
    assert not torch.allclose(tokens[0], tokens[1])
    tokens.backward(torch.randn_like(tokens))
    check_gradients(resampler)
    assert resampler.queries.grad.abs().sum() > 0


def test_frame_order_and_chunk_gradients(small_config):
    encoder = ManiFlowV7ObsEncoder(state_dim=19, n_obs_steps=2, **small_config["policy"]["encoder"])
    rgb = torch.randint(256, (4, 3, 32, 48), dtype=torch.uint8)
    states = torch.randn(4, 19)
    obs = {"rgb": rgb, "joint_state": states}
    # Split after frame 0 of the second sample, inside an observation history.
    with patch.object(encoder, "encode_images", wraps=encoder.encode_images) as encode:
        chunked = encoder(obs)
    assert [call.args[0].shape[0] for call in encode.call_args_list] == [3, 1]
    assert chunked.shape == (2, 130, 384)
    encoder.vision_batch_size = None
    dense = encoder(obs)
    torch.testing.assert_close(chunked, dense)
    grad = torch.randn_like(dense) / dense.numel() ** 0.5
    params = (encoder.fusion.projection.weight, encoder.resampler.queries)
    torch.testing.assert_close(torch.autograd.grad(chunked, params, grad), torch.autograd.grad(dense, params, grad))

    with torch.no_grad():
        frames = chunked.reshape(4, 65, 384)
        visual = torch.cat([encoder.encode_images(frame) for frame in rgb.split(1)])
        state = encoder.state_encoder(states)
        torch.testing.assert_close(frames[:, :-1], encoder.visual_norm(visual) + encoder.token_type_embedding[:, :1])
        torch.testing.assert_close(frames[:, -1], encoder.state_norm(state) + encoder.token_type_embedding[:, 1])
        states[2].add_(1)
        changed = encoder(obs).reshape_as(frames)
        torch.testing.assert_close(changed[:, :-1], frames[:, :-1])
        torch.testing.assert_close(changed[[0, 1, 3], -1], frames[[0, 1, 3], -1])
        assert not torch.allclose(changed[2, -1], frames[2, -1])


def test_policy_training_and_restore(small_config, tmp_path):
    cfg = small_config
    policy = build_policy(cfg).train()
    assert isinstance(policy, ManiFlowV7Policy) and policy.requires_ema_for_loss
    assert isinstance(policy.action_backbone, ConsistencyDiTX) and isinstance(policy.action_decoder, ConsistencyFlow)
    encoder = policy.obs_encoder
    dino = encoder.rgb_encoder.backbone
    assert not dino.training and all(not p.requires_grad for p in dino.parameters())
    optimizer = build_optimizer(policy, **cfg["optimizer"])
    optimized = {p for group in optimizer.param_groups for p in group["params"]}
    assert optimized == {p for p in policy.parameters() if p.requires_grad}
    assert optimized.isdisjoint(dino.parameters())
    ema = EMA(policy, cfg["ema"])
    teacher = ema.model.obs_encoder
    assert all(p is q for p, q in zip(dino.parameters(), teacher.rgb_encoder.backbone.parameters(), strict=True))
    frozen = dino.patch_embed.proj.weight.detach().clone()
    rgb = np.random.default_rng(42).integers(256, size=(2, 2, 16, 48, 3), dtype=np.uint8)
    raw = {"rgb": rgb, "joint_state": torch.randn(2, 2, 19).numpy()}
    obs = observation_tensors(raw, cfg["policy"]["encoder"]["rgb"])
    assert obs["rgb"].dtype == torch.uint8 and obs["rgb"].shape == (2, 2, 3, 32, 48)
    torch.testing.assert_close(obs["rgb"][:, :, :, 8:24], torch.from_numpy(rgb).movedim(-1, 2))
    assert not obs["rgb"][:, :, :, :8].any() and not obs["rgb"][:, :, :, 24:].any()
    batch = {"obs": obs, "action": torch.randn(2, 16, 19)}
    # The zero-initialized output and AdaLN gates need two updates before context gradients flow.
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = policy(batch, ema_decoder=ema.model.action_decoder)
        torch.testing.assert_close(loss, metrics["loss_flow"] + metrics["loss_consistency"])
        assert torch.isfinite(loss) and all(value > 0 for value in metrics.values())
        loss.backward()
        optimizer.step()
        before = teacher.resampler.queries.clone()
        ema.step(step)
    check_gradients(encoder)
    for param in (encoder.fusion.projection.weight, encoder.resampler.queries,
                  encoder.state_encoder[0].weight, encoder.token_type_embedding):
        assert param in optimized and param.grad.abs().sum() > 0
    assert all(p.grad is None for p in ema.model.parameters())
    torch.testing.assert_close(dino.patch_embed.proj.weight, frozen, rtol=0, atol=0)
    assert not torch.equal(before, teacher.resampler.queries)
    expected = before.lerp(encoder.resampler.queries.detach(), 1 - ema.get_decay(step))
    torch.testing.assert_close(teacher.resampler.queries, expected)

    path = tmp_path / "checkpoints/latest.pt"
    save_checkpoint(path, {
        "effective_config": cfg, "global_step": 3, "model_state": policy.state_dict(),
        "ema_model_state": ema.model.state_dict(), "optimizer_state": optimizer.state_dict(),
    })
    checkpoint = load_checkpoint(path)
    restored = build_policy(cfg, state_dict=checkpoint["model_state"])
    resumed = build_optimizer(restored, **cfg["optimizer"])
    restored_ema = EMA(restored, cfg["ema"])
    restore_optimizer(resumed, restored_ema, checkpoint)
    torch.testing.assert_close(resumed.state[restored.obs_encoder.resampler.queries],
                               optimizer.state[encoder.resampler.queries])
    torch.testing.assert_close(restored_ema.model.encode_obs(obs), ema.model.encode_obs(obs))
    runtime = load_policy(tmp_path, device="cpu")
    assert runtime.info.weights == "ema" and runtime.info.supports_rtc
    history = {key: value[0] for key, value in raw.items()}
    noise = np.zeros(runtime.info.noise_shape, dtype=np.float32)
    actions = runtime.predict(history, noise=noise)
    guided = runtime.predict(history, noise=noise, rtc_prefix=actions[:2] + 1, delay_steps=1, rtc_guidance_cap=1.0)
    assert actions.shape == guided.shape == (15, 19) and not np.allclose(actions, guided)


def test_hydra_recipe():
    cfg = recipe()
    base = recipe(name="maniflow")
    assert cfg["policy_name"] == "maniflow_v7" and cfg["optimizer"]["obs_lr"] > 0
    assert cfg["dataset"]["sensor_modalities"] == ["joint_state", "rgb"]
    assert cfg["dataset"]["stream_fields"] == ["rgb"] and cfg["normalization"]["rgb"] == "identity"
    assert cfg["initialization"]["rgb"] == "data/pretrained/dinov3-small"
    rgb = cfg["policy"]["encoder"]["rgb"]
    assert rgb["name"] == "dinov3" and rgb["tune_mode"] == "freeze" and rgb["image_size"] == [224, 224]
    for key in ("horizon", "n_obs_steps", "n_action_steps", "ema", "optimizer"):
        assert cfg[key] == base[key]
    for key in ("backbone", "decoder"):
        assert cfg["policy"][key] == base["policy"][key]


@torch.no_grad()
def test_dexjoco_override(small_config):
    cfg = recipe("eval=dexjoco", "policy.encoder.rgb.image_size=[32,48]")
    assert cfg["dataset"]["sensor_modalities"] == ["proprio", "rgb"]
    assert cfg["action_key"] == "action_rotvec" and cfg["policy"]["center_rotvec"]
    cfg["policy"]["backbone"] = small_config["policy"]["backbone"]
    cfg["shape_meta"] = {"proprio": [23], "rgb": [32, 48, 3], "action": [22]}
    policy = build_policy(cfg).eval()
    assert policy.obs_encoder.state_encoder[0].in_features == 23
    obs = {"proprio": torch.randn(1, 2, 23), "rgb": torch.randint(256, (1, 2, 3, 32, 48), dtype=torch.uint8)}
    assert policy.predict_action(obs).shape == (1, 15, 22)
    actions = torch.randn(1, 16, 22) * 0.1
    torch.testing.assert_close(policy.decode_actions(policy.encode_actions(actions)), actions)
