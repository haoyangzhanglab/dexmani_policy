from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from dexmani_policy.agents.obs_encoder.xhand_tactile import XHandForceEncoder
from dexmani_policy.agents.policies.adaptac import AdapTac
from dexmani_policy.common.config import TACTILE_FEATURE_SHAPES, InvalidObservationError
from dexmani_policy.datasets.variants.tactile import AdapTacDataset
from dexmani_policy.deployment import PolicyRuntime
from dexmani_policy.training.optimization import backward_microbatches


@pytest.mark.parametrize("field", sorted(TACTILE_FEATURE_SHAPES))
@pytest.mark.parametrize("pad_before", [1, 3])
def test_episode_force_alignment(make_store, pad_before, field):
    ends = [6, 10, 11]
    ids = np.arange(1, 12, dtype=np.float32)
    shape = TACTILE_FEATURE_SHAPES[field]
    force = np.broadcast_to(ids.reshape(-1, *(1,) * len(shape)), (len(ids), *shape)).copy()
    path = make_store(ends, action=ids[:, None], **{field: force})
    dataset = AdapTacDataset(
        path, sensor_modalities=[field], horizon=4, obs_horizon=2,
        pad_before=pad_before, pad_after=3,
    )
    seen = []
    indices = range(len(dataset))
    windows = zip(*dataset.sampler.window_info(indices))
    for item, (first, start, end) in zip(dataset.__getitems__(indices), windows):
        assert set(item) == {"obs", "action", "future_force"}
        q = max(start, first + 1)
        seen.append(q)
        assert item["future_force"].shape == (3, *shape)
        expected = torch.from_numpy(force[np.minimum(q + np.arange(1, 4), end - 1)])
        torch.testing.assert_close(item["future_force"], expected)
        torch.testing.assert_close(
            item["obs"][field], torch.from_numpy(force[[max(start, q - 1), q]]),
        )
        assert item["action"][1, 0] == ids[q]
    assert set(seen) == {0, 1, 2, 3, 4, 6, 7, 8}


@pytest.mark.parametrize("field", sorted(TACTILE_FEATURE_SHAPES))
@pytest.mark.parametrize(("row", "bad"), [
    pytest.param(8, np.nan, id="history-nan"),
    pytest.param(8, np.inf, id="history-inf"),
    pytest.param(9, np.nan, id="future-only-nan"),
    pytest.param(9, -np.inf, id="future-only-inf"),
])
def test_nonfinite_force_reports_source(make_store, field, row, bad):
    shape = TACTILE_FEATURE_SHAPES[field]
    channel = tuple(size - 1 for size in shape)
    force = np.zeros((10, *shape), dtype=np.float32)
    force[(row, *channel)] = bad
    path = make_store([5, 10], **{field: force})
    # The last frame of each episode can only be a future target.
    dataset = AdapTacDataset(path, sensor_modalities=[field], horizon=4, obs_horizon=2, pad_before=1, pad_after=3)
    with pytest.raises(InvalidObservationError) as exc:
        dataset.validate_training_data()
    message = str(exc.value)
    rows = "[6,9)" if row == 8 else "[9,10)"
    for detail in (f"field={field}", f"path={path}", "episode=1", f"rows={rows}", f"row={row}", f"channel={channel}"):
        assert detail in message


def tiny_policy():
    policy = AdapTac(
        horizon=4, n_obs_steps=2, n_action_steps=2, action_dim=19, tactile_encoder=XHandForceEncoder(),
        pc_dim=3, num_points=8, feature_dim=16, state_out_dim=4,
        pc_encoder_config={"channels": 24, "num_heads": 4, "num_patches": 3, "group_size": 2,
                           "depth": 1, "local_hidden_dim": 4},
        diffusion_step_embed_dim=16, down_dims=(8, 16), kernel_size=3, n_groups=2,
        num_training_steps=100, num_inference_steps=2, force_num_inference_steps=4,
        force_predictor_config={"depth": 1, "num_heads": 2, "embed_dim": 16, "dropout": 0.1},
        fusion_num_heads=2, fusion_dropout=0.1,
    )
    policy.configure_normalizer(
        {"point_cloud": 3, "joint_state": 19, "finger_tactile_force": 15, "action": 19}, {"action": (19,)},
    )
    return policy


def make_batch(batch_size, device="cpu"):
    return {
        "obs": {
            "point_cloud": torch.randn(batch_size, 2, 8, 3, device=device),
            "joint_state": torch.randn(batch_size, 2, 19, device=device),
            "finger_tactile_force": torch.randn(batch_size, 2, 5, 3, device=device),
        },
        "action": torch.randn(batch_size, 4, 19, device=device),
        "future_force": torch.randn(batch_size, 3, 5, 3, device=device),
    }


def test_force_forward_diffusion_and_full_horizon_mse():
    torch.manual_seed(9)
    policy = tiny_policy()
    predictor = policy.force_predictor
    scheduler = predictor.noise_scheduler
    assert isinstance(scheduler, DDIMScheduler)
    assert scheduler.config.prediction_type == "sample"
    assert scheduler.config.beta_schedule == "squaredcos_cap_v2"
    assert scheduler.config.num_train_timesteps == 100 and not scheduler.config.clip_sample
    batch = make_batch(6)
    _, _, condition = policy._encode_force_inputs(batch["obs"])
    force = batch["future_force"].flatten(2)
    force[:, -1] = 7  # A tail outside [-1, 1] contributes to both noising and MSE.
    calls = []

    def record(module, args, kwargs):
        calls.append(kwargs)

    with predictor.model.register_forward_pre_hook(record, with_kwargs=True):
        rng = torch.get_rng_state()
        loss, prediction = predictor.compute_loss_and_prediction(condition, force)
    assert len(calls) == 1
    torch.set_rng_state(rng)
    noise = torch.randn_like(force)
    timesteps = torch.randint(100, (6,))
    assert timesteps.unique().numel() > 1
    assert torch.equal(calls[0]["timestep"], timesteps)
    torch.testing.assert_close(calls[0]["x"], scheduler.add_noise(force, noise, timesteps))
    assert calls[0]["context"] is condition
    assert prediction.shape == force.shape
    torch.testing.assert_close(loss, F.mse_loss(prediction, force))
    loss.backward()
    assert predictor.model.head.weight.grad.norm() > 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable in this process",
))])
def test_action_gradient_and_shared_ddim_inference(device):
    torch.manual_seed(7)
    policy = tiny_policy().to(device)
    policy.force_loss_weight = 0
    batch = make_batch(2, device)
    predictor = policy.force_predictor
    calls, guides = [], []

    def record_force(module, args, kwargs, output):
        calls.append((kwargs["x"], kwargs["timestep"], output))

    def record_guide(module, args):
        guides.append(args[2])

    with (
        predictor.model.register_forward_hook(record_force, with_kwargs=True),
        policy.force_fusion.register_forward_pre_hook(record_guide),
    ):
        loss, metrics = policy(batch)
        loss.backward()
        torch.testing.assert_close(loss, metrics["loss_action"])
        assert predictor.model.head.weight.grad.isfinite().all()
        assert predictor.model.head.weight.grad.norm() > 0
        assert len(calls) == 1
        current_force = batch["obs"]["finger_tactile_force"].flatten(2)
        torch.testing.assert_close(guides[0], torch.cat((current_force, calls[0][2]), dim=1).flatten(1))
        calls.clear()
        policy.eval()
        generator = torch.Generator(device=device).manual_seed(12)
        xyz = batch["obs"]["point_cloud"]
        obs = {key: value.cpu() for key, value in batch["obs"].items()}
        obs["point_cloud"] = torch.cat((xyz, torch.full_like(xyz, torch.nan)), dim=-1).cpu()
        actions = policy.predict_action(obs, generator=generator)["future_actions"]
    assert actions.shape == (2, 3, 19) and actions.isfinite().all()
    reference = DDIMScheduler.from_config(predictor.noise_scheduler.config)
    reference.set_timesteps(4)
    force = torch.randn((2, 3, 15), device=device, generator=generator.manual_seed(12))
    assert len(calls) == len(reference.timesteps) and len(guides) == 2
    for (model_input, timestep, output), t in zip(calls, reference.timesteps):
        torch.testing.assert_close(model_input, force)
        assert timestep.item() == t.item()
        force = reference.step(output, t.item(), force).prev_sample
    assert force.shape == (2, policy.future_steps, policy.force_dim)
    torch.testing.assert_close(guides[1], torch.cat((current_force, force), dim=1).flatten(1))


def test_deployment_rtc_prefix_matches_tensor_inference():
    torch.manual_seed(12)
    model = tiny_policy().eval()
    info = SimpleNamespace(rgb_preprocessing={}, inference_steps=2, control_action_dim=19, future_steps=3)
    runtime = PolicyRuntime(model, info, seed=5)
    obs = make_batch(1)["obs"]
    history = {key: value[0].numpy() for key, value in obs.items()}
    prefix = torch.randn(1, 2, 19)
    options = {"delay_steps": 1, "rtc_guidance_cap": 1.0}
    with torch.inference_mode():
        expected = model.predict_action(
            obs, rtc_prefix=prefix, generator=torch.Generator().manual_seed(5), **options,
        )["future_actions"][0]
    actual = runtime.predict(history, rtc_prefix=prefix[0].numpy(), **options)
    np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-6, atol=1e-6)


def test_unequal_microbatch_sample_weighting():
    torch.manual_seed(13)
    model = tiny_policy()
    model.force_loss_weight = 0.4
    batches = [make_batch(2), make_batch(1)]
    batches[1]["future_force"] *= 5
    rng = torch.get_rng_state()
    (first, a), (last, b) = [model(batch) for batch in batches]
    ((2 * first + last) / 3).backward()
    expected = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    torch.set_rng_state(rng)

    def forward(microbatch, *, log_metrics):
        batch, kwargs = microbatch
        loss, metrics = model(batch, log_metrics=log_metrics, **kwargs)
        return loss, metrics, len(batch["action"])

    finite, metrics = backward_microbatches(
        model.training_microbatches(batches, None), 2, list(model.parameters()), forward,
        device="cpu", log_metrics=True,
    )
    assert finite
    for key in ("loss_action", "loss_force", "loss_force_weighted", "loss"):
        torch.testing.assert_close(metrics[key].float(), (2 * a[key] + b[key]) / 3)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, expected[name], atol=1e-6, rtol=2e-5)
