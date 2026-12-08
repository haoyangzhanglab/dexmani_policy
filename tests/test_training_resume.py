import random
from shutil import copyfile, copytree
from unittest.mock import call, patch

import numpy as np
import pytest
import torch
import zarr
from omegaconf import OmegaConf
from torch import nn

from dexmani_policy.common.checkpoint import (
    Checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from dexmani_policy.common.config import InvalidObservationError
from dexmani_policy.common.pytorch_util import get_rng_state, set_rng_state, set_seed
from dexmani_policy.training.config import assemble_policy_config, load_config
from dexmani_policy.training.optimization import EMA
from dexmani_policy.training.pretrain.obs import afro
from dexmani_policy.training.resume import prepare_resume
from dexmani_policy.training.trainer import build_trainer, run_trainer


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable in this process",
))])
def test_checkpoint_rng_round_trip(tmp_path, device):
    def draw():
        values = [random.gauss(0, 1), random.random(), np.random.randn(3), torch.randn(4)]
        if device == "cuda":
            values.append(torch.randn(4, device=device).cpu())
        return values

    set_seed(7)
    draw()  # Include the cached Python and NumPy Gaussian samples.
    checkpoint = Checkpoint(3, {}, {}, {}, {}, rng_state=get_rng_state(device))
    path = save_checkpoint(tmp_path / "checkpoint.pt", checkpoint)
    expected = draw()
    set_seed(99)
    saved = load_checkpoint(path)
    set_rng_state(saved.require_rng_state(device), device)
    for actual, reference in zip(draw(), expected):
        np.testing.assert_array_equal(actual, reference)
    if device == "cpu":
        with pytest.raises(ValueError, match="requires a saved CUDA RNG state"):
            saved.require_rng_state("cuda")


@pytest.mark.parametrize("delay,decay_steps", [
    (0, [0, 0, 1, 2, 3, 4, 5, 6, 7, 8]),
    (2, [0, 0, 0, 0, 1, 2, 3, 4, 5, 6]),
])
def test_ema_decay_uses_optimizer_update_index(delay, decay_steps):
    ema = EMA(nn.Linear(1, 1), nn.Linear(1, 1), update_after_step=delay, inv_gamma=2, power=0.75)
    for index, k in enumerate(decay_steps):
        assert ema.get_decay(index) == pytest.approx(1 - (1 + k / 2) ** -0.75)


@pytest.fixture
def trained_run(tmp_path, make_store):
    rng = np.random.default_rng(8)
    path = make_store([15], action=rng.normal(size=(15, 19)).astype("f4"),
                      joint_state=rng.normal(size=(15, 19)).astype("f4"),
                      point_cloud=rng.normal(size=(15, 4, 3)).astype("f4"))
    cfg = load_config("dp3", [
        f"zarr_path={path}", f"workspace.output_dir={tmp_path}/train", "+workspace.wandb_enabled=false",
        "training.device=cpu", "training.loop.total_train_steps=5", "training.loop.gradient_accumulation_steps=2",
        "training.lr_warmup_steps=0", "dataloader.num_workers=0", "dataloader.pin_memory=false",
        "dataloader.batch_size=2", "horizon=4", "n_obs_steps=2", "n_action_steps=2",
        "agent.pc_out_dim=8", "agent.diffusion_step_embed_dim=8", "agent.down_dims=[8]", "agent.n_groups=2",
        "+dataset.augmentation_cfg.state.noise={noise_std:0.002,prob:0.5}",
    ])
    zarr.open_group(str(path), mode="a").attrs.update(task_name=cfg.task_name, action_space="joint", dt=0.1)
    trainer = build_trainer(assemble_policy_config(cfg))
    assert trainer.ema_updater is not None
    with patch.object(trainer.ema_updater, "step", wraps=trainer.ema_updater.step) as updates:
        run_trainer(trainer)
    assert updates.call_args_list == [call(index) for index in range(5)]
    return trainer.checkpoint_dir


def test_resume_matches_uninterrupted_updates(tmp_path, trained_run, monkeypatch):
    run = tmp_path / "resumed"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    copyfile(trained_run / "step_00000002.pt", checkpoints / "latest.pt")
    revision = OmegaConf.load(trained_run.parent / "config.yaml").code_revision
    assert load_checkpoint(checkpoints / "latest.pt").effective_config["code_revision"] == revision
    monkeypatch.setenv("DEXMANI_POLICY_GIT_COMMIT", "b" * 40)
    monkeypatch.setenv("DEXMANI_POLICY_GIT_DIRTY", "false")
    trainer = prepare_resume(run, num_workers=2)
    assert OmegaConf.load(run / "config.yaml").code_revision == revision
    assert trainer.global_step == 2 < trainer.updates_per_epoch
    # Initialization (including compiler setup) may draw random numbers after building the trainer.
    with patch.object(trainer, "compile_models", side_effect=lambda: set_seed(91)):
        run_trainer(trainer)
    for step in range(3, 6):
        name = f"step_{step:08d}.pt"
        actual, expected = load_checkpoint(checkpoints / name), load_checkpoint(trained_run / name)
        assert actual.effective_config["code_revision"] == revision
        assert actual.global_step == expected.global_step == step
        for field in ("model_state", "ema_model_state"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
        torch.testing.assert_close(actual.optimizer_state["state"], expected.optimizer_state["state"], rtol=0, atol=0)
        assert actual.optimizer_state["param_groups"] == expected.optimizer_state["param_groups"]
        assert actual.scheduler_state == expected.scheduler_state
        actual_rng, expected_rng = actual.require_rng_state("cpu"), expected.require_rng_state("cpu")
        assert torch.equal(actual_rng["torch"], expected_rng["torch"])
        for key in ("python", "numpy"):
            assert actual_rng[key] == expected_rng[key]


def test_missing_rng_rejects_resume_and_allows_weight_initialization(tmp_path, trained_run):
    run = tmp_path / "no_rng"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    state = vars(load_checkpoint(trained_run / "step_00000002.pt"))
    del state["rng_state"]
    torch.save(state, checkpoints / "latest.pt")
    with pytest.raises(ValueError, match="resume requires checkpoint rng_state"):
        prepare_resume(run)
    cfg = OmegaConf.create(state["effective_config"])
    cfg.initialization.policy = str(checkpoints / "latest.pt")
    cfg.workspace.output_dir = str(tmp_path / "fresh")
    trainer = build_trainer(cfg)
    try:
        assert trainer.global_step == 0
        torch.testing.assert_close(trainer.model.state_dict(), state["model_state"], atol=0, rtol=0)
    finally:
        trainer.close()


def test_training_rejects_changed_action(tmp_path, trained_run):
    source = trained_run / "step_00000002.pt"
    cfg = OmegaConf.create(load_checkpoint(source).effective_config)
    original = cfg.dataset.zarr_path
    new_path = copytree(original, tmp_path / "new.zarr")
    zarr.open_group(str(new_path), mode="a")["data/action"][5, 3] = np.nan
    cfg.zarr_path = cfg.dataset.zarr_path = str(new_path)
    cfg.workspace.output_dir = str(tmp_path / "fresh")

    run = tmp_path / "resume"
    (run / "checkpoints").mkdir(parents=True)
    copyfile(source, run / "checkpoints/latest.pt")
    zarr.open_group(original, mode="a")["data/action"][5, 3] = np.nan
    with patch("dexmani_policy.agents.policies.base.Policy.load_weights") as load:
        with pytest.raises(InvalidObservationError, match=r"field=action,.*row=5,.*channel=\(3,\)"):
            build_trainer(cfg)
        cfg.initialization.policy = str(source)
        cfg.workspace.output_dir = str(tmp_path / "warm")
        for initialize in (lambda: build_trainer(cfg), lambda: prepare_resume(run)):
            with pytest.raises(InvalidObservationError, match=r"field=action,.*row=5,.*channel=\(3,\)"):
                initialize()
        load.assert_not_called()


def test_observation_pretrain_resume(tmp_path, make_store):
    points = np.random.default_rng(4).normal(size=(10, 3, 3)).astype("f4")
    path = make_store([5, 10], point_cloud=points)
    options = [
        "--device", "cpu", "--num-workers", "0", "--no-wandb", f"zarr_path={path}",
        "dataset.horizon=2", "dataset.frame_stride=1", "dataset.pad_after=0", "dataset.val_episodes=1",
        "training.num_epochs=1", "training.val_every_epochs=1", "training.lr_warmup_steps=0",
        "dataloader.batch_size=2", "dataloader.pin_memory=false",
    ]
    reference, resumed = tmp_path / "reference", tmp_path / "resumed"
    afro.main([*options, f"workspace.output_dir={reference}"])
    afro.main([*options, f"workspace.output_dir={resumed}", "--max-updates", "1"])
    afro.main(["--resume-from", str(resumed), "--no-wandb"])
    expected, actual = [load_checkpoint(run / "checkpoints/latest.pt") for run in (reference, resumed)]
    assert actual.global_step == expected.global_step == 2
    assert actual.effective_config["code_revision"] == OmegaConf.load(resumed / "config.yaml").code_revision
    torch.testing.assert_close(actual.model_state, expected.model_state, rtol=0, atol=0)
    assert torch.equal(actual.require_rng_state("cpu")["torch"], expected.require_rng_state("cpu")["torch"])
