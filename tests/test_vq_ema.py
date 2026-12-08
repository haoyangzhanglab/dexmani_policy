import json

import numpy as np
import pytest
import torch
import zarr
from omegaconf import OmegaConf

from dexmani_policy.agents.hand_prior.codebook import load_codebook
from dexmani_policy.agents.hand_prior.vqvae import (
    EMAVectorQuantizer,
    ResidualVectorQuantizer,
)
from dexmani_policy.training.config import load_config
from dexmani_policy.training.pretrain.hand_prior.vqvae import train


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_pseudocounts_and_sparse_updates(dtype):
    torch.manual_seed(2)
    layer = EMAVectorQuantizer(3, 16).to(dtype=dtype)
    initial = layer.embed.clone()
    assert layer.threshold_ema_dead_code == 0
    assert layer.cluster_size.dtype == layer.embed.dtype == layer.embedding_sum.dtype
    assert torch.equal(layer.cluster_size, torch.ones_like(layer.cluster_size))
    assert torch.equal(layer.embedding_sum, layer.cluster_size[:, None] * layer.embed)
    samples = initial[:2].clone().requires_grad_()
    for step in range(1, 61):
        quantized, loss = layer(samples)
        (loss + quantized.sum()).backward()
        assert samples.grad.isfinite().all()
        assert (layer.epoch_hits[:2] == step).all()
        assert (layer.epoch_hits[2:] == 0).all()
        torch.testing.assert_close(layer.cluster_size[2:], torch.full((14,), layer.decay**step, dtype=dtype))
        assert layer.embed.isfinite().all() and layer.embedding_sum.isfinite().all()
        # Unassigned sums decay alongside counts; smoothing may shrink a rare vector.
        assert (layer.embed[2:].norm(dim=1) <= initial[2:].norm(dim=1) * 1.001).all()


def test_replacement_keeps_all_three_statistics_consistent():
    torch.manual_seed(3)
    layer = EMAVectorQuantizer(3, 8, threshold_ema_dead_code=2)
    for value in (3.0, 5.0, 7.0):
        samples = torch.full((2, 3), value)
        prior_counts = layer.cluster_size.clone()
        nearest = torch.cdist(samples, layer.embed).argmin(1)
        expected = prior_counts.lerp(nearest.bincount(minlength=8).float(), 1 - layer.decay)
        expired = expected < 2
        assert expired.any()
        layer(samples)
        assert (layer.embed[expired] == value).all()
        assert (layer.cluster_size[expired] == 2).all()
        assert torch.equal(layer.embedding_sum[expired], layer.embed[expired] * 2)


def test_state_round_trip(tmp_path):
    torch.manual_seed(4)
    layer = EMAVectorQuantizer(3, 8)
    for _ in range(5):
        layer(torch.randn(2, 3))
    path = tmp_path / "ema.pt"
    torch.save(layer.state_dict(), path)
    restored = EMAVectorQuantizer(3, 8)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert restored.epoch_hits.count_nonzero() == 0
    for _ in range(3):
        x = torch.randn(2, 3)
        torch.testing.assert_close(layer(x), restored(x))
        for key in ("embed", "embedding_sum", "cluster_size"):
            assert torch.equal(getattr(restored, key), getattr(layer, key))


def test_epoch_metrics_use_actual_assignments():
    rvq = ResidualVectorQuantizer(2, 2, 8)
    samples = torch.ones(4, 2)
    rvq.layers[0].update_codebook(samples, torch.tensor([0, 1, 0, 0]))
    rvq.layers[1].update_codebook(samples, torch.tensor([1, 2, 3, 4]))
    stats = rvq.pop_epoch_metrics()
    for i, (used, perplexity) in enumerate([(2, 0.75**-0.75 * 0.25**-0.25), (4, 4.0)]):
        layer = rvq.layers[i]
        assert stats[f"vq_layer_{i}"] == pytest.approx({
            "used_codes": used, "perplexity": perplexity, "zero_hit_ratio": 1 - used / 8,
            "max_embedding_norm": layer.embed.norm(dim=-1).max().item(),
        })
        assert layer.epoch_hits.count_nonzero() == 0


@pytest.mark.parametrize("state", ["embed", "embedding_sum", "cluster_size"])
@pytest.mark.parametrize("bad", [torch.nan, torch.inf])
def test_nonfinite_ema_state(state, bad):
    rvq = ResidualVectorQuantizer(2, 2, 8)
    for layer in rvq.layers:
        layer.epoch_hits[0] = 1
    getattr(rvq.layers[1], state).view(-1)[0] = bad
    with pytest.raises(FloatingPointError, match=rf"layer=1, invalid_state={state}\b"):
        rvq.pop_epoch_metrics()


def test_empty_epoch_assignments():
    rvq = ResidualVectorQuantizer(2, 2, 8)
    rvq.layers[0].epoch_hits[0] = 1
    with pytest.raises(FloatingPointError, match="layer=1, no assignments"):
        rvq.pop_epoch_metrics()
    assert rvq.layers[0].epoch_hits[0] == 1


def test_nonfinite_embedding_norm():
    rvq = ResidualVectorQuantizer(2, 1, 8).double()
    rvq.layers[0].epoch_hits[0] = 1
    rvq.layers[0].embed[0].fill_(torch.finfo(torch.float64).max)
    with pytest.raises(FloatingPointError, match="layer=0, invalid_metric=max_embedding_norm"):
        rvq.pop_epoch_metrics()


def tiny_pretraining_config(make_store, out, recipe):
    actions = np.random.default_rng(1).normal(size=(8, 19)).astype("f4")
    path = make_store([4, 8], action=actions)
    zarr.open_group(str(path), mode="a").attrs["task_name"] = "tiny"
    return load_config(f"pretrain/hand_prior/{recipe}", [
        "task_name=tiny", f"zarr_path={path}", f"workspace.output_dir={out}", "vq_vae.device=cpu",
        f"dataset.val_episodes={int(recipe == 'vqvae_xhand')}",
        "vq_vae.num_epochs=2", "vq_vae.warmup_steps=0", "vq_vae.batch_size=2", "vq_vae.hidden_dim=8",
        "vq_vae.num_layers=1", "vq_vae.latent_dim=4",
    ])


@pytest.mark.parametrize("recipe", ["vqvae", "vqvae_xhand"])
def test_pretraining_export_and_load(make_store, tmp_path, recipe):
    out = tmp_path / "vq"
    cfg = tiny_pretraining_config(make_store, out, recipe)
    train(cfg)
    assert set(OmegaConf.load(out / "config.yaml").code_revision) == {"git_commit", "git_dirty"}
    epochs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(epochs) == 2
    for epoch in epochs:
        for group in range(2):
            metrics = epoch[f"vq_layer_{group}"]
            assert metrics["zero_hit_ratio"] == 1 - metrics["used_codes"] / cfg.vq_vae.codebook_size
    table, affine = load_codebook(out / "codebook.npz")
    assert table.hand_prototypes.shape == (16, 12)
    assert table.hand_prototypes.isfinite().all() and affine["scale"].isfinite().all()
    torch.testing.assert_close(table.decode(table.encode(table.hand_prototypes).squeeze(-1)), table.hand_prototypes)
    if recipe == "vqvae_xhand":
        assert (affine["scale"] == 1).all() and (affine["offset"] == 0).all()


def test_pretraining_stops_before_epoch_writes(make_store, tmp_path, monkeypatch):
    out = tmp_path / "vq"
    cfg = tiny_pretraining_config(make_store, out, "vqvae")
    cfg.vq_vae.batch_size = 8  # One update per layer before the epoch check.
    cfg.vq_vae.save_epochs = 1
    update = EMAVectorQuantizer.update_codebook

    def corrupt_update(layer, samples, indices):
        update(layer, samples, indices)
        layer.embedding_sum[0, 0] = torch.inf

    monkeypatch.setattr(EMAVectorQuantizer, "update_codebook", corrupt_update)
    with pytest.raises(FloatingPointError, match="layer=0, invalid_state=embedding_sum"):
        train(cfg)
    assert not (out / "metrics.jsonl").exists()
    assert not list((out / "checkpoints").iterdir())
    assert not (out / "codebook.npz").exists()


@pytest.mark.parametrize(("recipe", "metric"), [("vqvae", "val_recon_mse"), ("vqvae_xhand", "val_mae_rad")])
def test_nonfinite_validation_metric_stops_before_snapshot(make_store, tmp_path, recipe, metric):
    out = tmp_path / "vq"
    cfg = tiny_pretraining_config(make_store, out, recipe)
    cfg.dataset.val_episodes = cfg.vq_vae.num_epochs = 1
    # Split seed 42 holds out episode 0. These finite targets overflow the FP32 error reduction.
    zarr.open_group(cfg.zarr_path, mode="a")["data/action"][:4, 7:] = np.float32(1e38)
    with pytest.raises(FloatingPointError, match=rf"epoch=1, invalid_metric={metric}"):
        train(cfg)
    assert not (out / "metrics.jsonl").exists()
    assert not list((out / "checkpoints").iterdir())
    assert not (out / "codebook.npz").exists()
