import io
import json

import numpy as np
import pytest
import torch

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


def test_state_round_trip_and_legacy_rejection():
    torch.manual_seed(4)
    layer = EMAVectorQuantizer(3, 8)
    for _ in range(5):
        layer(torch.randn(2, 3))
    saved = io.BytesIO()
    torch.save(layer.state_dict(), saved)
    saved.seek(0)
    state = torch.load(saved, weights_only=True)
    restored = EMAVectorQuantizer(3, 8)
    restored.load_state_dict(state, strict=True)
    for _ in range(3):
        x = torch.randn(2, 3)
        torch.testing.assert_close(layer(x), restored(x))
        for key in ("embed", "embedding_sum", "cluster_size"):
            assert torch.equal(getattr(restored, key), getattr(layer, key))
    state["embed_avg"] = state.pop("embedding_sum")
    with pytest.raises(RuntimeError, match="Missing key.*embedding_sum"):
        restored.load_state_dict(state)


def test_epoch_metrics_use_actual_assignments():
    layers = ResidualVectorQuantizer(2, 2, 8)
    for layer in layers.layers:
        for _ in range(4):
            layer.update_codebook(torch.full((2, 2), 1.0), torch.tensor([0, 1]))
    layers.layers[1].embedding_sum[0, 0] = torch.nan
    stats = layers.pop_epoch_metrics()
    for i, layer in enumerate(layers.layers):
        metrics = stats[f"vq_layer_{i}"]
        assert metrics["used_codes"] == 2 and metrics["dead_code_ratio"] == 0.75
        assert metrics["perplexity"] == pytest.approx(2.0)
        assert metrics["max_embedding_norm"] == pytest.approx(layer.embed.norm(dim=-1).max().item())
        assert metrics["has_nonfinite"] == (i == 1)
        assert layer.epoch_hits.count_nonzero() == 0


@pytest.mark.parametrize("recipe", ["vqvae", "vqvae_xhand"])
def test_pretraining_export_and_load(make_store, tmp_path, recipe):
    import zarr

    actions = np.random.default_rng(1).normal(size=(8, 19)).astype("f4")
    path = make_store([4, 8], action=actions)
    zarr.open_group(str(path), mode="a").attrs["task_name"] = "tiny"
    out = tmp_path / "vq"
    cfg = load_config(f"pretrain/hand_prior/{recipe}", [
        "task_name=tiny", f"zarr_path={path}", f"workspace.output_dir={out}", "vq_vae.device=cpu",
        f"dataset.val_episodes={int(recipe == 'vqvae_xhand')}",
        "vq_vae.num_epochs=2", "vq_vae.warmup_steps=0", "vq_vae.batch_size=2", "vq_vae.hidden_dim=8",
        "vq_vae.num_layers=1", "vq_vae.latent_dim=4",
    ])
    train(cfg)
    epochs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(epochs) == 2
    for epoch in epochs:
        for group in range(2):
            assert not epoch[f"vq_layer_{group}"]["has_nonfinite"]
    table, affine = load_codebook(out / "codebook.npz")
    assert table.hand_prototypes.shape == (16, 12)
    assert table.hand_prototypes.isfinite().all() and affine["scale"].isfinite().all()
    torch.testing.assert_close(table.decode(table.encode(table.hand_prototypes).squeeze(-1)), table.hand_prototypes)
    if recipe == "vqvae_xhand":
        assert (affine["scale"] == 1).all() and (affine["offset"] == 0).all()
    with pytest.raises(RuntimeError, match="Missing key.*hand_prototypes"):
        table.load_state_dict({"sorted_hand_poses": table.hand_prototypes})
    with np.load(out / "codebook.npz") as data:
        np.savez(tmp_path / "old.npz", sorted_hand_poses=data["hand_prototypes"],
                 **{k: data[k] for k in data if k != "hand_prototypes"})
    with pytest.raises(ValueError, match="Retrain"):
        load_codebook(tmp_path / "old.npz")
