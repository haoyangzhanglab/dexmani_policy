"""Train single-step hand-state quantization on selected episodes."""

from __future__ import annotations

import argparse
import json
import logging
from math import isfinite
from shutil import copyfile
from typing import cast

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

from dexmani_policy.agents.hand_prior.codebook import codebook_distances
from dexmani_policy.agents.hand_prior.vqvae import HandVQVAE
from dexmani_policy.common.config import arm_hand_dims, positive_int
from dexmani_policy.common.io_util import atomic_path
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.datasets.split import format_split_summary, split_episodes
from dexmani_policy.training.config import (
    check_fresh_output,
    load_config,
    normalize_output_dir,
    save_run_config,
)
from dexmani_policy.training.data import record_dataset_path
from dexmani_policy.training.logging import to_log_scalars
from dexmani_policy.training.optimization import build_scheduler, clip_gradients
from dexmani_policy.training.pretrain.hand_prior.codebook import (
    XHAND_EXPORT,
    build_hand_prototypes,
    export_codebook,
    ordered_hand_poses,
    validate_codebook_export,
)

logger = logging.getLogger(__name__)


def codebook_chunk_size(num_codes: int) -> int:
    """Budget 16 MiB for an FP32 distance matrix, always allowing at least one row."""
    return min(4096, max(1, (16 * 1024 * 1024) // (num_codes * 4)))


def load_hand_array(store, episode_mask, action_key):
    """Read each selected hand target once, independently of policy windows."""
    _, action_dim = store[action_key].shape
    arm_dim, hand_dim = arm_hand_dims(action_dim)
    count = np.diff(np.r_[0, store.episode_ends])[episode_mask].sum()
    values = np.empty((count, hand_dim), dtype=np.float32)
    cursor = 0
    for chunk in store.iter_validated_chunks(action_key, columns=slice(arm_dim, None), episode_mask=episode_mask):
        values[cursor:cursor + len(chunk)] = chunk
        cursor += len(chunk)
    return values


def load_hand_splits(cfg) -> tuple[Tensor, Tensor | None]:
    buffer = EpisodeStore(cfg.zarr_path, keys=[cfg.action_key])
    train, val = split_episodes(
        buffer.episode_groups, seed=cfg.dataset.seed,
        val_episodes=cfg.dataset.val_episodes,
        max_train_episodes=cfg.dataset.max_train_episodes,
        val_after_train=True,
    )
    record_dataset_path(cfg, buffer)
    with open_dict(cfg):
        cfg.training_data = {
            "train_source_episodes": sorted(buffer.source_groups(train)),
            "val_source_episodes": sorted(buffer.source_groups(val)),
        }

    train_hand = torch.from_numpy(load_hand_array(buffer, train, cfg.action_key))
    val_hand = torch.from_numpy(load_hand_array(buffer, val, cfg.action_key)) if val.any() else None
    logger.info(
        "VQ %s; train frames=%d", format_split_summary(buffer, train, val), len(train_hand),
    )
    return train_hand, val_hand


@torch.no_grad()
def evaluate_vq(vqvae: HandVQVAE, targets: Tensor, hand_bounds: Tensor, batch_size: int) -> dict[str, float]:
    """Measure reconstruction and the official equal-weight table in normalized units."""
    prototypes = build_hand_prototypes(vqvae, hand_bounds)
    lookup_sum = prototypes.new_zeros((), dtype=torch.float32)
    recon_sum = torch.zeros_like(lookup_sum)
    for batch in targets.split(min(batch_size, codebook_chunk_size(len(prototypes)))):
        batch = batch.to(prototypes.device)
        _, _, recon_mse = vqvae(batch)
        recon_sum += recon_mse * batch.shape[0]
        distances = codebook_distances(batch, prototypes)
        lookup_sum += distances.amin(-1).square().sum()
    return to_log_scalars({
        "val_recon_mse": recon_sum / len(targets),
        "val_lookup_mse": lookup_sum / targets.numel(),
    })


def score_xhand_table(poses: Tensor, targets: Tensor) -> dict[str, float]:
    batches = targets.split(codebook_chunk_size(len(poses)))
    indices = torch.cat([codebook_distances(batch, poses).argmin(1) for batch in batches])
    mae = (targets - poses.index_select(0, indices)).abs_().mean().item()
    return {"val_mae_rad": mae, "val_used_codes": indices.bincount().count_nonzero().item()}


def train(cfg):
    recipe = cfg.vq_vae
    for name in ("num_epochs", "batch_size", "save_epochs"):
        positive_int(recipe[name], name)
    if not 0 <= recipe.max_grad_norm < float("inf") or recipe.warmup_steps < 0:
        raise ValueError("max_grad_norm and warmup_steps must be finite/nonnegative")
    export = validate_codebook_export(recipe.codebook_export)
    selecting = export == XHAND_EXPORT
    if selecting and not cfg.dataset.val_episodes:
        raise ValueError("XHand table selection requires held-out source demonstrations")
    output_dir = normalize_output_dir(cfg)
    check_fresh_output(output_dir, "codebook.npz")
    device = torch.device(recipe.device)
    set_seed(recipe.seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    train_hand, val_targets = load_hand_splits(cfg)
    # Positive per-joint scales preserve the order of the training extrema.
    raw_bounds = torch.stack(torch.aminmax(train_hand, dim=0))
    normalizer = LinearNormalizer()
    normalizer.fit_field("hand", (raw_bounds,))
    hand_affine = normalizer["hand"]
    hand_bounds = hand_affine.normalize(raw_bounds).to(device)
    train_hand = hand_affine.normalize(train_hand)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    logger.info("VQ run: %s", output_dir)
    save_run_config(cfg)
    # Index whole batches in the tensor. Drop the partial batch unless it is the only one.
    batches = BatchSampler(RandomSampler(train_hand), recipe.batch_size, drop_last=len(train_hand) >= recipe.batch_size)
    train_loader = DataLoader(
        cast(Dataset[Tensor], train_hand), batch_size=None, sampler=batches, pin_memory=device.type == "cuda",
    )
    if val_targets is not None and not selecting:
        val_targets = hand_affine.normalize(val_targets)
    vqvae = HandVQVAE(
        hand_dim=train_hand.shape[1],
        latent_dim=recipe.latent_dim,
        hidden_dim=recipe.hidden_dim,
        num_groups=recipe.num_groups,
        codebook_size=recipe.codebook_size,
        num_layers=recipe.num_layers,
        loss_weight=recipe.loss_weight,
        vq_decay=recipe.vq_decay,
        threshold_ema_dead_code=recipe.threshold_ema_dead_code,
    ).to(device)

    parameters = list(vqvae.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=recipe.lr,
        betas=tuple(recipe.betas),
        weight_decay=recipe.weight_decay,
        fused=device.type == "cuda",
    )
    total_steps = len(train_loader) * recipe.num_epochs
    scheduler = build_scheduler(
        optimizer, "cosine", num_warmup_steps=recipe.warmup_steps, num_training_steps=total_steps
    )

    last_path = checkpoint_dir / "last.pt"
    best_path = checkpoint_dir / "best_export.pt"
    best_mae = float("inf")
    for epoch in range(1, recipe.num_epochs + 1):
        vqvae.train()
        sums = torch.zeros(3, device=device, dtype=torch.float32)
        train_count = 0
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            recon_loss, commitment_loss, recon_mse = vqvae(batch)
            total_loss = recipe.enc_loss_weight * recon_loss + recipe.vq_loss_weight * commitment_loss
            total_loss.backward()
            clip_gradients(
                parameters, torch.isfinite(total_loss.detach()),
                recipe.max_grad_norm, step=scheduler.last_epoch,
            )
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                sums.add_(torch.stack((recon_loss, commitment_loss, recon_mse)), alpha=batch.shape[0])
            train_count += batch.shape[0]

        layer_metrics = vqvae.quantizer.pop_epoch_metrics()
        enc, vq, mse = (sums / train_count).tolist()
        metrics = {
            "train_enc": enc, "train_vq": vq, "train_mse": mse,
            "train_total": recipe.enc_loss_weight * enc + recipe.vq_loss_weight * vq,
            "lr": lr,
        }
        snapshot = epoch % recipe.save_epochs == 0 or epoch == recipe.num_epochs
        if val_targets is not None and (not selecting or snapshot):
            vqvae.eval()
            if selecting:
                poses = ordered_hand_poses(
                    vqvae, hand_bounds, hand_affine.scale, hand_affine.offset,
                    use_learned_weights=True,
                )
                metrics.update(score_xhand_table(poses, val_targets))
            else:
                metrics.update(evaluate_vq(vqvae, val_targets, hand_bounds, recipe.batch_size))
        for name, value in metrics.items():
            if not isfinite(value):
                raise FloatingPointError(f"VQ numerical failure: epoch={epoch}, invalid_metric={name}")
        logger.info(
            "epoch %4d | lr %.2e | train recon %.5f commitment %.5f recon_mse %.5f",
            epoch,
            metrics["lr"],
            metrics["train_enc"],
            metrics["train_vq"],
            metrics["train_mse"],
        )
        if "val_lookup_mse" in metrics:
            logger.info(
                "val_recon_mse %.7f | val_lookup_mse %.7f", metrics["val_recon_mse"], metrics["val_lookup_mse"],
            )
        metrics.update(layer_metrics)
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"epoch": epoch, **metrics}, allow_nan=False) + "\n")

        if snapshot:
            path = last_path if epoch == recipe.num_epochs else checkpoint_dir / f"epoch_{epoch:04d}.pt"
            payload = {
                "epoch": int(epoch),
                "model_state_dict": vqvae.state_dict(),
                "normalizer_state_dict": normalizer.state_dict(),
                "model_config": vqvae.model_config,
                "codebook_export": export,
                "hand_bounds": hand_bounds.cpu(),
                "task_name": cfg.task_name,
                "training_data": OmegaConf.to_container(cfg.training_data, resolve=True),
                "metrics": metrics,
            }
            with atomic_path(path) as temporary:
                torch.save(payload, temporary)
            logger.info("checkpoint saved: %s", path)
            if selecting and metrics["val_mae_rad"] < best_mae:
                best_mae = metrics["val_mae_rad"]
                with atomic_path(best_path) as temporary:
                    copyfile(path, temporary)
                logger.info("best XHand table: epoch %d, validation MAE %.5f rad", epoch, best_mae)

    codebook_path = output_dir / "codebook.npz"
    source = best_path if selecting else last_path
    export_codebook(source, codebook_path)
    print(f"Saved {codebook_path} from {source.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="pretrain/hand_prior/vqvae", help="Config name or relative path under dexmani_policy/configs")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. vq_vae.device=cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config, args.overrides)
    train(cfg)


if __name__ == "__main__":
    main()
