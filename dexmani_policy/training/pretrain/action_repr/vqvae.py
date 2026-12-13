"""Train single-step hand-state quantization on selected episodes."""

from __future__ import annotations

import argparse
import json
import logging
from shutil import copyfile

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from dexmani_policy.agents.action_repr.codebook import codebook_distances
from dexmani_policy.agents.action_repr.vqvae import HandVQVAE
from dexmani_policy.common.config import arm_hand_dims, positive_int
from dexmani_policy.common.io_util import atomic_path
from dexmani_policy.common.normalizer import FieldNormalizer, fit_limits
from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.datasets.split import format_split_summary, split_episodes
from dexmani_policy.training.config import (
    load_config,
    save_run_config,
    start_run,
)
from dexmani_policy.training.data import record_dataset_path, split_sources
from dexmani_policy.training.logging import to_log_scalars
from dexmani_policy.training.optimization import build_scheduler, clip_gradients
from dexmani_policy.training.pretrain.action_repr.codebook import (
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


def load_hand_splits(cfg) -> tuple[Tensor, Tensor | None]:
    buffer = EpisodeStore(cfg.zarr_path, keys=[cfg.action_key])
    train, val = split_episodes(buffer.episode_ids, val_after_train=True, **cfg.dataset)
    record_dataset_path(cfg, buffer)
    with open_dict(cfg):
        cfg.training_data = split_sources(buffer, train, val)

    arm_dim, _ = arm_hand_dims(buffer[cfg.action_key].shape[-1])

    def read_hand(mask):
        rows = np.flatnonzero(mask.repeat(buffer.episode_lengths))
        return torch.from_numpy(buffer.read_vectors(cfg.action_key, rows, start_dim=arm_dim))

    train_hand = read_hand(train)
    logger.info("VQ %s; train frames=%d", format_split_summary(buffer, train, val), len(train_hand))
    return train_hand, read_hand(val) if val.any() else None


def train_epoch(model: HandVQVAE, loader: DataLoader, optimizer, scheduler, recipe) -> dict[str, float]:
    model.train()
    device = model.loss_weight.device
    recon_weight, vq_weight = recipe.enc_loss_weight, recipe.vq_loss_weight
    max_grad_norm = recipe.max_grad_norm
    group = optimizer.param_groups[0]
    sums = torch.zeros(3, device=device, dtype=torch.float32)
    count = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        recon, commitment, mse = model(batch)
        loss = recon_weight * recon + vq_weight * commitment
        loss.backward()
        clip_gradients(group["params"], loss.detach().isfinite(), max_grad_norm, step=scheduler.last_epoch + 1)
        lr = group["lr"]
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            sums.add_(torch.stack((recon, commitment, mse)), alpha=len(batch))
        count += len(batch)

    recon, commitment, mse = (sums / count).tolist()
    return {
        "train_enc": recon, "train_vq": commitment, "train_mse": mse,
        "train_total": recon_weight * recon + vq_weight * commitment, "lr": lr,
    }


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
    num_epochs = positive_int(recipe.num_epochs, "num_epochs")
    save_epochs = positive_int(recipe.save_epochs, "save_epochs")
    batch_size = recipe.batch_size
    if not 0 <= recipe.max_grad_norm < float("inf"):
        raise ValueError("max_grad_norm must be finite and nonnegative")
    export = validate_codebook_export(recipe.codebook_export)
    selecting = export == XHAND_EXPORT
    if selecting and not cfg.dataset.val_episodes:
        raise ValueError("XHand table selection requires held-out source demonstrations")
    output_dir = start_run(cfg, recipe.seed, "codebook.npz")
    device = torch.device(recipe.device)

    train_hand, val_targets = load_hand_splits(cfg)
    # Positive per-joint scales preserve the order of the training extrema.
    raw_bounds = torch.stack(torch.aminmax(train_hand, dim=0))
    hand_affine = FieldNormalizer(*fit_limits((raw_bounds,)), key="hand")
    hand_bounds = hand_affine.normalize(raw_bounds)
    train_hand = hand_affine.normalize(train_hand)
    if val_targets is not None and not selecting:
        val_targets = hand_affine.normalize(val_targets)
        hand_bounds = hand_bounds.to(device)

    # Index whole batches in the tensor. Drop the partial batch unless it is the only one.
    batches = BatchSampler(RandomSampler(train_hand), batch_size, drop_last=len(train_hand) >= batch_size)
    train_loader = DataLoader(train_hand, batch_size=None, sampler=batches, pin_memory=device.type == "cuda")

    model_config = {
        "hand_dim": train_hand.shape[1],
        "latent_dim": recipe.latent_dim,
        "hidden_dim": recipe.hidden_dim,
        "num_groups": recipe.num_groups,
        "codebook_size": recipe.codebook_size,
        "num_layers": recipe.num_layers,
        "loss_weight": list(recipe.loss_weight),
        "vq_decay": recipe.vq_decay,
        "threshold_ema_dead_code": recipe.threshold_ema_dead_code,
    }
    vqvae = HandVQVAE(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        vqvae.parameters(),
        lr=recipe.lr,
        betas=tuple(recipe.betas),
        weight_decay=recipe.weight_decay,
        fused=device.type == "cuda",
    )
    scheduler = build_scheduler(
        optimizer, "cosine", num_warmup_steps=recipe.warmup_steps, num_training_steps=len(train_loader) * num_epochs,
    )

    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True)
    logger.info("VQ run: %s", output_dir)
    save_run_config(cfg)
    checkpoint = {
        "normalizer_state_dict": hand_affine.state_dict(prefix="fields.hand."),
        "model_config": model_config,
        "codebook_export": export,
        "hand_bounds": hand_bounds.cpu(),
        "task_name": cfg.task_name,
        "training_data": OmegaConf.to_container(cfg.training_data, resolve=True),
    }
    last_path = checkpoint_dir / "last.pt"
    best_path = checkpoint_dir / "best_export.pt"
    best_mae = float("inf")
    for epoch in range(1, num_epochs + 1):
        metrics = train_epoch(vqvae, train_loader, optimizer, scheduler, recipe)
        layer_metrics = vqvae.quantizer.pop_epoch_metrics()
        snapshot = epoch % save_epochs == 0 or epoch == num_epochs
        if selecting and snapshot:
            vqvae.eval()
            poses = ordered_hand_poses(
                vqvae, hand_bounds, hand_affine.scale, hand_affine.offset, use_learned_weights=True,
            )
            metrics.update(score_xhand_table(poses, val_targets))
        elif not selecting and val_targets is not None:
            vqvae.eval()
            metrics.update(evaluate_vq(vqvae, val_targets, hand_bounds, batch_size))

        logger.info("epoch %4d | %s", epoch, " | ".join(f"{k} {v:.6g}" for k, v in metrics.items()))
        metrics.update(layer_metrics)
        line = json.dumps({"epoch": epoch, **metrics}, allow_nan=False)
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(line + "\n")

        if not snapshot:
            continue
        path = last_path if epoch == num_epochs else checkpoint_dir / f"epoch_{epoch:04d}.pt"
        checkpoint.update(epoch=epoch, model_state_dict=vqvae.state_dict(), metrics=metrics)
        with atomic_path(path) as temporary:
            torch.save(checkpoint, temporary)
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
    parser.add_argument(
        "--config", default="pretrain/action_repr/vqvae",
        help="Config name or relative path under dexmani_policy/configs",
    )
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. vq_vae.device=cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config, args.overrides)
    train(cfg)


if __name__ == "__main__":
    main()
