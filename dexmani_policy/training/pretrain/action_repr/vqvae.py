"""Train single-step hand-state quantization on selected episodes."""

import argparse
import json
import logging
from shutil import copyfile

import torch
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from dexmani_policy.agents.action_repr.codebook import LEARNED_RVQ_WEIGHTS, codebook_distances
from dexmani_policy.agents.action_repr.vqvae import HandVQVAE
from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.io import atomic_path, save_checkpoint
from dexmani_policy.common.normalizer import FieldNormalizer, fit_limits
from dexmani_policy.common.validation import nonnegative_float, positive_int
from dexmani_policy.datasets.episode_store import EpisodeStore
from dexmani_policy.training.config import load_config, prepare_run
from dexmani_policy.training.optimization import build_lr_scheduler, optimizer_step
from dexmani_policy.training.pretrain.action_repr.codebook import (
    build_hand_prototypes,
    export_codebook,
    ordered_hand_poses,
)
from dexmani_policy.training.run import init_run_output, to_log_scalars

logger = logging.getLogger(__name__)


def codebook_chunk_size(num_codes: int) -> int:
    """Budget 16 MiB for an FP32 distance matrix, always allowing at least one row."""
    return min(4096, max(1, (16 * 1024 * 1024) // (num_codes * 4)))


def prepare_hand_data(cfg, *, selecting):
    """Fit on training frames only. XHand selection compares physical joint angles."""
    key = cfg["action_key"]
    store = EpisodeStore(cfg["zarr_path"], keys=[key])
    store.check_task(cfg["task_name"])
    cfg["zarr_path"] = store.path
    train, val, cfg["training_data"] = store.split(val_after_train=True, **cfg["dataset"])

    arm_dim, _ = arm_hand_dims(store[key].shape[-1])

    def read_hand(mask):
        actions = store.read_episodes(key, mask)
        return torch.from_numpy(actions[:, arm_dim:].copy())

    train_hand = read_hand(train)
    logger.info("VQ train frames=%d, validation segments=%d", len(train_hand), val.sum())
    bounds = torch.stack(torch.aminmax(train_hand, dim=0))
    affine = FieldNormalizer(*fit_limits((bounds,)))
    affine.validate("hand")
    targets = read_hand(val) if val.any() else None
    bounds = affine.normalize(bounds)
    if targets is not None and not selecting:
        # Equal-weight validation runs in normalized coordinates on the training device.
        targets = affine.normalize(targets).to(cfg["training"]["device"])
        bounds = bounds.to(cfg["training"]["device"])
    return affine.normalize(train_hand), targets, affine, bounds


def train_epoch(model: HandVQVAE, loader: DataLoader, optimizer, scheduler, training) -> dict[str, float]:
    model.train()
    device = model.loss_weight.device
    recon_weight, vq_weight = training["enc_loss_weight"], training["vq_loss_weight"]
    group = optimizer.param_groups[0]
    sums = torch.zeros(3, device=device, dtype=torch.float32)
    count = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        recon, commitment, mse = model(batch)
        loss = recon_weight * recon + vq_weight * commitment
        loss.backward()
        lr = group["lr"]
        optimizer_step(optimizer, scheduler, loss.detach().isfinite(), training["max_grad_norm"])

        sums.add_(torch.stack((recon.detach(), commitment.detach(), mse)), alpha=len(batch))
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
    lookup_sum, recon_sum = prototypes.new_zeros(2).unbind()
    for batch in targets.split(min(batch_size, codebook_chunk_size(len(prototypes)))):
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
    config = prepare_run(cfg, "codebook.npz")
    export = config["codebook_export"]
    selecting = LEARNED_RVQ_WEIGHTS[export]
    if selecting and not config["dataset"]["val_episodes"]:
        raise ValueError("XHand table selection requires held-out source demonstrations")
    train_hand, val_targets, hand_affine, hand_bounds = prepare_hand_data(config, selecting=selecting)
    training = config["training"]
    device = torch.device(training["device"])
    num_epochs = positive_int(training["num_epochs"], "num_epochs")
    save_epochs = positive_int(training["save_every_epochs"], "save_every_epochs")
    nonnegative_float(training["max_grad_norm"], "training.max_grad_norm")

    # Index whole batches in the tensor. Drop the partial batch unless it is the only one.
    batch_size = config["dataloader"]["batch_size"]
    batches = BatchSampler(RandomSampler(train_hand), batch_size, drop_last=len(train_hand) >= batch_size)
    train_loader = DataLoader(train_hand, batch_size=None, sampler=batches)

    model_config = dict(config["model"], hand_dim=train_hand.shape[1])
    vqvae = HandVQVAE(**model_config).to(device)
    optimizer = torch.optim.AdamW(vqvae.parameters(), **config["optimizer"], fused=device.type == "cuda")
    scheduler = build_lr_scheduler(
        optimizer, "cosine", training["lr_warmup_steps"], len(train_loader) * num_epochs,
    )

    output_dir = init_run_output(config)
    checkpoint_dir = output_dir / "checkpoints"
    logger.info("VQ run: %s", output_dir)
    checkpoint = {
        "normalizer_state_dict": hand_affine.state_dict(prefix="fields.hand."),
        "model_config": model_config,
        "codebook_export": export,
        "hand_bounds": hand_bounds.cpu(),
        "task_name": config["task_name"],
        "training_data": config["training_data"],
    }
    last_path = checkpoint_dir / "last.pt"
    best_path = checkpoint_dir / "best_export.pt"
    best_mae = float("inf")
    for epoch in range(1, num_epochs + 1):
        metrics = train_epoch(vqvae, train_loader, optimizer, scheduler, training)
        snapshot = epoch % save_epochs == 0 or epoch == num_epochs
        if val_targets is not None:
            vqvae.eval()
            if not selecting:
                metrics.update(evaluate_vq(vqvae, val_targets, hand_bounds, batch_size))
            elif snapshot:
                poses = ordered_hand_poses(
                    vqvae, hand_bounds, hand_affine.scale, hand_affine.offset, use_learned_weights=True,
                )
                metrics.update(score_xhand_table(poses, val_targets))

        logger.info("epoch %4d | %s", epoch, " | ".join(f"{k} {v:.6g}" for k, v in metrics.items()))
        metrics.update(vqvae.quantizer.pop_epoch_metrics())
        line = json.dumps({"epoch": epoch, **metrics}, allow_nan=False)
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(line + "\n")

        if not snapshot:
            continue
        path = last_path if epoch == num_epochs else checkpoint_dir / f"epoch_{epoch:04d}.pt"
        checkpoint.update(epoch=epoch, model_state_dict=vqvae.state_dict(), metrics=metrics)
        save_checkpoint(path, checkpoint)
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
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. training.device=cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config(args.config, args.overrides)
    train(cfg)


if __name__ == "__main__":
    main()
