"""Train single-step hand-state quantization on selected episodes."""

import json
import logging

import torch
from torch import Tensor
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.io import save_checkpoint
from dexmani_policy.common.normalizer import FieldNormalizer, fit_limits
from dexmani_policy.common.validation import nonnegative_float, positive_int
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.windows import minimum_frames
from dexmani_policy.models.action.hand_codec.codebook import LEARNED_RVQ_WEIGHTS, codebook_distances
from dexmani_policy.models.action.hand_codec.reindex import ordered_hand_poses
from dexmani_policy.models.action.hand_codec.vqvae import HandVQVAE
from dexmani_policy.training.optimization import build_lr_scheduler, optimizer_step
from dexmani_policy.training.run import init_run_output

from .codebook import export_codebook

logger = logging.getLogger(__name__)


def prepare_hand_data(cfg, *, selecting):
    """Fit on training frames only. XHand selection compares physical joint angles."""
    key = cfg["action_key"]
    store = EpisodeStore(cfg["zarr_path"], keys=[key])
    store.validate_task(cfg["task_name"])
    cfg["zarr_path"] = store.path
    split = cfg["dataset"].copy()
    policy_window = split.pop("policy_window")
    min_frames = minimum_frames(**policy_window) if store.source_ranges is not None else 1
    train, val, cfg["training_data"] = store.split(val_after_train=selecting, min_frames=min_frames, **split)
    if store.source_ranges is not None:
        cfg["training_data"]["episodes"] = store.episode_ranges(train | val if selecting else train)

    arm_dim, _ = arm_hand_dims(store.frame_shapes[key][-1])

    def read_hand(mask):
        actions = store.read_episodes(key, mask)
        return torch.from_numpy(actions[:, arm_dim:].copy())

    train_hand = read_hand(train)
    bounds = torch.stack(torch.aminmax(train_hand, dim=0))
    affine = FieldNormalizer(*fit_limits((bounds,)))
    affine.validate("hand")
    targets = read_hand(val) if selecting else None
    return affine.normalize(train_hand), targets, affine, affine.normalize(bounds)


def train_epoch(model: HandVQVAE, loader: DataLoader, optimizer, scheduler, training) -> dict[str, float]:
    model.train()
    device = model.loss_weight.device
    recon_weight, vq_weight = training["enc_loss_weight"], training["vq_loss_weight"]
    group = optimizer.param_groups[0]
    sums = torch.zeros(2, device=device, dtype=torch.float32)
    count = 0
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        recon, commitment = model(batch)
        loss = recon_weight * recon + vq_weight * commitment
        loss.backward()
        lr = group["lr"]
        optimizer_step(optimizer, scheduler, loss.detach().isfinite(), training["max_grad_norm"])

        sums.add_(torch.stack((recon.detach(), commitment.detach())), alpha=len(batch))
        count += len(batch)

    # EMA buffers are updated outside autograd, so gradient checks cannot catch a corrupt codebook.
    if not torch.stack([buf.isfinite().all() for buf in model.quantizer.buffers()]).all():
        raise FloatingPointError("Non-finite VQ codebook or EMA state")
    recon, commitment = (sums / count).tolist()
    return {
        "train_enc": recon, "train_vq": commitment,
        "train_total": recon_weight * recon + vq_weight * commitment, "lr": lr,
    }


def xhand_mae_rad(poses: Tensor, targets: Tensor) -> float:
    # Limit each FP32 distance matrix to 16 MiB.
    batch_size = min(4096, max(1, (16 << 20) // (4 * len(poses))))
    batches = targets.split(batch_size)
    indices = torch.cat([codebook_distances(batch, poses).argmin(1) for batch in batches])
    return (targets - poses.index_select(0, indices)).abs_().mean().item()


def train_vqvae(config):
    if "max_updates" in config:
        raise ValueError("VQ-VAE exports by epoch. Set training.num_epochs instead of +max_updates.")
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
    checkpoint = {
        "normalizer_state": hand_affine.state_dict(),
        "model_config": model_config,
        "codebook_export": export,
        "hand_bounds": hand_bounds,
        "task_name": config["task_name"],
        "training_data": config["training_data"],
    }
    last_path = checkpoint_dir / "last.pt"
    source = checkpoint_dir / "best_export.pt" if selecting else last_path
    best_mae = float("inf")
    with (output_dir / "metrics.jsonl").open("a", encoding="utf-8", buffering=1) as log:
        for epoch in range(1, num_epochs + 1):
            metrics = train_epoch(vqvae, train_loader, optimizer, scheduler, training)
            snapshot = epoch % save_epochs == 0 or epoch == num_epochs
            if selecting and snapshot:
                vqvae.eval()
                poses = ordered_hand_poses(
                    vqvae, hand_bounds, hand_affine.scale, hand_affine.offset, use_learned_weights=True,
                )
                metrics["val_mae_rad"] = xhand_mae_rad(poses, val_targets)

            logger.info("epoch %4d | %s", epoch, " | ".join(f"{k} {v:.6g}" for k, v in metrics.items()))
            print(json.dumps({"epoch": epoch, **metrics}, allow_nan=False), file=log)

            if not snapshot:
                continue
            path = last_path if epoch == num_epochs else checkpoint_dir / f"epoch_{epoch:04d}.pt"
            checkpoint.update(epoch=epoch, model_state=vqvae.state_dict())
            best = selecting and metrics["val_mae_rad"] < best_mae
            save_checkpoint(path, checkpoint, alias=source.name if best else None)
            if best:
                best_mae = metrics["val_mae_rad"]
                logger.info("best XHand table: epoch %d, validation MAE %.5f rad", epoch, best_mae)

    codebook_path = output_dir / "codebook.npz"
    export_codebook(source, codebook_path)
    print(f"Saved {codebook_path} from {source.name}")
