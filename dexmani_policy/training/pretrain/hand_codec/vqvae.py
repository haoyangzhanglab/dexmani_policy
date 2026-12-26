"""Train the hand state VQ-VAE, export its codebook and initialize DQ-RISE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor
from tqdm import trange

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.io import atomic_path, save_checkpoint
from dexmani_policy.common.normalizer import FieldNormalizer, limits_affine
from dexmani_policy.common.validation import nonnegative_float, positive_int
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.loader import steps_per_epoch
from dexmani_policy.models.action.representations.hand_codebook import (
    HandStateVQVAE,
    codebook_distances,
    reindex_hand_states,
)
from dexmani_policy.training.data import min_episode_len
from dexmani_policy.training.initialization import initialize_policy
from dexmani_policy.training.optim import build_lr_scheduler, optimizer_step
from dexmani_policy.training.run import init_run_dir

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset

LEARNED_RVQ_WEIGHTS = {"equal_weight_pc1_radians": False, "xhand_learned_rvq_pc1": True}


def prepare_hand_data(
    cfg: dict[str, Any], selection_count: int
) -> tuple[Tensor, Tensor | None, FieldNormalizer, Tensor]:
    """Fit on training frames only. XHand selection compares physical joint angles."""
    key = cfg["action_key"]
    store = EpisodeStore(cfg["zarr_path"], keys=[key])
    store.validate_task(cfg["task_name"])
    cfg["zarr_path"] = store.path
    train, ids, _ = store.split(cfg["dataset"], min_episode_len(cfg))
    cut = len(ids) - selection_count
    if cut <= 0:
        raise ValueError("XHand selection must leave at least one fitting demonstration")
    data = cfg["training_data"] = {"train_episode_ids": ids[:cut], "selection_ids": ids[cut:]}
    if store.source_ranges is not None:
        data["episodes"] = store.episode_ranges(train)
    if key == "action_rotvec":
        data["train_group"] = store.dexjoco_group

    arm_dim, _ = arm_hand_dims(store.frame_shapes[key][-1])
    targets = None
    if selection_count:
        val = train & np.isin(store.episode_ids, data["selection_ids"])
        targets = torch.from_numpy(store.read_episodes(key, val)[:, arm_dim:].copy())
        train &= ~val
    train_hand = torch.from_numpy(store.read_episodes(key, train)[:, arm_dim:])
    low, high = torch.aminmax(train_hand, dim=0)
    affine = FieldNormalizer(*limits_affine(low, high))
    affine.validate("hand")
    return affine.normalize(train_hand), targets, affine, affine.normalize(torch.stack((low, high)))


def train_epoch(
    model: HandStateVQVAE,
    train_hand: Tensor,
    indices: Tensor,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    training: dict[str, Any],
) -> dict[str, float]:
    recon_weight, vq_weight = training["enc_loss_weight"], training["vq_loss_weight"]
    sums = torch.zeros(2, device=train_hand.device)
    for ids in indices:
        recon, commitment = model(train_hand[ids])
        loss = recon_weight * recon + vq_weight * commitment
        lr = optimizer_step(optimizer, scheduler, loss, training["max_grad_norm"])
        sums += torch.stack((recon.detach(), commitment.detach()))

    # EMA buffers are updated outside autograd, so gradient checks cannot catch a corrupt codebook.
    if not torch.stack([buf.isfinite().all() for buf in model.quantizer.buffers()]).all():
        raise FloatingPointError("Non-finite VQ codebook or EMA state")
    recon, commitment = (sums / len(indices)).tolist()
    return {
        "train_enc": recon,
        "train_vq": commitment,
        "train_total": recon_weight * recon + vq_weight * commitment,
        "lr": lr,
    }


def xhand_mae_rad(poses: Tensor, targets: Tensor) -> float:
    # Limit each FP32 distance matrix to 16 MiB.
    batch_size = min(4096, max(1, (16 << 20) // (4 * len(poses))))
    batches = targets.split(batch_size)
    indices = torch.cat([codebook_distances(batch, poses).argmin(1) for batch in batches])
    return (targets - poses.index_select(0, indices)).abs_().mean().item()


def export_codebook(output: Path, poses: Tensor, epoch: int, checkpoint: dict[str, Any]) -> None:
    export = checkpoint["codebook_export"]
    learned = LEARNED_RVQ_WEIGHTS[export]
    state = checkpoint["normalizer_state"]
    scale, offset = state["scale"], state["offset"]
    table = dict(
        hand_prototypes=poses,
        hand_normalizer_scale=torch.ones_like(scale) if learned else scale,
        hand_normalizer_offset=torch.zeros_like(offset) if learned else offset,
        codebook_export=export,
        task_name=checkpoint["task_name"],
        epoch=epoch,
        **checkpoint["training_data"],
    )
    with atomic_path(output) as temporary, temporary.open("wb") as file:
        np.savez(file, **table)


def train_vqvae(config: dict[str, Any]) -> None:
    if "max_updates" in config:
        raise ValueError("VQ-VAE exports by epoch. Set training.num_epochs instead of +max_updates.")
    export = config["codebook_export"]
    selecting = LEARNED_RVQ_WEIGHTS[export]
    training = config["training"]
    device = torch.device(training["device"])
    num_epochs = training["num_epochs"]
    selection_count = 0
    if selecting:
        selection_count = positive_int(training["selection_episodes"], "selection_episodes")
        interval = positive_int(training["selection_every_epochs"], "selection_every_epochs")
    nonnegative_float(training["max_grad_norm"], "training.max_grad_norm")

    train_hand, val_targets, hand_affine, hand_bounds = prepare_hand_data(config, selection_count)
    batch_size = config["dataloader"]["batch_size"]
    steps = steps_per_epoch(len(train_hand), batch_size)
    train_hand = train_hand.to(device)
    model_config = dict(config["model"], hand_dim=train_hand.shape[1])
    vqvae = HandStateVQVAE(**model_config).to(device)
    optimizer = torch.optim.AdamW(vqvae.parameters(), **config["optimizer"], fused=device.type == "cuda")
    scheduler = build_lr_scheduler(optimizer, training, steps * num_epochs)

    output_dir = init_run_dir(config)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint = {
        "normalizer_state": hand_affine.state_dict(),
        "model_config": model_config,
        "codebook_export": export,
        "hand_bounds": hand_bounds,
        "task_name": config["task_name"],
        "training_data": config["training_data"],
    }

    best_mae = float("inf")
    with (
        (output_dir / "metrics.jsonl").open("w", buffering=1) as log,
        trange(1, num_epochs + 1, desc="Epochs", mininterval=5) as epochs,
    ):
        for epoch in epochs:
            order = torch.randperm(len(train_hand), device=device)
            indices = order[: steps * batch_size].view(steps, batch_size)
            metrics = train_epoch(vqvae, train_hand, indices, optimizer, scheduler, training)
            if val_targets is not None and (epoch % interval == 0 or epoch == num_epochs):
                poses = reindex_hand_states(vqvae, hand_bounds, hand_affine, use_learned_weights=True)
                mae = metrics["val_mae_rad"] = xhand_mae_rad(poses, val_targets)
                if mae < best_mae:
                    best_mae, export_poses, export_epoch = mae, poses, epoch
                    snapshot = dict(checkpoint, epoch=epoch, model_state=vqvae.state_dict())
                    save_checkpoint(checkpoint_dir / "best_export.pt", snapshot)
            epochs.set_postfix(loss=metrics["train_total"], refresh=False)
            print(json.dumps({"epoch": epoch, **metrics}, allow_nan=False), file=log)

    save_checkpoint(checkpoint_dir / "last.pt", dict(checkpoint, epoch=num_epochs, model_state=vqvae.state_dict()))
    if val_targets is None:
        export_poses = reindex_hand_states(vqvae, hand_bounds, hand_affine, use_learned_weights=False)
        export_epoch = num_epochs
    codebook_path = output_dir / "codebook.npz"
    export_codebook(codebook_path, export_poses, export_epoch, checkpoint)
    print(f"Saved {codebook_path} from epoch {export_epoch}")


def initialize_dqrise(cfg: dict[str, Any], dataset: DemoDataset) -> torch.nn.Module:
    """Fit arm coordinates on demonstrations and keep the exported hand coordinates."""
    if cfg["normalization"]["action"] != "limits":
        raise ValueError("DQ-RISE requires the codebook's limits normalization")
    with np.load(Path(cfg["initialization"]["codebook"]).expanduser()) as data:
        if cfg["action_key"] == "action_rotvec" and data["train_group"].item() != cfg["train_group"]:
            raise ValueError("Codebook and policy use different DexJoCo randomization groups")
        dataset.check_sources(
            data["task_name"].item(),
            data["train_episode_ids"].tolist(),
            selection_ids=data["selection_ids"].tolist(),
            episodes=data.get("episodes", ()),
        )
        cfg["codebook_export"] = data["codebook_export"].item()
        poses = torch.from_numpy(data["hand_prototypes"])
        hand = FieldNormalizer(
            torch.from_numpy(data["hand_normalizer_scale"]), torch.from_numpy(data["hand_normalizer_offset"])
        )
    if not len(poses) or not torch.isfinite(poses).all():
        raise ValueError("Hand prototypes must be nonempty and finite")
    hand.validate("hand")
    hand.check_width(poses)
    cfg["policy"]["num_codes"] = len(poses)
    model = initialize_policy(cfg, dataset)
    model.hand_codebook.load_state_dict({"hand_prototypes": poses})
    # Keep the arm in the policy's reference frame and the hand in the codebook's coordinates.
    action = model.normalizer["action"]
    action.scale[model.arm_dim :].copy_(hand.scale)
    action.offset[model.arm_dim :].copy_(hand.offset)
    return model
