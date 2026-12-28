"""Train the hand state VQ-VAE and export its codebook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from tqdm import trange

from dexmani_policy.common.actions import arm_hand_dims
from dexmani_policy.common.io import atomic_path
from dexmani_policy.common.normalizer import FieldNormalizer, limits_affine
from dexmani_policy.common.validation import nonnegative_float, positive_int
from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.loader import steps_per_epoch
from dexmani_policy.datasets.sequence import min_episode_len
from dexmani_policy.models.action.representations.hand_codebook import codebook_distances
from dexmani_policy.models.action.representations.hand_vqvae import HandStateVQVAE
from dexmani_policy.training.optim import build_lr_scheduler, optimizer_step
from dexmani_policy.training.pretrain import pretraining_config
from dexmani_policy.training.run import open_log

LEARNED_RVQ_WEIGHTS = {"equal_weight_pc1_radians": False, "xhand_learned_rvq_pc1": True}


def prepare_hand_data(cfg: dict[str, Any]) -> tuple[Tensor, Tensor | None, FieldNormalizer, Tensor]:
    """Fit on training frames only. XHand selection compares physical joint angles."""
    action_key = cfg["action_key"]
    store = EpisodeStore(cfg["zarr_path"], keys=[action_key])
    store.validate_task(cfg["task_name"])
    cfg["zarr_path"] = store.path
    fit_mask, train_ids, _ = store.split(cfg["dataset"], min_episode_len(cfg))

    # Both fitting and codebook selection consume the downstream policy's demonstration budget.
    training_data = cfg["training_data"] = {"episodes": store.episode_ranges(fit_mask)}
    if action_key == "action_rotvec":
        training_data["train_group"] = store.dexjoco_group

    arm_dim, _ = arm_hand_dims(store.frame_shapes[action_key][-1])
    held_out_hand = None
    if LEARNED_RVQ_WEIGHTS[cfg["codebook_export"]]:
        n_held_out = positive_int(cfg["training"]["selection_episodes"], "selection_episodes")
        if n_held_out >= len(train_ids):
            raise ValueError("XHand selection must leave at least one fitting demonstration")

        selection_ids = train_ids[-n_held_out:]
        training_data["selection_ids"] = selection_ids
        held_out_mask = fit_mask & np.isin(store.episode_ids, selection_ids)
        held_out_hand = torch.from_numpy(store.read_episodes(action_key, held_out_mask)[:, arm_dim:].copy())
        fit_mask &= ~held_out_mask

    train_hand = torch.from_numpy(store.read_episodes(action_key, fit_mask)[:, arm_dim:])
    low, high = torch.aminmax(train_hand, dim=0)
    hand_norm = FieldNormalizer(*limits_affine(low, high))
    hand_norm.validate("hand")

    normalized_hand = hand_norm.normalize(train_hand)
    hand_bounds = hand_norm.normalize(torch.stack((low, high)))
    return normalized_hand, held_out_hand, hand_norm, hand_bounds


def train_epoch(
    model: HandStateVQVAE,
    train_hand: Tensor,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    training: dict[str, Any],
) -> dict[str, float]:
    recon_weight, vq_weight = training["enc_loss_weight"], training["vq_loss_weight"]
    loss_sums = torch.zeros(2, device=train_hand.device)
    order = torch.randperm(len(train_hand), device=train_hand.device)
    batches = order.unfold(0, batch_size, batch_size)  # Drop the incomplete final batch.

    for indices in batches:
        recon_loss, vq_loss = model(train_hand[indices])
        loss = recon_weight * recon_loss + vq_weight * vq_loss
        lr = optimizer_step(optimizer, scheduler, loss, training["max_grad_norm"])
        loss_sums += torch.stack((recon_loss.detach(), vq_loss.detach()))

    # EMA buffers are updated outside autograd, so gradient checks cannot catch a corrupt codebook.
    if not torch.stack([buf.isfinite().all() for buf in model.quantizer.buffers()]).all():
        raise FloatingPointError("Non-finite VQ codebook or EMA state")

    recon_loss, vq_loss = (loss_sums / len(batches)).tolist()
    return {
        "train_enc": recon_loss,
        "train_vq": vq_loss,
        "train_total": recon_weight * recon_loss + vq_weight * vq_loss,
        "lr": lr,
    }


def pc1_order(angles: Tensor) -> NDArray[np.intp]:
    """Sort poses along the first principal axis of the joint angles in radians."""
    angles_np = angles.double().numpy()
    centered = angles_np - angles_np.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]

    # Fix the sign of PC1 so an SVD sign flip cannot reverse the codebook order.
    if axis[np.abs(axis).argmax()] < 0:
        axis = -axis
    return np.argsort(centered @ axis, kind="stable")


@torch.no_grad()
def reindex_hand_states(
    model: HandStateVQVAE, hand_bounds: Tensor, normalizer: FieldNormalizer, *, use_learned_weights: bool
) -> Tensor:
    """Decode every RVQ combination and rank the resulting poses in physical coordinates."""
    embeddings = torch.stack([layer.embed for layer in model.quantizer.layers]).cpu()
    num_groups, codebook_size, _ = embeddings.shape
    codes = torch.arange(codebook_size)
    indices = torch.cartesian_prod(*([codes] * num_groups)).reshape(-1, num_groups)
    combinations = embeddings[torch.arange(num_groups), indices]

    if use_learned_weights:
        weights = model.quantizer.layer_weights.cpu().softmax(0)
        latents = (combinations * weights[:, None]).sum(dim=1)
    else:
        latents = combinations.mean(dim=1)

    # Score snapshots with the same CPU decoder arithmetic used by export.
    decoder_state = {name: tensor.cpu() for name, tensor in model.decoder.state_dict().items()}
    poses = torch.func.functional_call(model.decoder, decoder_state, (latents,)).float()
    if not torch.isfinite(poses).all():
        raise ValueError("VQ decoder produced non-finite hand states")
    poses.clamp_(min=hand_bounds[0], max=hand_bounds[1])

    # The learned table stores float32 radians. The equal-weight table stores normalized poses.
    angles = normalizer.unnormalize(poses if use_learned_weights else poses.double())
    pose_order = pc1_order(angles)
    return (angles if use_learned_weights else poses)[pose_order]


def xhand_mae_rad(poses: Tensor, targets: Tensor) -> float:
    # Limit each FP32 distance matrix to 16 MiB.
    bytes_per_target = 4 * len(poses)
    batches = targets.split(max(1, (16 << 20) // bytes_per_target))
    nearest = torch.cat([codebook_distances(batch, poses).argmin(1) for batch in batches])
    return (targets - poses[nearest]).abs_().mean().item()


def train_vqvae(cfg: dict[str, Any]) -> None:
    if "max_updates" in cfg:
        raise ValueError("VQ-VAE exports by epoch. Set training.num_epochs instead of +max_updates.")

    training = cfg["training"]
    device = torch.device(training["device"])
    num_epochs = training["num_epochs"]
    nonnegative_float(training["max_grad_norm"], "training.max_grad_norm")

    train_hand, held_out_hand, hand_norm, hand_bounds = prepare_hand_data(cfg)
    if held_out_hand is not None:
        eval_every = positive_int(training["selection_every_epochs"], "selection_every_epochs")

    batch_size = cfg["dataloader"]["batch_size"]
    updates_per_epoch = steps_per_epoch(len(train_hand), batch_size)
    train_hand = train_hand.to(device)

    model_config = dict(cfg["model"], hand_dim=train_hand.shape[1])
    vqvae = HandStateVQVAE(**model_config).to(device)
    optimizer = torch.optim.AdamW(vqvae.parameters(), **cfg["optimizer"], fused=device.type == "cuda")
    scheduler = build_lr_scheduler(optimizer, training, total_steps=updates_per_epoch * num_epochs)

    best_mae = float("inf")
    with open_log(cfg) as log, trange(1, num_epochs + 1, desc="Epochs", mininterval=5) as epochs:
        for epoch in epochs:
            metrics = train_epoch(vqvae, train_hand, batch_size, optimizer, scheduler, training)

            if held_out_hand is not None and (epoch % eval_every == 0 or epoch == num_epochs):
                poses = reindex_hand_states(vqvae, hand_bounds, hand_norm, use_learned_weights=True)
                mae = xhand_mae_rad(poses, held_out_hand)
                metrics["val_mae_rad"] = mae
                if mae < best_mae:
                    best_mae, export_poses, export_epoch = mae, poses, epoch

            epochs.set_postfix(loss=metrics["train_total"], refresh=False)
            print(json.dumps({"epoch": epoch, **metrics}, allow_nan=False), file=log)

    if held_out_hand is None:
        export_poses = reindex_hand_states(vqvae, hand_bounds, hand_norm, use_learned_weights=False)
        export_epoch = num_epochs
        scale, offset = hand_norm.scale, hand_norm.offset
    else:
        # Learned XHand prototypes are already in radians.
        scale, offset = torch.ones_like(hand_norm.scale), torch.zeros_like(hand_norm.offset)

    codebook_path = Path(cfg["output_dir"]) / "codebook.npz"
    with atomic_path(codebook_path) as temporary, temporary.open("wb") as file:
        np.savez(
            file,
            hand_prototypes=export_poses,
            hand_normalizer_scale=scale,
            hand_normalizer_offset=offset,
            codebook_export=cfg["codebook_export"],
            pretraining=json.dumps(pretraining_config(cfg, model=model_config)),
            task_name=cfg["task_name"],
            epoch=export_epoch,
            **cfg["training_data"],
        )
    print(f"Saved {codebook_path} from epoch {export_epoch}")
