"""Export and load PC1-ordered hand poses for DQ-RISE."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from dexmani_policy.agents.action_repr.vqvae import HandVQVAE
from dexmani_policy.common.io_util import atomic_path

DQ_RISE_EXPORT = "equal_weight_pc1_radians"
XHAND_EXPORT = "xhand_learned_rvq_pc1"


def load_codebook(
    path: str | Path, *, hand_dim: int, task_name: str, train_sources, val_sources,
) -> tuple[Tensor, Tensor, Tensor]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        export = validate_codebook_export(data["codebook_export"].item())
        poses = torch.from_numpy(data["hand_prototypes"])
        scale = torch.from_numpy(data["hand_normalizer_scale"])
        offset = torch.from_numpy(data["hand_normalizer_offset"])
        logger = logging.getLogger(__name__)
        prior_task = data["task_name"].item()
        if prior_task != task_name:
            logger.warning("Using %s VQ codebook for policy task %s", prior_task, task_name)
        else:
            fit_sources = set(data["train_source_episodes"].tolist())
            validation_sources = set(data["val_source_episodes"].tolist())
            held_out = fit_sources & val_sources
            if export == XHAND_EXPORT:
                # XHand selects its exported checkpoint by validation MAE.
                held_out.update(validation_sources & val_sources)
            if held_out:
                raise ValueError(f"VQ fitting or table-selection split overlaps {len(held_out)} held-out policy sources")
            extra_fit = fit_sources - train_sources
            extra_val = validation_sources - (train_sources | val_sources)
            if extra_fit or extra_val:
                logger.warning(
                    "VQ training used %d sources outside policy training, "
                    "VQ validation used %d outside policy training/validation",
                    len(extra_fit), len(extra_val),
                )
    if poses.ndim != 2 or poses.shape[1] != hand_dim or len(poses) == 0:
        raise ValueError(f"Hand codebook requires hand_prototypes shape [K>0,{hand_dim}]")
    if scale.shape != (hand_dim,) or offset.shape != (hand_dim,):
        raise ValueError(f"Hand normalizer requires {hand_dim} scales and offsets")
    if any(value.is_complex() or value.dtype == torch.bool for value in (poses, scale, offset)):
        raise ValueError("Hand codebook requires real numeric values")
    poses, scale, offset = poses.float(), scale.float(), offset.float()
    if not all(torch.isfinite(value).all() for value in (poses, scale, offset)) or (scale == 0).any():
        raise ValueError("Hand poses and affine parameters must be finite with nonzero joint scales")
    return poses, scale, offset


def validate_codebook_export(name: str) -> str:
    if name not in (DQ_RISE_EXPORT, XHAND_EXPORT):
        raise ValueError(f"Unsupported DQ-RISE codebook export {name!r}")
    return name


@torch.no_grad()
def build_hand_prototypes(
    model: HandVQVAE, hand_bounds: Tensor, *, use_learned_weights: bool = False,
) -> Tensor:
    """Directly decode all RVQ combinations in the VQ training coordinates."""
    device = hand_bounds.device
    embeddings = model.codebooks.to(device)
    num_groups, codebook_size, _ = embeddings.shape
    codes = torch.arange(codebook_size, device=device)
    indices = torch.cartesian_prod(*([codes] * num_groups)).reshape(-1, num_groups)
    groups = torch.arange(num_groups, device=device)
    combinations = embeddings[groups, indices]
    if use_learned_weights:
        weights = model.quantizer.layer_weights.to(device).softmax(0)
        latent = (combinations * weights[:, None]).sum(dim=1)
    else:
        latent = combinations.mean(dim=1)
    if device == model.quantizer.layer_weights.device:
        poses = model.decoder(latent)
    else:
        # Score GPU snapshots with the same CPU decoder arithmetic used by export.
        state = {name: tensor.to(device) for name, tensor in model.decoder.state_dict().items()}
        poses = torch.func.functional_call(model.decoder, state, (latent,), strict=True)
    poses = poses.float()
    if not torch.isfinite(poses).all():
        raise ValueError("VQ decoder produced non-finite hand states")
    return poses.clamp(min=hand_bounds[0], max=hand_bounds[1])


def ordered_hand_poses(
    model: HandVQVAE, hand_bounds: Tensor, scale: Tensor, offset: Tensor, *, use_learned_weights: bool,
) -> Tensor:
    poses = build_hand_prototypes(model, hand_bounds.cpu(), use_learned_weights=use_learned_weights)
    # The learned table stores float32 radians. The equal-weight table stores normalized poses.
    angles = ((poses if use_learned_weights else poses.double()) - offset) / scale
    centered = angles.double().numpy()
    centered = centered - centered.mean(axis=0)
    axis = np.linalg.svd(centered, full_matrices=False)[2][0]
    if axis[np.abs(axis).argmax()] < 0:
        axis = -axis
    order = np.argsort(centered @ axis, kind="stable")
    return (angles if use_learned_weights else poses)[order]


@torch.no_grad()
def export_codebook(checkpoint_path: str | Path, output_path: str | Path, *, overwrite: bool = False) -> int:
    output = Path(output_path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Codebook already exists at {output}. Use --overwrite to replace it.")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    export = validate_codebook_export(checkpoint["codebook_export"])
    learned = export == XHAND_EXPORT
    # The checkpoint supplies every parameter and EMA buffer for this read-only export.
    with torch.device("meta"):
        model = HandVQVAE(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True, assign=True)
    model.float().eval()
    state = checkpoint["normalizer_state_dict"]
    scale, offset = state["fields.hand.scale"], state["fields.hand.offset"]
    poses = ordered_hand_poses(model, checkpoint["hand_bounds"], scale, offset, use_learned_weights=learned)
    table = dict(
        hand_prototypes=poses,
        hand_normalizer_scale=torch.ones_like(scale) if learned else scale,
        hand_normalizer_offset=torch.zeros_like(offset) if learned else offset,
        codebook_export=export,
        task_name=checkpoint["task_name"],
        epoch=checkpoint["epoch"],
        **checkpoint["training_data"],
    )
    if learned:
        table["rvq_layer_weights"] = model.quantizer.layer_weights.softmax(0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(output) as temporary, temporary.open("wb") as file:
        np.savez(file, **table)
    return len(poses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    count = export_codebook(args.checkpoint, args.output, overwrite=args.overwrite)
    print(f"Exported {count} hand states to {args.output}")


if __name__ == "__main__":
    main()
