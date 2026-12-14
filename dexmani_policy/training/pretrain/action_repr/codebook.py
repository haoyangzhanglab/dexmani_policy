"""Export PC1-ordered hand poses for DQ-RISE."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from dexmani_policy.agents.action_repr.codebook import LEARNED_RVQ_WEIGHTS
from dexmani_policy.agents.action_repr.vqvae import HandVQVAE
from dexmani_policy.common.io import atomic_path, load_checkpoint


@torch.no_grad()
def build_hand_prototypes(
    model: HandVQVAE, hand_bounds: Tensor, *, use_learned_weights: bool = False,
) -> Tensor:
    """Directly decode all RVQ combinations in the VQ training coordinates."""
    device = hand_bounds.device
    embeddings = torch.stack([layer.embed for layer in model.quantizer.layers]).to(device)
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
    normalized = poses if use_learned_weights else poses.double()
    angles = (normalized - offset) / scale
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

    checkpoint = load_checkpoint(checkpoint_path)
    export = checkpoint["codebook_export"]
    learned = LEARNED_RVQ_WEIGHTS[export]
    # The checkpoint supplies every parameter and EMA buffer for this read-only export.
    with torch.device("meta"):
        model = HandVQVAE(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], assign=True)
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
