"""Export PC1-ordered hand poses and load them into a DQ-RISE policy."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.common.io import atomic_path, load_checkpoint
from dexmani_policy.common.normalizer import FieldNormalizer
from dexmani_policy.models.action.hand_codec.codebook import LEARNED_RVQ_WEIGHTS
from dexmani_policy.models.action.hand_codec.reindex import ordered_hand_poses
from dexmani_policy.models.action.hand_codec.vqvae import HandVQVAE
from dexmani_policy.training.initialization import bind_pretraining, initialize_policy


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
    model.load_state_dict(checkpoint["model_state"], assign=True)
    model.float().eval()
    state = checkpoint["normalizer_state"]
    scale, offset = state["scale"], state["offset"]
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
    with atomic_path(output) as temporary, temporary.open("wb") as file:
        np.savez(file, **table)
    return len(poses)


def initialize_dqrise(cfg, dataset):
    """Fit arm coordinates on demonstrations and keep the exported hand coordinates."""
    if cfg["normalization"]["action"] != "limits":
        raise ValueError("DQ-RISE requires the codebook's limits normalization")
    with np.load(Path(cfg["initialization"]["codebook"]).expanduser(), allow_pickle=False) as data:
        export = data["codebook_export"].item()
        poses = torch.from_numpy(data["hand_prototypes"])
        scale = torch.from_numpy(data["hand_normalizer_scale"])
        offset = torch.from_numpy(data["hand_normalizer_offset"])
        # Only XHand selects the exported table by held-out MAE.
        selection = data["val_episode_ids"].tolist() if LEARNED_RVQ_WEIGHTS[export] else ()
        state = {"poses": poses, "scale": scale, "offset": offset}
        bind_pretraining(cfg, dataset, export, data["task_name"].item(), data["train_episode_ids"].tolist(),
                         state, selection_ids=selection, episodes=data.get("episodes", ()))
    if not len(poses) or not torch.isfinite(poses).all():
        raise ValueError("Hand prototypes must be nonempty and finite")
    hand = FieldNormalizer(scale, offset)
    hand.validate("hand")

    cfg["policy"]["num_codes"] = len(poses)
    model = initialize_policy(cfg, dataset)
    model.hand_codebook.load_state_dict({"hand_prototypes": poses})
    if hand.scale.shape != (model.hand_dim,):
        raise ValueError(f"Hand normalizer requires {model.hand_dim} scales and offsets")
    # Keep the arm in the policy's reference frame and the hand in the codebook's coordinates.
    action = model.normalizer["action"]
    action.scale[model.arm_dim:].copy_(hand.scale)
    action.offset[model.arm_dim:].copy_(hand.offset)
    return model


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
