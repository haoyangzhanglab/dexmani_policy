"""Decode RVQ combinations and re-index hand states along PC1 (DQ-RISE, §III-C)."""

import numpy as np
import torch
from torch import Tensor

from dexmani_policy.common.normalizer import FieldNormalizer

from .vqvae import HandVQVAE


@torch.no_grad()
def ordered_hand_poses(
    model: HandVQVAE, hand_bounds: Tensor, normalizer: FieldNormalizer, *, use_learned_weights: bool
) -> Tensor:
    """Decode every RVQ combination and sort by its projection onto PC1 in radians."""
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
    state = {name: tensor.cpu() for name, tensor in model.decoder.state_dict().items()}
    poses = torch.func.functional_call(model.decoder, state, (latents,)).float()
    if not torch.isfinite(poses).all():
        raise ValueError("VQ decoder produced non-finite hand states")
    poses.clamp_(min=hand_bounds[0], max=hand_bounds[1])

    # The learned table stores float32 radians. The equal-weight table stores normalized poses.
    angles = normalizer.unnormalize(poses if use_learned_weights else poses.double())
    centered = angles.double().numpy()
    centered = centered - centered.mean(axis=0)
    axis = np.linalg.svd(centered, full_matrices=False)[2][0]
    # Fix the arbitrary sign of PC1 so the same pose keeps its rank across exports.
    if axis[np.abs(axis).argmax()] < 0:
        axis = -axis
    order = np.argsort(centered @ axis, kind="stable")
    return (angles if use_learned_weights else poses)[order]
