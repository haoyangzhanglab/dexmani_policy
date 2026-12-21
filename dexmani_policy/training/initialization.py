"""Initialize a new policy from training demonstrations and optional pretrained components."""

from hashlib import sha256

import torch

from dexmani_policy.models.build import build_policy


def weights_sha256(*states):
    """Identify the loaded CPU tensors once, even if the source path is reused."""
    digest = sha256()
    for state in states:
        for name, tensor in sorted(state.items()):
            digest.update(repr((name, tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.detach().contiguous().numpy())
    return digest.hexdigest()


def initialize_policy(cfg, dataset, *, inherited=None):
    """Fit new fields on the training split, preserving the coordinates of any prior."""
    source = cfg["initialization"].get("rgb")
    if "rgb" in cfg["policy"]["encoder"]:
        from dexmani_policy.models.obs.rgb.base import resolve_rgb_architecture

        resolve_rgb_architecture(cfg["policy"]["encoder"]["rgb"], source)

    # Construct all layers before loading RGB weights to preserve seeded initialization.
    model = build_policy(cfg)
    if source is not None:
        model.obs_encoder.rgb_encoder.load_pretrained(source)
    dataset.fit_normalizer(model.normalizer, inherited=inherited, center_rotvec=model.center_rotvec)
    return model.to(device=cfg["training"]["device"], dtype=torch.float32)
