"""Initialize a new policy from training demonstrations and optional pretrained components."""

import logging

import torch

from dexmani_policy.common.io import module_state
from dexmani_policy.models.build import build_policy

logger = logging.getLogger(__name__)


def validate_pretraining_sources(dataset, name, task_name, sources):
    """Count both fitting and model selection against the policy's training budget."""
    task = dataset.episode_store.attrs["task_name"]
    if task_name != task:
        logger.warning("Using %s from %s for policy task %s", name, task_name, task)
        return
    held_out = sources.intersection(dataset.sources["val_episode_ids"])
    if held_out:
        raise ValueError(f"{name} used {len(held_out)} held-out policy sources")
    extra = sources.difference(dataset.sources["train_episode_ids"])
    if extra:
        logger.warning("%s used %d sources outside the policy training split", name, len(extra))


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


def normalizer_states(state, keys):
    return {key: module_state(state, key) for key in keys}
