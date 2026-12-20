"""Initialize a new policy from training demonstrations and optional pretrained components."""

import hashlib

import torch

from dexmani_policy.models.build import build_policy


def bind_pretraining(cfg, dataset, method, task_name, fit_ids, state, *, selection_ids=(), episodes=None):
    """Validate the actual demonstration budget, then bind the shared first-stage artifact once."""
    fit, selection = set(fit_ids), set(selection_ids)
    used = fit | selection
    same_task = task_name == cfg["task_name"]
    store = dataset.episode_store
    reserved = set(store.attrs.get("holdout_ids", ()))
    if same_task or store.source_ranges is not None:  # Real UUIDs also identify renamed tasks.
        reserved.update(dataset.sources["val_episode_ids"])
    if held_out := used & reserved:
        raise ValueError(f"{method} used {len(held_out)} held-out policy demonstrations")
    train = set(dataset.sources["train_episode_ids"])
    if store.source_ranges is not None and episodes is not None:
        spans = {(uid, int(start), int(stop)) for uid, start, stop in episodes if uid in train}
        expected = {tuple(row) for row in cfg["training_windows"]["episodes"] if row[0] in used}
        if spans != expected:
            raise ValueError(f"{method} used different Raw rows. Use the same policy Zarr for both stages.")
    extra = used - train if same_task else used
    if extra and cfg["initialization"].get("allow_extra_demos") is not True:
        raise ValueError(
            f"{method} from {task_name} uses {len(extra)} demonstrations outside the policy split. "
            "Align fitting and selection IDs, or use +initialization.allow_extra_demos=true for transfer."
        )

    # Re-exporting identical weights may change the archive. Use the loaded CPU tensors and original demo IDs.
    digest = hashlib.sha256(repr((sorted(fit), sorted(selection))).encode())
    for name, tensor in sorted(state.items()):
        digest.update(repr((name, tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.detach().contiguous().numpy())
    cfg["pretraining"] = {
        "method": method, "task_name": task_name, "fit_demos": len(fit), "selection_demos": len(selection),
        "extra_demos": len(extra), "artifact": digest.hexdigest(),
    }
    if extra and same_task:
        # The simulator must also exclude scenes used only to fit or select the prior.
        cfg["pretraining"]["extra_episode_ids"] = sorted(extra)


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
