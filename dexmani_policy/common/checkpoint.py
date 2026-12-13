from pathlib import Path

from dexmani_policy.common.io_util import atomic_path


def module_state(state, name):
    """Extract one submodule's state with names relative to that module."""
    prefix = name + "."
    return {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}


def save_checkpoint(path: str | Path, checkpoint: dict, *, update_latest: bool = False) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as temporary:
        torch.save(checkpoint, temporary)
    if update_latest:
        with atomic_path(path.with_name("latest.pt")) as temporary:
            temporary.unlink()
            temporary.symlink_to(path.name)


def load_checkpoint(path: str | Path) -> dict:
    import torch

    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
