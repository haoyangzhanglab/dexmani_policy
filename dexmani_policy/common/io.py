import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_path(path: str | os.PathLike[str]) -> Iterator[Path]:
    """Publish a temporary sibling path atomically after the writer succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".dexmani-publish-", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, record):
    with atomic_path(path) as temporary:
        temporary.write_text(
            json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )


def module_state(state, name):
    """Extract one submodule's state with names relative to that module."""
    prefix = name + "."
    return {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}


def save_checkpoint(path: str | Path, checkpoint: dict, *, update_latest: bool = False) -> None:
    import torch

    path = Path(path).expanduser()
    with atomic_path(path) as temporary:
        torch.save(checkpoint, temporary)
    if update_latest:
        with atomic_path(path.with_name("latest.pt")) as temporary:
            temporary.unlink()
            temporary.symlink_to(path.name)


def load_checkpoint(path: str | Path) -> dict:
    import torch

    return torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True, mmap=True)
