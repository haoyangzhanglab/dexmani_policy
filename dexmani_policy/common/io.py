"""Output directories, atomic writes and CPU checkpoint loading."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

# Replay and JSON tools share this module and can run without loading PyTorch.
if TYPE_CHECKING:
    from torch import Tensor


def output_path(directory: str | Path) -> Path:
    """Check the destination and create its parent before writing or staging results."""
    path = Path(directory).expanduser().resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """Publish a temporary sibling path atomically after the writer succeeds."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".dexmani-publish-", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: str | Path, record: dict[str, Any]) -> None:
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def module_state(state: Mapping[str, Tensor], name: str) -> dict[str, Tensor]:
    """Extract one submodule's state with names relative to that module."""
    prefix = name + "."
    return {key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)}


def save_checkpoint(path: str | Path, checkpoint: dict[str, Any]) -> None:
    import torch

    with atomic_path(path) as temporary:
        torch.save(checkpoint, temporary)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    import torch

    return torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True, mmap=True)
