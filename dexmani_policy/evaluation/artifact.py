import json
from pathlib import Path
from typing import Any

import numpy as np

from dexmani_policy.common.io_util import atomic_path

RESULT_SCHEMA_VERSION = 3
ARTIFACT_SCHEMA_VERSION = 1
DEXJOCO_RNG_NAMES = ("reset_rng", "dynamics_rng", "visual_rng")


def _numpy_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__} as JSON")


def save_artifact(directory: Path, actions: list[np.ndarray] | np.ndarray, metadata: dict[str, Any]) -> str:
    relative = Path("replay") / f"seed_{metadata['eval_seed']}" / f"episode_{metadata['episode_index']:03d}.npz"
    path = directory / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({**metadata, "schema_version": ARTIFACT_SCHEMA_VERSION}, default=_numpy_json, allow_nan=False)
    with atomic_path(path) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(stream, actions=np.asarray(actions), metadata=np.asarray(payload))
    return relative.as_posix()


def load_artifact(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        if metadata["schema_version"] != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(f"Unsupported replay artifact schema: {metadata['schema_version']}")
        return data["actions"], metadata
