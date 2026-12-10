import json
from pathlib import Path

import numpy as np

from dexmani_policy.common.io_util import atomic_path

DEXJOCO_RNG_NAMES = ("reset_rng", "dynamics_rng", "visual_rng")


def numpy_json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__} as JSON")


def save_artifact(path: Path, actions: np.ndarray, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, default=numpy_json_value, allow_nan=False)
    with atomic_path(path) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(stream, actions=actions, metadata=payload)


def load_artifact(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as data:
        return data["actions"], json.loads(data["metadata"].item())
