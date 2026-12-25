"""Replay controls, reset state and episode video files."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.io import atomic_path

DEXJOCO_RNG_NAMES = ("reset_rng", "dynamics_rng", "visual_rng")


def output_path(directory: str | Path) -> Path:
    """Check the destination and create its parent before writing or staging results."""
    path = Path(directory).expanduser().resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def initial_scene_state(env: Any) -> NDArray[Any]:
    """Compare robot joints and actual rigid poses *after* DexManiSim has settled."""
    objects = (
        env.manipulated_objects + env.goal_related_objects + env.additional_stability_objects + env.clutter_objects
    )
    poses = (entity.get_pose() for obj in objects for entity in env.object_entities(obj))
    return np.concatenate([env.robot.get_qpos(), *(pose.to_transformation_matrix()[:3].ravel() for pose in poses)])


def save_replay(path: Path, actions: NDArray[Any], state: dict[str, Any]) -> None:
    payload = json.dumps(state, default=lambda value: value.tolist(), allow_nan=False)
    with atomic_path(path) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(stream, actions=actions, metadata=payload)


def load_replay(path: Path) -> tuple[NDArray[Any], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as data:
        return data["actions"], json.loads(data["metadata"].item())


@contextmanager
def open_video(path: Path, fps: float, width: int, height: int) -> Iterator[Any]:
    import imageio.v3 as iio

    path.parent.mkdir(parents=True, exist_ok=True)
    with iio.imopen(path, "w", plugin="pyav") as writer:
        pixel_format = "yuv444p" if width % 2 or height % 2 else "yuv420p"
        writer.init_video_stream("libx264", fps=float(fps), pixel_format=pixel_format)
        yield writer


def save_episode_video(frames: NDArray[np.uint8] | None, fps: float, path: Path) -> None:
    if frames is None or len(frames) == 0:
        raise ValueError(f"No video frames for {path}")
    _, height, width, _ = frames.shape
    with open_video(path, fps, width, height) as writer:
        for frame in frames:
            writer.write_frame(frame)
