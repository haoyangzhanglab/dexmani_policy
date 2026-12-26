"""Replay the recorded controls of one evaluation episode and export calibrated sensor data."""

import json
import warnings
from collections.abc import Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.io import write_json
from dexmani_policy.evaluation import CAMERA_MODALITIES, EXPORT_MODALITIES
from dexmani_policy.evaluation.frames import camera_views, export_frames
from dexmani_policy.evaluation.recording import load_replay, output_path
from dexmani_policy.evaluation.runners.dexjoco import DexJoCoReplay
from dexmani_policy.evaluation.runners.dexmani_sim import DexManiSimReplay


def load_episode(
    directory: Path, eval_seed: int, episode_index: int
) -> tuple[dict[str, Any], dict[str, Any], NDArray[Any], dict[str, Any]]:
    """Load the recorded controls and reset state for one evaluation episode."""
    result = json.loads((directory / "result_details.json").read_text())
    seeds = {row["eval_seed"]: row["episodes"] for row in result["seed_results"]}
    episode = {row["episode_index"]: row for row in seeds[eval_seed]}[episode_index]
    if "replay_artifact" not in episode:
        raise ValueError("No replay data for this episode. Run evaluation with --save-replay.")
    actions, state = load_replay(directory / episode["replay_artifact"])
    return result["protocol"], episode, actions, state


def replay_episode(
    eval_dir: str | Path,
    eval_seed: int,
    episode_index: int,
    *,
    width: int = 640,
    height: int = 480,
    cameras: Sequence[str] = ("all",),
    modalities: Sequence[str] = CAMERA_MODALITIES,
    frame_stride: int = 10,
    fps: float | None = None,
    output_dir: str | Path | None = None,
) -> Path:
    directory = Path(eval_dir).expanduser().resolve()
    protocol, episode, actions, state = load_episode(directory, eval_seed, episode_index)
    simulator = protocol["simulator"]
    task = protocol["task_name"]

    selected = set(modalities)
    if not selected or not selected.issubset(EXPORT_MODALITIES):
        raise ValueError(f"Select one or more export modalities from {EXPORT_MODALITIES}, got {modalities!r}")
    if min(width, height, frame_stride) <= 0 or (fps is not None and not (0 < fps < np.inf)):
        raise ValueError("Resolution, frame stride and FPS must be positive")

    metadata = {
        "replay_artifact": episode["replay_artifact"],
        "simulator": simulator,
        "task_name": task,
        "eval_seed": eval_seed,
        "episode_index": episode_index,
    }
    context: AbstractContextManager[DexManiSimReplay | DexJoCoReplay]
    if simulator == "dexmani_sim":
        metadata["episode_seed"] = episode["episode_seed"]
        available = DexManiSimReplay.views
        context = DexManiSimReplay.open(
            task,
            state,
            episode_seed=episode["episode_seed"],
            width=width,
            height=height,
            model_point_cloud="model_point_cloud" in selected,
        )
    elif simulator == "dexjoco":
        if "model_point_cloud" in selected:
            raise ValueError("model_point_cloud requires DexManiSim")
        available = DexJoCoReplay.views(task)
        context = DexJoCoReplay.open(protocol, state, eval_seed=eval_seed, width=width, height=height)
    else:
        raise ValueError(f"Unsupported replay simulator: {simulator}")
    views = camera_views(available, task, cameras) if selected.intersection(CAMERA_MODALITIES) else ()

    if output_dir is None:
        output_dir = directory / "exports" / f"seed_{eval_seed}" / f"episode_{episode_index:03d}_{width}x{height}"
    output = output_path(output_dir)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        staging = Path(temporary)
        with context as scene:
            metadata["action_space"] = scene.action_space
            validate_control_dt(scene.dt, protocol["control_dt_s"])
            if actions.ndim != 2 or not len(actions) or actions.shape[1] != scene.action_dim:
                raise ValueError(
                    f"Expected replay actions with shape (steps>0, {scene.action_dim}), got {actions.shape}"
                )
            if actions.dtype.kind not in "fiu" or not np.isfinite(actions).all():
                raise ValueError("Replay actions must be finite real numbers")
            frames, outcome = export_frames(
                staging,
                scene,
                actions,
                fps=fps,
                width=width,
                height=height,
                views=views,
                modalities=selected,
                stride=frame_stride,
            )
        if any(episode[key] != value for key, value in outcome.items()):
            warnings.warn("Replay outcome differs from evaluation", stacklevel=2)
        write_json(staging / "metadata.json", {**metadata, **outcome, **frames})
        staging.rename(output)
    return output
