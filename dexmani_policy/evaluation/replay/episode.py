"""Replay the recorded controls of one evaluation episode and export calibrated sensor data."""

import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.io import write_json
from dexmani_policy.evaluation import CAMERA_MODALITIES, EXPORT_MODALITIES
from dexmani_policy.evaluation.recording import load_replay, output_path

from .dexjoco import DexJoCoReplay
from .dexmani_sim import DexManiSimReplay
from .frames import camera_views, export_frames

REPLAYS: dict[str, type[DexManiSimReplay | DexJoCoReplay]] = {"dexmani_sim": DexManiSimReplay, "dexjoco": DexJoCoReplay}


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
    rrd: bool = False,
    output_dir: str | Path | None = None,
) -> Path:
    selected_modalities = set(modalities)
    if not selected_modalities or not selected_modalities.issubset(EXPORT_MODALITIES):
        raise ValueError(f"Select one or more export modalities from {EXPORT_MODALITIES}, got {modalities!r}")
    if min(width, height, frame_stride) <= 0 or (fps is not None and not (0 < fps < np.inf)):
        raise ValueError("Resolution, frame stride and FPS must be positive")

    directory = Path(eval_dir).expanduser().resolve()
    result = json.loads((directory / "result_details.json").read_text())
    protocol = result["protocol"]
    simulator = protocol["simulator"]
    task = protocol["task_name"]
    replay_cls = REPLAYS.get(simulator)
    if replay_cls is None:
        raise ValueError(f"Calibrated sensor export is unavailable for {simulator}")

    if episode_index < 0:
        raise IndexError("Replay episode indices start at zero")
    episodes_by_seed = {row["eval_seed"]: row["episodes"] for row in result["seed_results"]}
    episode = episodes_by_seed[eval_seed][episode_index]
    actions, state = load_replay(directory / episode["replay_artifact"])

    metadata = {
        "replay_artifact": episode["replay_artifact"],
        "simulator": simulator,
        "task_name": task,
        "eval_seed": eval_seed,
        "episode_seed": episode["episode_seed"],
        "episode_index": episode_index,
    }

    views = (
        camera_views(replay_cls.views(task), task, cameras)
        if selected_modalities.intersection(CAMERA_MODALITIES)
        else ()
    )
    replay_context = replay_cls.open(
        protocol,
        state,
        seed=metadata[replay_cls.seed_key],
        width=width,
        height=height,
        model_point_cloud="model_point_cloud" in selected_modalities,
    )

    if output_dir is None:
        name = f"episode_{episode_index:03d}_{width}x{height}"
        output_dir = directory / "exports" / f"seed_{eval_seed}" / (name + "_rrd" if rrd else name)
    output = output_path(output_dir)

    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        staging = Path(temporary)
        with replay_context as scene:
            metadata["action_space"] = scene.action_space
            validate_control_dt(scene.dt, protocol["control_dt_s"])

            if actions.shape[1:] != (scene.action_dim,) or not len(actions):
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
                modalities=selected_modalities,
                stride=frame_stride,
                rrd=rrd,
            )

        if any(episode[key] != value for key, value in outcome.items()):
            warnings.warn("Replay outcome differs from evaluation", stacklevel=2)

        write_json(staging / "metadata.json", {**metadata, **outcome, **frames})
        staging.rename(output)

    return output
