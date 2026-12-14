"""Replay the recorded controls of one evaluation episode and export calibrated sensor data."""

import argparse
import json
import warnings
from collections.abc import Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dexmani_policy.common.config import validate_control_dt
from dexmani_policy.common.io_util import write_json
from dexmani_policy.evaluation.artifact import DEXJOCO_RNG_NAMES, load_artifact
from dexmani_policy.evaluation.frames import (
    CAMERA_MODALITIES,
    EXPORT_MODALITIES,
    camera_views,
    export_frames,
)


def select_episode(result: dict, eval_seed: int, episode_index: int) -> dict:
    for seed_result in result["seed_results"]:
        if seed_result["eval_seed"] != eval_seed:
            continue
        for episode in seed_result["episodes"]:
            if episode["episode_index"] == episode_index:
                return episode
    raise ValueError(f"No evaluation episode with seed {eval_seed}, index {episode_index}")


@contextmanager
def replay_environment(protocol, state, *, eval_seed, episode_seed, width, height, model_point_cloud):
    if protocol["simulator"] == "dexmani_sim":
        from dexmani_sim import resolve_env_class
        from dexmani_sim.envs.config import reset_replay_env_kwargs
        from dexmani_sim.envs.lifecycle import open_env

        scene = state["scene_info"]
        kwargs = reset_replay_env_kwargs(scene, model_point_cloud=model_point_cloud)
        kwargs.update(render_mode="rgb_array", record_video=False, control_mode="joint",
                      observation_keys=(), camera_width=width, camera_height=height)
        with open_env(resolve_env_class(protocol["task_name"]), **kwargs) as env:
            obs, _ = env.reset(seed=episode_seed, options={"scene_info": scene})
            yield env, env.dt, obs
    else:
        from dexjoco.policy_env import DexJoCoEnv

        kwargs = {
            **protocol["env_kwargs"], "render_width": width, "render_height": height,
            "sensor_modalities": (), "action_format": "rotvec", "seed": eval_seed, "record_video": False,
        }
        with closing(DexJoCoEnv(protocol["task_name"], **kwargs)) as wrapper:
            env = wrapper.unwrapped
            for name in DEXJOCO_RNG_NAMES:
                getattr(env, name).set_state(tuple(state["rng_before_reset"][name]))
            obs, _ = env.reset(options={"initial_state": state["initial_state"]})
            yield env, wrapper.dt, obs


def replay_observations(env, obs, actions, sim):
    for action in actions:
        yield obs, None
        if sim:
            obs, _, terminated, truncated, info = env.step_physics(action, collect_tactile=False)
        else:
            obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    outcome = {"success": bool(info["success" if sim else "is_success"]),
               "terminated": bool(terminated), "truncated": bool(truncated),
               "total_steps": env.action_cnt if sim else env.state_machine.step_count}
    if sim:
        outcome["failed"] = bool(info["failed"])
    yield obs, outcome


def replay_episode(
    eval_dir: str | Path, eval_seed: int, episode_index: int, *, width: int = 640, height: int = 480,
    cameras: Sequence[str] = ("all",), modalities: Sequence[str] = CAMERA_MODALITIES,
    frame_stride: int = 10, fps: float | None = None, output_dir: str | Path | None = None,
) -> Path:
    directory = Path(eval_dir).expanduser().resolve()
    result = json.loads((directory / "result_details.json").read_text())
    episode = select_episode(result, eval_seed, episode_index)
    artifact = episode.get("replay_artifact")
    if artifact is None:
        raise ValueError("No replay data for this episode. Run evaluation with --save-replay.")
    protocol = result["protocol"]
    simulator = protocol["simulator"]
    if simulator not in {"dexmani_sim", "dexjoco"}:
        raise ValueError(f"Unsupported replay simulator: {simulator}")
    sim = simulator == "dexmani_sim"
    episode_seed = episode["episode_seed"]
    task = protocol["task_name"]

    selected = set(modalities)
    if not selected or not selected.issubset(EXPORT_MODALITIES):
        raise ValueError(f"Select one or more export modalities from {EXPORT_MODALITIES}, got {modalities!r}")
    model_point_cloud = "model_point_cloud" in selected
    if model_point_cloud and not sim:
        raise ValueError("model_point_cloud requires DexManiSim")
    views = camera_views(sim, task, cameras) if selected.intersection(CAMERA_MODALITIES) else {}
    if min(width, height, frame_stride) <= 0 or (fps is not None and not (0 < fps < np.inf)):
        raise ValueError("Resolution, frame stride and FPS must be positive")

    if output_dir is None:
        output_dir = directory / "exports" / f"seed_{eval_seed}" / f"episode_{episode_index:03d}_{width}x{height}"
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Export directory must be empty: {output}")
    actions, state = load_artifact(directory / artifact)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        staging = Path(temporary)
        with replay_environment(protocol, state, eval_seed=eval_seed, episode_seed=episode_seed,
                                width=width, height=height, model_point_cloud=model_point_cloud) as (env, dt, obs):
            validate_control_dt(dt, protocol["control_dt_s"])
            action_dim = env.robot.dof if sim else env.action_space.shape[0]
            if (actions.ndim != 2 or not len(actions) or actions.shape[1] != action_dim
                    or actions.dtype.kind not in "fiu" or not np.isfinite(actions).all()):
                raise ValueError(f"Replay requires finite actions of shape (steps>0, {action_dim}), got {actions.shape}")
            if fps is None:
                fps = 1 / dt if sim else env.metadata["render_fps"]
            observations = replay_observations(env, obs, actions, sim)
            frames, outcome = export_frames(
                staging, env, observations, num_actions=len(actions), sim=sim, dt=dt, fps=fps,
                width=width, height=height, views=views, modalities=selected, stride=frame_stride,
            )
        changes = [f"{key}: {episode[key]} → {value}" for key, value in outcome.items() if episode[key] != value]
        if changes:
            warnings.warn(f"Replay outcome differs from evaluation ({', '.join(changes)})", stacklevel=2)
        metadata = {
            "replay_artifact": artifact,
            "simulator": simulator, "task_name": task, "eval_seed": eval_seed, "episode_index": episode_index,
            "action_space": "joint" if sim else "rotvec",
            **outcome, **frames,
        }
        if sim:
            metadata["episode_seed"] = episode_seed
        write_json(staging / "metadata.json", metadata)
        staging.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--eval-seed", required=True, type=int, help="Evaluation seed in result_details.json")
    parser.add_argument("--episode-index", required=True, type=int, help="Zero-based episode index within that seed")
    parser.add_argument("--width", type=int, help="Render width (default: 640)")
    parser.add_argument("--height", type=int, help="Render height (default: 480)")
    parser.add_argument("--cameras", nargs="+", help="Camera names (default: all task views)")
    parser.add_argument("--modalities", nargs="+", choices=EXPORT_MODALITIES,
                        help="Default: rgb depth point_cloud")
    parser.add_argument("--frame-stride", type=int, help="Keyframe interval in control steps (default: 10)")
    parser.add_argument("--fps", type=float, help="Override video playback rate")
    parser.add_argument("--output-dir", type=Path,
                        help="Empty export directory. Defaults to a per-episode directory under EVAL_DIR/exports.")
    print(replay_episode(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
