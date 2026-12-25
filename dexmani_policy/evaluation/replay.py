"""Replay the recorded controls of one evaluation episode and export calibrated sensor data."""

import json
import warnings
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.io import write_json
from dexmani_policy.evaluation import CAMERA_MODALITIES, EXPORT_MODALITIES
from dexmani_policy.evaluation.frames import camera_views, export_frames
from dexmani_policy.evaluation.recording import DEXJOCO_RNG_NAMES, initial_scene_state, load_replay, output_path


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


@contextmanager
def replay_environment(
    protocol: dict[str, Any],
    state: dict[str, Any],
    *,
    eval_seed: int,
    episode_seed: int,
    width: int,
    height: int,
    model_point_cloud: bool,
) -> Iterator[tuple[Any, float]]:
    if protocol["simulator"] == "dexmani_sim":
        from dexmani_sim import resolve_env_class
        from dexmani_sim.envs.config import reset_replay_env_kwargs
        from dexmani_sim.envs.lifecycle import open_env

        scene = state["scene_info"]
        kwargs = reset_replay_env_kwargs(scene, model_point_cloud=model_point_cloud)
        kwargs.update(
            render_mode="rgb_array",
            record_video=False,
            control_mode="joint",
            observation_keys=(),
            camera_width=width,
            camera_height=height,
        )
        with open_env(resolve_env_class(protocol["task_name"]), **kwargs) as env:
            env.reset(seed=episode_seed, options={"scene_info": scene})
            if not np.allclose(initial_scene_state(env), state["initial_state"], rtol=0, atol=1e-6):
                raise ValueError(f"DexManiSim replay start differs from evaluation for scene {episode_seed}")
            yield env, env.dt
    else:
        import mujoco
        from dexjoco.common import CONTROL_TIMESTEP
        from dexjoco.env_factory import make_env

        # Native pixel observations would render every camera at every physics step.
        options = protocol["env_kwargs"]
        with closing(
            make_env(
                protocol["task_name"],
                render_mode="none",
                action_format="rotvec",
                seed=eval_seed,
                render_width=width,
                render_height=height,
                offsamples=options.get("offsamples", 0),
                randomize=options["randomize"],
                randomize_dynamics=options["randomize_dynamics"],
            )
        ) as env:
            for name in DEXJOCO_RNG_NAMES:
                getattr(env, name).set_state(tuple(state["rng_before_reset"][name]))
            env.reset(options={"initial_state": state["initial_state"]})
            size = env.model.vis.global_
            size.offwidth, size.offheight = max(size.offwidth, width), max(size.offheight, height)
            env.renderer = mujoco.Renderer(env.model, height=height, width=width)
            yield env, CONTROL_TIMESTEP


def replay_steps(env: Any, actions: NDArray[Any], sim: bool) -> Iterator[dict[str, Any] | None]:
    """Pause before each recorded action, then expose the final state and outcome."""
    action_dim = env.robot.dof if sim else env.action_space.shape[0]
    if (
        actions.ndim != 2
        or not len(actions)
        or actions.shape[1] != action_dim
        or actions.dtype.kind not in "fiu"
        or not np.isfinite(actions).all()
    ):
        raise ValueError(f"Expected finite actions with shape (steps>0, {action_dim}), got {actions.shape}")

    for action in actions:
        yield None
        if sim:
            _, _, terminated, truncated, info = env.step_physics(action, collect_tactile=False)
        else:
            _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    outcome = {
        "success": bool(info["success" if sim else "is_success"]),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "total_steps": env.action_cnt if sim else env.state_machine.step_count,
    }
    if sim:
        outcome["failed"] = bool(info["failed"])
    yield outcome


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
    views = camera_views(sim, task, cameras) if selected.intersection(CAMERA_MODALITIES) else ()
    if min(width, height, frame_stride) <= 0 or (fps is not None and not (0 < fps < np.inf)):
        raise ValueError("Resolution, frame stride and FPS must be positive")

    if output_dir is None:
        output_dir = directory / "exports" / f"seed_{eval_seed}" / f"episode_{episode_index:03d}_{width}x{height}"
    output = output_path(output_dir)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        staging = Path(temporary)
        with replay_environment(
            protocol,
            state,
            eval_seed=eval_seed,
            episode_seed=episode_seed,
            width=width,
            height=height,
            model_point_cloud=model_point_cloud,
        ) as (env, dt):
            validate_control_dt(dt, protocol["control_dt_s"])
            if "rgb" in selected and fps is None:
                fps = 1 / dt if sim else env.metadata["render_fps"]
            frames, outcome = export_frames(
                staging,
                env,
                replay_steps(env, actions, sim),
                num_actions=len(actions),
                sim=sim,
                dt=dt,
                fps=fps,
                width=width,
                height=height,
                views=views,
                modalities=selected,
                stride=frame_stride,
            )
        if any(episode[key] != value for key, value in outcome.items()):
            warnings.warn("Replay outcome differs from evaluation", stacklevel=2)
        metadata = {
            "replay_artifact": episode["replay_artifact"],
            "simulator": simulator,
            "task_name": task,
            "eval_seed": eval_seed,
            "episode_index": episode_index,
            "action_space": "joint" if sim else "rotvec",
            **outcome,
            **frames,
        }
        if sim:
            metadata["episode_seed"] = episode_seed
        write_json(staging / "metadata.json", metadata)
        staging.rename(output)
    return output
