"""Replay the recorded controls of one evaluation episode and export calibrated sensor data."""

import argparse
import json
import warnings
from collections.abc import Sequence
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import imageio.v3 as iio
import numpy as np

from dexmani_policy.common.io_util import write_json
from dexmani_policy.env_runner.video import open_video
from dexmani_policy.evaluation.artifact import DEXJOCO_RNG_NAMES, load_artifact

CAMERA_MODALITIES = ("rgb", "depth", "point_cloud")
EXPORT_MODALITIES = (*CAMERA_MODALITIES, "model_point_cloud")


def select_episode(result: dict, eval_seed: int, episode_index: int) -> dict:
    for seed_result in result["seed_results"]:
        if seed_result["eval_seed"] == eval_seed:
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


# Each DexJoCo reset/step already calls render_camera for these native pixel observations.
def camera_views(simulator, task):
    if simulator == "dexmani_sim":
        return {"single_view_camera": None}
    if task.startswith("bimanual_"):
        return {"back": "ego", "handcam_rgb_left": "wrist_left", "handcam_rgb_right": "wrist_right"}
    return {"front": "ego", "left": "ego_left", "right": "ego_right", "handcam_rgb": "wrist"}


def dexjoco_camera(env, camera, rgb, fields, far):
    from dexjoco.policy_env import camera_intrinsic, depth_to_point_cloud

    cam_id = env.model.camera(camera).id
    position = env.data.cam_xpos[cam_id]
    rotation = env.data.cam_xmat[cam_id].reshape(3, 3)
    world_to_cv = rotation.T.copy()
    world_to_cv[1:] *= -1
    data = {"rgb": rgb, "camera_extrinsic": np.column_stack((world_to_cv, -world_to_cv @ position))}
    if "camera_intrinsic" in fields or "point_cloud" in fields:
        intrinsic = camera_intrinsic(*rgb.shape[:2], env.model.cam_fovy[cam_id])
        data["camera_intrinsic"] = intrinsic
    if "depth" in fields or "point_cloud" in fields:
        env.renderer.enable_depth_rendering()
        try:
            depth = env.render_camera(camera)
        finally:
            env.renderer.disable_depth_rendering()
        data["depth"] = depth
        data["valid_mask"] = np.isfinite(depth) & (depth > 0) & (depth < far * (1 - 1e-5))
        if "point_cloud" in fields:
            n = np.count_nonzero(data["valid_mask"])
            data["point_cloud"] = depth_to_point_cloud(
                rgb, depth, intrinsic=intrinsic, position=position, rotation=rotation, far=far, num_points=n,
            ) if n else np.empty((0, 6), dtype=np.float32)
    return data


def save_points(directory, points, index, timestamp):
    directory.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(directory / f"{index:06d}.npz", points=points, frame_index=index, timestamp=timestamp)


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


def export_frames(directory, env, observations, action_count, *, sim, dt, fps, width, height, views, modalities, stride):
    max_keyframes = (action_count + stride - 1) // stride + 1
    keyframes: list[int] = []
    keyframe_fields = modalities.intersection(CAMERA_MODALITIES)
    video_fields = modalities & {"rgb"}
    calibration: dict[str, dict[str, list]] = {name: {"extrinsics": []} for name in views}
    depth_range: dict[str, float] = {}
    if sim and "depth" in modalities:
        depth_range = {"near_m": env.camera.camera.near, "far_m": env.camera.camera.far}
    elif not sim and modalities & {"depth", "point_cloud"}:
        clipping = env.model.vis.map
        extent = env.model.stat.extent
        depth_range = {"near_m": clipping.znear * extent, "far_m": clipping.zfar * extent}
    writers, depths = {}, {}
    with ExitStack() as resources:
        if "depth" in modalities:
            (directory / "depth").mkdir()
        for name in views:
            if "rgb" in modalities:
                (directory / "rgb" / name).mkdir(parents=True)
                writers[name] = resources.enter_context(open_video(directory / "videos" / f"{name}.mp4", fps, width, height))
            if "depth" in modalities:
                # At stride=1 the sampled depths and masks can exceed RAM.
                depths[name] = {
                    key: np.memmap(resources.enter_context(TemporaryFile(dir=directory)), mode="w+",
                                   dtype=dtype, shape=(max_keyframes, height, width))
                    for key, dtype in (("depth", np.uint16 if sim else np.float32), ("valid_mask", np.bool_))
                }
        for index, (obs, outcome) in enumerate(observations):
            timestamp = index * dt
            keyframe = index % stride == 0 or outcome is not None
            if keyframe:
                keyframes.append(index)
                if "model_point_cloud" in modalities:
                    clouds = env.get_observation(("hand_pointcloud", "object_pointcloud"))
                    for role in ("hand", "object"):
                        save_points(directory / "model_point_cloud" / role, clouds[f"{role}_pointcloud"], index, timestamp)
            fields = keyframe_fields if keyframe else video_fields
            if not fields:
                continue
            camera_fields = fields | {"camera_extrinsic"}
            if index == 0:
                camera_fields.add("camera_intrinsic")
            if sim:
                env.scene.update_render()
            for name, pixel_key in views.items():
                if sim:
                    data = env.camera.get_data(frozenset(camera_fields))
                else:
                    data = dexjoco_camera(env, name, obs["pixels"][pixel_key], camera_fields, depth_range.get("far_m"))
                camera_calibration = calibration[name]
                if index == 0:
                    camera_calibration["intrinsics"] = data["camera_intrinsic"].reshape(3, 3).tolist()
                camera_calibration["extrinsics"].append(data["camera_extrinsic"].reshape(3, 4).tolist())
                if name in writers:
                    rgb = data["rgb"]
                    if rgb.shape != (height, width, 3):
                        raise ValueError(f"{name} rendered RGB shape {rgb.shape}, expected {(height, width, 3)}")
                    writers[name].write_frame(rgb)
                    if keyframe:
                        iio.imwrite(directory / "rgb" / name / f"{index:06d}.png", rgb)
                if "depth" in fields:
                    row = len(keyframes) - 1
                    depth = data["depth"]
                    target = depths[name]["depth"][row]
                    if depth.shape != target.shape or depth.dtype != target.dtype:
                        raise ValueError(f"{name} rendered depth {depth.shape} {depth.dtype}, "
                                         f"expected {target.shape} {target.dtype}")
                    target[:] = depth
                    depths[name]["valid_mask"][row] = depth > 0 if sim else data["valid_mask"]
                if "point_cloud" in fields:
                    points = data["point_cloud"].cpu().numpy() if sim else data["point_cloud"]
                    save_points(directory / "point_cloud" / name, points, index, timestamp)

        for name, arrays in depths.items():
            np.savez_compressed(
                directory / "depth" / f"{name}.npz",
                near_m=depth_range["near_m"], far_m=depth_range["far_m"],
                depth=arrays["depth"][:len(keyframes)], valid_mask=arrays["valid_mask"][:len(keyframes)],
                frame_indices=keyframes, timestamps=np.asarray(keyframes) * dt,
            )
    frames = {"keyframe_indices": keyframes, "frame_count": index + 1}
    if calibration:
        # Extrinsics follow video frames when RGB is exported and keyframes otherwise.
        frames["calibration"] = calibration
    return frames, outcome


def replay_episode(
    eval_dir: str | Path, eval_seed: int, episode_index: int, *, width: int = 640, height: int = 480,
    cameras: Sequence[str] = ("all",), modalities: Sequence[str] = CAMERA_MODALITIES,
    frame_stride: int = 10, fps: float | None = None, output_dir: str | Path | None = None,
) -> Path:
    directory = Path(eval_dir).expanduser().resolve()
    result = json.loads((directory / "result_details.json").read_text())
    episode = select_episode(result, eval_seed, episode_index)
    if "replay_artifact" not in episode:
        raise ValueError("No replay data for this episode. Run evaluation with --save-replay.")
    protocol = result["protocol"]
    simulator = protocol["simulator"]
    if simulator not in {"dexmani_sim", "dexjoco"}:
        raise ValueError(f"Unsupported replay simulator: {simulator}")
    sim = simulator == "dexmani_sim"
    action_space = "joint" if sim else "rotvec"
    actions, state = load_artifact(directory / episode["replay_artifact"])
    episode_seed = episode["episode_seed"] if sim else None
    task = protocol["task_name"]
    selected = set(modalities)
    if not selected or selected.difference(EXPORT_MODALITIES):
        raise ValueError(f"Select one or more export modalities from {EXPORT_MODALITIES}, got {modalities!r}")
    if "model_point_cloud" in selected and not sim:
        raise ValueError("model_point_cloud requires DexManiSim")
    views = {}
    if selected.intersection(CAMERA_MODALITIES):
        views = camera_views(simulator, task)
        if list(cameras) != ["all"]:
            if not cameras or set(cameras) - views.keys():
                raise ValueError(f"Available cameras for {task}: {list(views)}")
            views = {name: views[name] for name in cameras}
    if min(width, height, frame_stride) <= 0 or (fps is not None and not (0 < fps < np.inf)):
        raise ValueError("Resolution, frame stride and FPS must be positive")
    output = (Path(output_dir).expanduser().resolve() if output_dir else directory / "exports" /
              f"seed_{eval_seed}" / f"episode_{episode_index:03d}_{width}x{height}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Export directory must be empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        staging = Path(temporary)
        with replay_environment(protocol, state, eval_seed=eval_seed, episode_seed=episode_seed,
                                width=width, height=height,
                                model_point_cloud="model_point_cloud" in selected) as (env, dt, obs):
            if not np.isclose(dt, protocol["control_dt_s"], rtol=1e-6, atol=1e-9):
                raise ValueError(f"Replay control period mismatch: recorded {protocol['control_dt_s']} s, current {dt} s")
            action_dim = env.robot.dof if sim else env.action_space.shape[0]
            if (actions.ndim != 2 or not len(actions) or actions.shape[1] != action_dim
                    or actions.dtype.kind not in "fiu" or not np.isfinite(actions).all()):
                raise ValueError(f"Replay requires finite actions of shape (steps>0, {action_dim}), got {actions.shape}")
            if fps is None:
                fps = getattr(env, "metadata", {}).get("render_fps", 1 / dt)
            observations = replay_observations(env, obs, actions, sim)
            frames, outcome = export_frames(staging, env, observations, len(actions), sim=sim, dt=dt, fps=fps,
                                            width=width, height=height, views=views, modalities=selected,
                                            stride=frame_stride)
        changes = [f"{key}: {episode[key]} → {value}" for key, value in outcome.items() if episode[key] != value]
        if changes:
            warnings.warn(f"Replay outcome differs from evaluation ({', '.join(changes)})", stacklevel=2)
        metadata = {
            "replay_artifact": episode["replay_artifact"],
            "simulator": simulator, "task_name": task, "eval_seed": eval_seed, "episode_index": episode_index,
            "action_space": action_space, **({"episode_seed": episode_seed} if sim else {}),
            "modalities": sorted(selected), "dt": dt, "timestamp_unit": "s", **outcome, **frames,
        }
        if views:
            metadata.update(width=width, height=height, camera_intrinsic="OpenCV K, integer pixel centers",
                            camera_extrinsic="world to OpenCV camera [R|t], m")
        if "rgb" in selected:
            metadata["fps"] = fps
        if "depth" in selected:
            metadata["depth_unit"] = "mm" if sim else "m"
        if selected.intersection({"point_cloud", "model_point_cloud"}):
            metadata["point_cloud"] = {"frame": "world", "xyz_unit": "m", "rgb_range": [0, 1]}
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
