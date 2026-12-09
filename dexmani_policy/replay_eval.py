"""Replay the recorded controls of one evaluation episode and export calibrated sensor data."""

import argparse
import json
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import imageio.v3 as iio
import numpy as np

from dexmani_policy.common.io_util import cleanup_on_exit, write_json
from dexmani_policy.env_runner.video import open_video
from dexmani_policy.evaluation.artifact import (
    DEXJOCO_RNG_NAMES,
    RESULT_SCHEMA_VERSION,
    load_artifact,
)


def select_episode(directory: Path, eval_seed: int, episode_index: int) -> dict:
    result = json.loads((directory / "result_details.json").read_text())
    if result["schema_version"] != RESULT_SCHEMA_VERSION:
        raise ValueError(f"Evaluation replay requires result_details.json schema {RESULT_SCHEMA_VERSION}")
    for group in result["seed_results"]:
        if group["eval_seed"] == eval_seed:
            for episode in group["episodes"]:
                if episode["episode_index"] == episode_index:
                    return episode
    raise ValueError(f"No evaluation episode with seed {eval_seed}, index {episode_index}")


def check_match(expected, actual):
    for key, value in actual.items():
        if value != expected[key]:
            raise ValueError(f"Replay Mismatch: {key}: expected {expected[key]!r}, got {value!r}")


@contextmanager
def replay_environment(meta, width, height):
    if meta["simulator"] == "dexmani_sim":
        from dexmani_sim import resolve_env_class
        from dexmani_sim.envs.config import reset_replay_env_kwargs
        from dexmani_sim.envs.lifecycle import open_env

        scene = meta["scene_info"]
        kwargs = reset_replay_env_kwargs(scene)
        kwargs.update(render_mode="rgb_array", record_video=False, control_mode="joint",
                      observation_keys=(), camera_width=width, camera_height=height)
        with open_env(resolve_env_class(meta["task_name"]), **kwargs) as env:
            obs, info = env.reset(seed=meta["episode_seed"], options={"scene_info": scene})
            yield env, env.dt, obs, info
    else:
        from dexjoco.common import CONTROL_TIMESTEP
        from dexjoco.env_factory import make_env

        # The policy wrapper defaults to zero MSAA and takes num_points itself.
        kwargs = {"offsamples": 0, **meta["env_kwargs"]}
        kwargs.pop("num_points", None)
        kwargs.update(render_mode="rgb_array", action_format="rotvec", seed=meta["eval_seed"],
                      render_width=width, render_height=height)
        env = make_env(meta["task_name"], **kwargs)
        with cleanup_on_exit(env.close):
            for name in DEXJOCO_RNG_NAMES:
                getattr(env, name).set_state(tuple(meta["rng_before_reset"][name]))
            obs, info = env.reset(options={"initial_state": meta["initial_state"]})
            yield env, CONTROL_TIMESTEP, obs, info


# Each DexJoCo reset/step already calls render_camera for these native pixel observations.
def camera_views(simulator, task):
    if simulator == "dexmani_sim":
        return {"single_view_camera": None}
    if task.startswith("bimanual_"):
        return {"back": "ego", "handcam_rgb_left": "wrist_left", "handcam_rgb_right": "wrist_right"}
    return {"front": "ego", "left": "ego_left", "right": "ego_right", "handcam_rgb": "wrist"}


def dexjoco_camera(env, camera, rgb, fields):
    from dexjoco.policy_env import camera_intrinsic, depth_to_point_cloud

    cam_id = env.model.camera(camera).id
    intrinsic = camera_intrinsic(*rgb.shape[:2], env.model.cam_fovy[cam_id])
    position = env.data.cam_xpos[cam_id]
    rotation = env.data.cam_xmat[cam_id].reshape(3, 3)
    world_to_cv = rotation.T.copy()
    world_to_cv[1:] *= -1
    data = {"rgb": rgb, "camera_intrinsic": intrinsic,
            "camera_extrinsic": np.column_stack((world_to_cv, -world_to_cv @ position))}
    if "depth" in fields or "point_cloud" in fields:
        env.renderer.enable_depth_rendering()
        try:
            depth = env.render_camera(camera)
        finally:
            env.renderer.disable_depth_rendering()
        data["depth"] = depth
        if "point_cloud" in fields:
            far = env.model.vis.map.zfar * env.model.stat.extent
            n = np.count_nonzero(np.isfinite(depth) & (depth > 0) & (depth < far * (1 - 1e-5)))
            data["point_cloud"] = depth_to_point_cloud(
                rgb, depth, intrinsic=intrinsic, position=position, rotation=rotation, far=far, num_points=n,
            ) if n else np.empty((0, 6), dtype=np.float32)
    return data


def save_points(directory, points, index, timestamp):
    directory.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(directory / f"{index:06d}.npz", points=points, frame_index=index, timestamp=timestamp)


def replay_observations(env, obs, info, actions, episode, sim):
    yield obs
    terminated = truncated = False
    for index, action in enumerate(actions, start=1):
        if sim:
            obs, _, terminated, truncated, info = env.step_physics(action, collect_tactile=False)
        else:
            obs, _, terminated, truncated, info = env.step(action)
        if (terminated or truncated) and index < len(actions):
            raise ValueError(f"Replay Mismatch: environment ended after {index} of {len(actions)} actions")
        yield obs

    outcome = {"success": bool(info["success" if sim else "is_success"]),
               "terminated": bool(terminated), "truncated": bool(truncated)}
    if sim:
        outcome["failed"] = bool(info["failed"])
    count = env.action_cnt if sim else env.state_machine.step_count
    check_match(episode, {**outcome, "total_steps": count})


def export_frames(directory, env, observations, last, *, sim, dt, fps, width, height, views, modalities, stride):
    keyframes = [*range(0, last, stride), last]
    key_rows = {frame: row for row, frame in enumerate(keyframes)}
    timestamps = np.arange(last + 1) * dt
    calibration: dict[str, dict[str, list]] = {name: {"intrinsics": [], "extrinsics": []} for name in views}
    writers, depths = {}, {}
    with ExitStack() as resources:
        for name in views:
            if "rgb" in modalities:
                (directory / "rgb" / name).mkdir(parents=True)
                writers[name] = resources.enter_context(open_video(directory / "videos" / f"{name}.mp4", fps, width, height))
            if "depth" in modalities:
                (directory / "depth").mkdir(exist_ok=True)
                # Sampled depth can exceed RAM at stride=1. Stage the array on disk for the per-camera NPZ.
                spool = resources.enter_context(TemporaryFile(dir=directory))
                depths[name] = np.memmap(
                    spool, mode="w+", dtype=np.uint16 if sim else np.float32,
                    shape=(len(keyframes), height, width),
                )
        for index, obs in enumerate(observations):
            timestamp = timestamps[index]
            sampled = index in key_rows
            fields = modalities - {"model_point_cloud"} if sampled else modalities & {"rgb"}
            if sim:
                env.scene.update_render()
            for name, pixel_key in views.items():
                if sim:
                    data = env.camera.get_data(frozenset(fields | {"camera_intrinsic", "camera_extrinsic"}))
                else:
                    data = dexjoco_camera(env, name, obs["pixels"][pixel_key], fields)
                calibration[name]["intrinsics"].append(data["camera_intrinsic"].reshape(3, 3).tolist())
                calibration[name]["extrinsics"].append(data["camera_extrinsic"].reshape(3, 4).tolist())
                if name in writers:
                    rgb = data["rgb"]
                    if rgb.shape != (height, width, 3):
                        raise ValueError(f"{name} rendered RGB shape {rgb.shape}, expected {(height, width, 3)}")
                    writers[name].write_frame(rgb)
                    if sampled:
                        iio.imwrite(directory / "rgb" / name / f"{index:06d}.png", rgb)
                if sampled and name in depths:
                    depths[name][key_rows[index]] = data["depth"]
                if "point_cloud" in fields:
                    points = data["point_cloud"].cpu().numpy() if sim else data["point_cloud"]
                    save_points(directory / "point_cloud" / name, points, index, timestamp)
            if sampled and "model_point_cloud" in modalities:
                clouds = env.get_observation(("hand_pointcloud", "object_pointcloud"))
                for role in ("hand", "object"):
                    save_points(directory / "model_point_cloud" / role, clouds[f"{role}_pointcloud"], index, timestamp)

        for name, depth in depths.items():
            calib = calibration[name]
            np.savez_compressed(
                directory / "depth" / f"{name}.npz", depth=depth, frame_indices=keyframes, timestamps=timestamps[keyframes],
                intrinsics=np.asarray(calib["intrinsics"])[keyframes], extrinsics=np.asarray(calib["extrinsics"])[keyframes],
            )
    return {"frame_indices": list(range(last + 1)), "timestamps": timestamps.tolist(),
            "keyframe_indices": keyframes, "frame_count": last + 1, "calibration": calibration}


def replay_episode(
    eval_dir: str | Path, eval_seed: int, episode_index: int, *, width: int = 640, height: int = 480,
    cameras: Sequence[str] = ("all",), modalities: Sequence[str] = ("rgb", "depth", "point_cloud"),
    frame_stride: int = 10, fps: float | None = None, output_dir: str | Path | None = None,
) -> Path:
    directory = Path(eval_dir).expanduser().resolve()
    episode = select_episode(directory, eval_seed, episode_index)
    actions, meta = load_artifact(directory / episode["replay_artifact"])
    simulator = meta["simulator"]
    action_space = {"dexmani_sim": "joint", "dexjoco": "rotvec"}[simulator]
    check_match(meta, {"eval_seed": eval_seed, "episode_index": episode_index, "episode_seed": episode.get("episode_seed"),
                       "task_name": episode["task_name"], "steps": len(actions), "action_space": action_space})
    outcome = {k: meta[k] for k in ("success", "terminated", "truncated")}
    sim = simulator == "dexmani_sim"
    if sim:
        outcome["failed"] = meta["failed"]
    check_match(episode, {**outcome, "total_steps": len(actions)})
    if "failure_reason" in episode:
        outcome["failure_reason"] = episode["failure_reason"]

    views = camera_views(simulator, meta["task_name"])
    if list(cameras) != ["all"]:
        if set(cameras) - views.keys():
            raise ValueError(f"Available cameras for {meta['task_name']}: {list(views)}")
        views = {name: views[name] for name in cameras}
    if "model_point_cloud" in modalities and not sim:
        raise ValueError("model_point_cloud requires DexManiSim")
    if min(width, height, frame_stride) <= 0 or (fps is not None and not (0 < fps < np.inf)):
        raise ValueError("Resolution, frame stride and FPS must be positive")
    output = (Path(output_dir).expanduser().resolve() if output_dir else directory / "exports" /
              f"seed_{eval_seed}" / f"episode_{episode_index:03d}_{width}x{height}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Export directory must be empty: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        with replay_environment(meta, width, height) as (env, dt, obs, info):
            check_match(meta, {"dt": dt})
            if fps is None:
                fps = getattr(env, "metadata", {}).get("render_fps", 1 / dt)
            observations = replay_observations(env, obs, info, actions, episode, sim)
            frames = export_frames(staging, env, observations, len(actions), sim=sim, dt=dt, fps=fps,
                                   width=width, height=height, views=views, modalities=set(modalities), stride=frame_stride)
        write_json(staging / "metadata.json", {
            "eval_dir": str(directory), "replay_artifact": episode["replay_artifact"],
            **{k: meta[k] for k in ("simulator", "simulator_revision", "task_name", "eval_seed", "episode_index",
                                    "episode_seed", "action_space", "steps")},
            "width": width, "height": height, "cameras": list(views), "modalities": list(modalities),
            "fps": fps, "dt": dt, "frame_stride": frame_stride, "timestamp_unit": "s",
            "depth_unit": "mm" if sim else "m",
            "camera_intrinsic": "OpenCV K, integer pixel centers", "camera_extrinsic": "world to OpenCV camera [R|t], m",
            "point_cloud": {"frame": "world", "xyz_unit": "m", "rgb_range": [0, 1]}, **outcome, **frames,
        })
        staging.rename(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--eval-seed", required=True, type=int)
    parser.add_argument("--episode-index", required=True, type=int)
    parser.add_argument("--width", type=int, help="Render width (default: 640)")
    parser.add_argument("--height", type=int, help="Render height (default: 480)")
    parser.add_argument("--cameras", nargs="+", help="Camera names (default: all task views)")
    parser.add_argument("--modalities", nargs="+", choices=("rgb", "depth", "point_cloud", "model_point_cloud"),
                        help="Default: rgb depth point_cloud")
    parser.add_argument("--frame-stride", type=int, help="Keyframe interval in control steps (default: 10)")
    parser.add_argument("--fps", type=float, help="Override video playback rate")
    parser.add_argument("--output-dir", type=Path)
    print(replay_episode(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
