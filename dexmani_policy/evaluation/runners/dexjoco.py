"""DexJoCo reset sequences and optional blending of overlapping wrist plans."""

from __future__ import annotations

from collections.abc import Generator, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.common.observations import dexjoco_observation_processing
from dexmani_policy.evaluation.runners.base import Episode, EpisodeRunner

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime


DEXJOCO_RNG_NAMES = ("reset_rng", "dynamics_rng", "visual_rng")


def blend_action_overlap(previous: NDArray[np.float32], current: NDArray[np.float32]) -> None:
    """Blend time-aligned physical actions into the new plan, preserving both endpoints."""
    from scipy.spatial.transform import Rotation

    current[0] = previous[0]
    if len(current) == 2:
        return
    weight = np.linspace(0, 1, len(current))[1:-1, None]
    old, new = previous[1:-1], current[1:-1]
    blended = (1 - weight) * old + weight * new
    # Each arm stores [xyz, rotvec, 16 fingers]. Follow the shortest rotation across ±pi.
    for start in range(3, current.shape[1], 22):
        rot = slice(start, start + 3)
        origin = Rotation.from_rotvec(old[:, rot])
        delta = (origin.inv() * Rotation.from_rotvec(new[:, rot])).as_rotvec()
        blended[:, rot] = (origin * Rotation.from_rotvec(weight * delta)).as_rotvec()
    current[1:-1] = blended


class DexJoCoRunner(EpisodeRunner):
    """Pair policy seeds while drawing layouts from successive resets of one environment."""

    simulator = "dexjoco"

    def __init__(self, policy: PolicyRuntime, *, blend_actions: bool = False, **kwargs: Any) -> None:
        super().__init__(policy, **kwargs)
        info = policy.info
        if info.action_mode != "eef_rotvec":
            raise ValueError("DexJoCo requires action_rotvec")
        self.protocol_options["blend_actions"] = blend_actions
        if blend_actions:
            if info.future_steps - info.n_action_steps < 2:
                raise ValueError("--blend-actions requires at least two overlapping actions")
            self.action_blender = blend_action_overlap

        # DexJoCo rand_obj samples the layout at reset with visual and dynamics randomization off.
        self.env_kwargs.update(randomize=False, randomize_dynamics=False)
        assert info.data_processing is not None
        if "rgb" in info.data_processing:
            rgb = info.data_processing["rgb"]
            height, width = rgb["size"]
            self.env_kwargs.update(rgb_key=rgb["camera"], render_height=height, render_width=width)
        if "point_cloud" in info.data_processing:
            cloud = info.data_processing["point_cloud"]
            self.env_kwargs.update(num_points=cloud["num_points"], workspace=cloud["frame"] == "base")

    @staticmethod
    def video_fps(env: Any) -> float:
        return env.metadata["render_fps"]

    @staticmethod
    def episode_plan(eval_seeds: Sequence[int], episodes_per_seed: int) -> dict[int, list[int]]:
        # These seeds pair policy noise only. Layouts come from successive resets of one environment per group.
        return {
            seed: [np.random.SeedSequence([seed, i]).generate_state(1).item() for i in range(episodes_per_seed)]
            for seed in eval_seeds
        }

    def episodes(self, eval_seed: int, episode_seeds: Sequence[int]) -> Generator[Episode, None, None]:
        from dexjoco.policy_env import DexJoCoEnv

        info = self.policy.info
        env_kwargs = {
            **self.env_kwargs,
            "sensor_modalities": info.observation_fields,
            "action_format": "rotvec",
            "seed": eval_seed,
            "record_video": self.video,
            "device": self.policy.generator.device,
        }
        if "point_cloud" in info.observation_fields:
            env_kwargs["pc_dim"] = self.policy.observation_shapes["point_cloud"][-1]
        with closing(DexJoCoEnv(info.task_name, **env_kwargs)) as env:
            validate_control_dt(env.dt, info.control_dt_s)
            action_shape = (info.control_action_dim,)
            if env.action_space.shape != action_shape:
                raise ValueError(f"DexJoCo expects action shape {env.action_space.shape}, got {action_shape}")
            processing = dexjoco_observation_processing(env.data_processing, info.observation_fields)
            if processing != info.data_processing:
                raise ValueError("DexJoCo observation preprocessing differs from the training demonstrations")

            for episode_seed in episode_seeds:
                state = None
                if self.save_replay:
                    rng = {name: getattr(env.unwrapped, name).get_state() for name in DEXJOCO_RNG_NAMES}
                    state = {"rng_before_reset": rng}
                observation, reset_info = env.reset()
                if state is not None:
                    state["initial_state"] = reset_info["initial_state"]
                yield episode_seed, env, observation, state


@dataclass
class DexJoCoReplay:
    """Replay wrist and finger controls with explicit MuJoCo camera rendering."""

    env: Any
    dt: float
    read_model_clouds = None
    action_space = "rotvec"
    depth_unit = "m"
    depth_dtype = np.float32

    @staticmethod
    def views(task: str) -> tuple[str, ...]:
        if task.startswith("bimanual_"):
            return ("back", "handcam_rgb_left", "handcam_rgb_right")
        return ("front", "left", "right", "handcam_rgb")

    @property
    def action_dim(self) -> int:
        return self.env.action_space.shape[0]

    @property
    def fps(self) -> float:
        return DexJoCoRunner.video_fps(self.env)

    def step(self, action: NDArray[Any]) -> tuple[bool, bool, dict[str, Any]]:
        _, _, terminated, truncated, info = self.env.step(action)
        return terminated, truncated, info

    def outcome(self, info: dict[str, Any]) -> dict[str, Any]:
        return {"success": bool(info["is_success"]), "total_steps": self.env.state_machine.step_count}

    @cached_property
    def depth_limits(self) -> dict[str, float]:
        clipping = self.env.model.vis.map
        extent = self.env.model.stat.extent
        return {"near_m": clipping.znear * extent, "far_m": clipping.zfar * extent}

    def read_camera(self, camera: str, fields: frozenset[str]) -> dict[str, NDArray[Any]]:
        from dexjoco import policy_env

        env = self.env
        cam_id = env.model.camera(camera).id
        data = {"camera_extrinsic": policy_env.camera_extrinsic(env.data, cam_id, origin=np.zeros(3))}
        if "camera_intrinsic" in fields or "point_cloud" in fields:
            data["camera_intrinsic"] = policy_env.camera_intrinsic(
                env.render_height, env.render_width, env.model.cam_fovy[cam_id]
            )
        env.renderer.update_scene(env.data, camera=camera)
        if fields & {"rgb", "point_cloud"}:
            data["rgb"] = env.renderer.render()
        if fields.isdisjoint({"depth", "point_cloud"}):
            return data

        env.renderer.enable_depth_rendering()
        try:
            depth = env.renderer.render()
        finally:
            env.renderer.disable_depth_rendering()
        far = self.depth_limits["far_m"]
        data["depth"] = depth
        data["valid_mask"] = policy_env.valid_depth(depth, far)
        if "point_cloud" in fields:
            n = np.count_nonzero(data["valid_mask"])
            data["point_cloud"] = (
                policy_env.depth_to_point_cloud(
                    data["rgb"],
                    depth,
                    intrinsic=data["camera_intrinsic"],
                    position=env.data.cam_xpos[cam_id],
                    rotation=env.data.cam_xmat[cam_id].reshape(3, 3),
                    far=far,
                    num_points=n,
                )
                if n
                else np.empty((0, 6), dtype=np.float32)
            )
        return data

    @classmethod
    @contextmanager
    def open(
        cls, protocol: dict[str, Any], state: dict[str, Any], *, eval_seed: int, width: int, height: int
    ) -> Iterator[DexJoCoReplay]:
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
            yield cls(env, CONTROL_TIMESTEP)
