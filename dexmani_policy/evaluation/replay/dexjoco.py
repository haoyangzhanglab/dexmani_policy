"""Restore DexJoCo reset streams and replay MuJoCo actions with calibrated cameras."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.evaluation.runners.dexjoco import RNG_NAMES, DexJoCoRunner


@dataclass
class DexJoCoReplay:
    """Replay wrist and finger controls with explicit MuJoCo camera rendering."""

    env: Any
    dt: float
    seed_key = "eval_seed"  # Episode seeds pair policy noise only.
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
        camera_data = {"camera_extrinsic": policy_env.camera_extrinsic(env.data, cam_id, origin=np.zeros(3))}
        if "camera_intrinsic" in fields or "point_cloud" in fields:
            camera_data["camera_intrinsic"] = policy_env.camera_intrinsic(
                env.render_height, env.render_width, env.model.cam_fovy[cam_id]
            )

        env.renderer.update_scene(env.data, camera=camera)
        if fields & {"rgb", "point_cloud"}:
            camera_data["rgb"] = env.renderer.render()

        if fields.isdisjoint({"depth", "point_cloud"}):
            return camera_data

        env.renderer.enable_depth_rendering()
        try:
            depth = env.renderer.render()
        finally:
            env.renderer.disable_depth_rendering()

        far_m = self.depth_limits["far_m"]
        camera_data["depth"] = depth
        camera_data["valid_mask"] = policy_env.valid_depth(depth, far_m)

        if "point_cloud" in fields:
            num_valid_points = np.count_nonzero(camera_data["valid_mask"])
            camera_data["point_cloud"] = (
                policy_env.depth_to_point_cloud(
                    camera_data["rgb"],
                    depth,
                    intrinsic=camera_data["camera_intrinsic"],
                    position=env.data.cam_xpos[cam_id],
                    rotation=env.data.cam_xmat[cam_id].reshape(3, 3),
                    far=far_m,
                    num_points=num_valid_points,
                )
                if num_valid_points
                else np.empty((0, 6), dtype=np.float32)
            )

        return camera_data

    @classmethod
    @contextmanager
    def open(
        cls,
        protocol: dict[str, Any],
        state: dict[str, Any],
        *,
        seed: int,
        width: int,
        height: int,
        model_point_cloud: bool,
    ) -> Iterator[DexJoCoReplay]:
        if model_point_cloud:
            raise ValueError("DexJoCo does not provide model point clouds")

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
                seed=seed,
                render_width=width,
                render_height=height,
                offsamples=options["offsamples"],
                randomize=options["randomize"],
                randomize_dynamics=options["randomize_dynamics"],
            )
        ) as env:
            for name in RNG_NAMES:
                getattr(env, name).set_state(tuple(state["rng_before_reset"][name]))
            env.reset(options={"initial_state": state["initial_state"]})

            size = env.model.vis.global_
            size.offwidth, size.offheight = max(size.offwidth, width), max(size.offheight, height)
            env.renderer = mujoco.Renderer(env.model, height=height, width=width)
            yield cls(env, CONTROL_TIMESTEP)
