"""Reset a settled DexManiSim scene and replay its executed joint controls."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.evaluation.runners.dexmani_sim import DexManiSimRunner, initial_scene_state


@dataclass
class DexManiSimReplay:
    """Render actual joint commands in the recorded, settled scene."""

    env: Any
    dt: float
    seed_key = "episode_seed"
    action_space = "joint"
    depth_unit = "mm"
    depth_dtype = np.uint16

    @staticmethod
    def views(task: str) -> tuple[str, ...]:
        return ("single_view_camera",)

    @property
    def action_dim(self) -> int:
        return self.env.robot.dof

    @property
    def fps(self) -> float:
        return 1 / self.dt

    def step(self, action: NDArray[Any]) -> tuple[bool, bool, dict[str, Any]]:
        _, _, terminated, truncated, info = self.env.step_physics(action, **DexManiSimRunner.physics_kwargs)
        return terminated, truncated, info

    def outcome(self, info: dict[str, Any]) -> dict[str, Any]:
        return DexManiSimRunner.outcome(self.env, info) | {"total_steps": self.env.action_cnt}

    @property
    def depth_limits(self) -> dict[str, float]:
        camera = self.env.camera.camera
        return {"near_m": camera.near, "far_m": camera.far}

    def read_model_clouds(self) -> dict[str, NDArray[Any]]:
        """Read hand and object geometry independently of the rendered depth image."""
        clouds = self.env.get_observation(("hand_pointcloud", "object_pointcloud"))
        return {"hand": clouds["hand_pointcloud"], "object": clouds["object_pointcloud"]}

    def read_camera(self, _: str, fields: frozenset[str]) -> dict[str, NDArray[Any]]:
        env = self.env
        env.scene.update_render()
        data = env.camera.get_data(fields)
        if "depth" in fields:
            data["valid_mask"] = data["depth"] > 0
        if "point_cloud" in fields:
            data["point_cloud"] = data["point_cloud"].cpu().numpy()
        return data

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
    ) -> Iterator[DexManiSimReplay]:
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
            env.reset(seed=seed, options={"scene_info": scene})
            if not np.allclose(initial_scene_state(env), state["initial_state"], rtol=0, atol=1e-6):
                raise ValueError(f"DexManiSim replay start differs from evaluation for scene {seed}")
            yield cls(env, env.dt)
