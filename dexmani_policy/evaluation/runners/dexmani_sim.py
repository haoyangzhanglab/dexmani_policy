"""Evaluate on disjoint DexManiSim scenes drawn from a fixed task pool."""

from __future__ import annotations

import random
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.evaluation import validate_seeds
from dexmani_policy.evaluation.runners.base import Episode, EpisodeRunner

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime


def initial_scene_state(env: Any) -> NDArray[Any]:
    """Compare robot joints and actual rigid poses *after* DexManiSim has settled."""
    objects = (
        env.manipulated_objects + env.goal_related_objects + env.additional_stability_objects + env.clutter_objects
    )
    poses = (entity.get_pose() for obj in objects for entity in env.object_entities(obj))
    return np.concatenate([env.robot.get_qpos(), *(pose.to_transformation_matrix()[:3].ravel() for pose in poses)])


class DexManiSimRunner(EpisodeRunner):
    """Draw scenes without replacement and exclude training and validation sources."""

    simulator = "dexmani_sim"
    outcome_fields = ("success", "failed")
    # Replay the joint controls applied after IK, including for end-effector policies.
    executed_action_key = "executed_joint_action"
    # Contact forces reset every step, so skipped frames need no tactile samples.
    physics_kwargs: ClassVar[dict[str, bool]] = {"collect_tactile": False}

    def __init__(self, policy: PolicyRuntime, *, blend_actions: bool = False, **kwargs: Any) -> None:
        super().__init__(policy, **kwargs)
        if blend_actions:
            raise ValueError("--blend-actions requires DexJoCo")
        info = policy.info
        control_mode, width = {"joint": ("joint", 19), "eef": ("ee", 21)}[info.action_mode]
        if info.control_action_dim != width:
            raise ValueError(f"DexManiSim {control_mode} expects {width} actions, got {info.control_action_dim}")

        self.env_kwargs.setdefault("render_mode", "rgb_array")
        self.env_kwargs["control_mode"] = control_mode
        if "rgb" in info.observation_fields:
            height, width = policy.observation_shapes["rgb"][:2]
            self.env_kwargs.setdefault("camera_height", height)
            self.env_kwargs.setdefault("camera_width", width)

    @staticmethod
    def video_fps(env: Any) -> float:
        return 1 / env.dt

    def episode_plan(self, eval_seeds: Sequence[int], episodes_per_seed: int) -> dict[int, list[int]]:
        """Draw disjoint groups from a single finite pool, in the requested order."""
        from dexmani_sim import DATA_DIR

        path = DATA_DIR / "eval_seeds" / f"{self.policy.info.task_name}.txt"
        pool = sorted(map(int, path.read_text().split()))
        validate_seeds(pool, "Episode seed pool")
        count = len(eval_seeds) * episodes_per_seed
        if count > len(pool):
            raise ValueError(f"Requested {count} distinct scenes from a pool of {len(pool)}")
        cfg = self.policy.config
        excluded = {episode[0] for episode in cfg["training_windows"]["episodes"]}
        excluded.update(cfg["validation_ids"])
        groups = {}
        for seed in eval_seeds:
            random.Random(seed).shuffle(pool)
            groups[seed] = pool[:episodes_per_seed]
            # Filtering the pool per policy would silently break paired comparisons.
            if overlap := excluded.intersection(groups[seed]):
                raise ValueError(f"DexManiSim evaluation includes training or held-out scenes: {sorted(overlap)}")
            del pool[:episodes_per_seed]
        return groups

    def episodes(self, _: int, episode_seeds: Sequence[int]) -> Generator[Episode, None, None]:
        from dexmani_sim import resolve_env_class
        from dexmani_sim.envs.lifecycle import open_env

        info = self.policy.info
        env_class = resolve_env_class(info.task_name)
        env_kwargs = {**self.env_kwargs, "record_video": self.video, "observation_keys": info.observation_fields}
        for episode_seed in episode_seeds:
            # PhysX settling can depend on the previous rollout even when reset succeeds.
            with open_env(env_class, **env_kwargs) as env:
                validate_control_dt(env.dt, info.control_dt_s)
                observation, _ = env.reset(seed=episode_seed)
                state = None
                if self.save_replay:
                    state = {"scene_info": env.scene_info, "initial_state": initial_scene_state(env)}
                yield episode_seed, env, observation, state


@dataclass
class DexManiSimReplay:
    """Render actual joint commands in the recorded, settled scene."""

    env: Any
    dt: float
    views: ClassVar[tuple[str, ...]] = ("single_view_camera",)
    action_space = "joint"
    depth_unit = "mm"
    depth_dtype = np.uint16

    @property
    def action_dim(self) -> int:
        return self.env.robot.dof

    @property
    def fps(self) -> float:
        return DexManiSimRunner.video_fps(self.env)

    def step(self, action: NDArray[Any]) -> tuple[bool, bool, dict[str, Any]]:
        _, _, terminated, truncated, info = self.env.step_physics(action, **DexManiSimRunner.physics_kwargs)
        return terminated, truncated, info

    def outcome(self, info: dict[str, Any]) -> dict[str, Any]:
        return {"success": bool(info["success"]), "failed": bool(info["failed"]), "total_steps": self.env.action_cnt}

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
        cls, task: str, state: dict[str, Any], *, episode_seed: int, width: int, height: int, model_point_cloud: bool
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
        with open_env(resolve_env_class(task), **kwargs) as env:
            env.reset(seed=episode_seed, options={"scene_info": scene})
            if not np.allclose(initial_scene_state(env), state["initial_state"], rtol=0, atol=1e-6):
                raise ValueError(f"DexManiSim replay start differs from evaluation for scene {episode_seed}")
            yield cls(env, env.dt)
