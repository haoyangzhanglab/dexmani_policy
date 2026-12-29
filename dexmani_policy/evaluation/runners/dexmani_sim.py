"""Evaluate on disjoint DexManiSim scenes drawn from a fixed task pool."""

from __future__ import annotations

import random
from collections.abc import Generator, Sequence
from itertools import chain
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.evaluation import validate_seeds
from dexmani_policy.evaluation.runners.base import Episode, EpisodeRunner

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime


def initial_scene_state(env: Any) -> NDArray[Any]:
    """Record joints and rigid poses after PhysX settling for replay."""
    objects = (
        env.manipulated_objects + env.goal_related_objects + env.additional_stability_objects + env.clutter_objects
    )
    poses = (entity.get_pose() for obj in objects for entity in env.object_entities(obj))
    return np.concatenate([env.robot.get_qpos(), *(pose.to_transformation_matrix()[:3].ravel() for pose in poses)])


class DexManiSimRunner(EpisodeRunner):
    """Sample scenes without replacement across all evaluation seeds."""

    simulator = "dexmani_sim"
    # Replay the joint controls applied after IK, including for end-effector policies.
    executed_action_key = "executed_joint_action"
    physics_kwargs: ClassVar[dict[str, bool]] = {"collect_tactile": False}

    def __init__(self, policy: PolicyRuntime, **kwargs: Any) -> None:
        super().__init__(policy, **kwargs)
        info = policy.info
        self.env_kwargs.setdefault("render_mode", "rgb_array")
        self.env_kwargs["control_mode"] = {"joint": "joint", "eef": "ee"}[info.action_mode]

        if "point_cloud" in info.observation_fields:
            self.env_kwargs["pc_dim"] = policy.observation_shapes["point_cloud"][-1]
        if "rgb" in info.observation_fields:
            height, width = policy.observation_shapes["rgb"][:2]
            self.env_kwargs.setdefault("camera_height", height)
            self.env_kwargs.setdefault("camera_width", width)

    def episode_plan(self, eval_seeds: Sequence[int], episodes_per_seed: int) -> dict[int, list[int]]:
        """Draw disjoint groups from a single finite pool, in the requested order."""
        from dexmani_sim import DATA_DIR

        pool_path = DATA_DIR / "eval_seeds" / f"{self.policy.info.task_name}.txt"
        scene_pool = sorted(map(int, pool_path.read_text().split()))
        validate_seeds(scene_pool, "Episode seed pool")

        requested_scenes = len(eval_seeds) * episodes_per_seed
        if requested_scenes > len(scene_pool):
            raise ValueError(f"Requested {requested_scenes} distinct scenes from a pool of {len(scene_pool)}")

        # Each seed shuffles only the remaining scenes, so evaluation seed order matters.
        groups = {}
        for eval_seed in eval_seeds:
            random.Random(eval_seed).shuffle(scene_pool)
            groups[eval_seed] = scene_pool[:episodes_per_seed]
            del scene_pool[:episodes_per_seed]

        self.check_scene_seeds(chain.from_iterable(groups.values()))
        return groups

    @staticmethod
    def outcome(env: Any, info: dict[str, Any]) -> dict[str, Any]:
        return {"success": bool(info["success"]), "failed": bool(info["failed"])}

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
