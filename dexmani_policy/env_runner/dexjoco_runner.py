from collections.abc import Generator
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

from dexmani_policy.common.config import dexjoco_observation_processing
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.env_runner.sim_runner import EpisodeRunner
from dexmani_policy.evaluation.artifact import DEXJOCO_RNG_NAMES


def blend_action_overlap(previous: np.ndarray, current: np.ndarray) -> None:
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
    simulator = "dexjoco"

    def __init__(self, *args, data_processing, env_kwargs=None, env_rebuild_interval=0, blend_actions=False, **kwargs):
        # DexJoCo rand_obj samples the layout at reset with visual and dynamics randomization off.
        env_kwargs = {**(env_kwargs or {}), "randomize": False, "randomize_dynamics": False}
        if "rgb" in data_processing:
            rgb = data_processing["rgb"]
            height, width = rgb["size"]
            env_kwargs.update(rgb_key=rgb["camera"], render_height=height, render_width=width)
        if "point_cloud" in data_processing:
            cloud = data_processing["point_cloud"]
            env_kwargs.update(num_points=cloud["num_points"], workspace=cloud["frame"] == "base")
        super().__init__(
            *args, env_kwargs=env_kwargs, action_blender=blend_action_overlap if blend_actions else None, **kwargs,
        )
        if blend_actions and self.agent.action_dim not in (22, 44):
            raise ValueError("DexJoCo action blending requires 22 or 44 physical action dimensions")
        if blend_actions and self.agent.future_steps - self.action_steps < 2:
            raise ValueError("--blend-actions requires at least two overlapping actions")
        if env_rebuild_interval != 0:
            raise ValueError("DexJoCo uses one environment per eval_seed and requires env_rebuild_interval=0")
        self.data_processing = data_processing

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int,
            video: bool = False, save_replay: bool = False) -> Generator[dict[str, Any], None, None]:
        from dexjoco.policy_env import DexJoCoEnv

        set_seed(eval_seed)
        env_kwargs = {
            **self.env_kwargs, "sensor_modalities": tuple(self.observation_dims),
            "action_format": "rotvec", "seed": eval_seed, "record_video": video,
            "pc_dim": self.observation_dims.get("point_cloud", 6), "device": next(self.agent.parameters()).device,
        }
        with closing(DexJoCoEnv(self.task_name, **env_kwargs)) as env:
            self.validate_env(env)
            for index in range(episodes_per_seed):
                replay_state = None
                if save_replay:
                    replay_state = {"rng_before_reset": {
                        name: getattr(env.unwrapped, name).get_state() for name in DEXJOCO_RNG_NAMES
                    }}
                observation, reset_info = env.reset()
                if replay_state is not None:
                    replay_state["initial_state"] = reset_info["initial_state"]
                # Pair policy noise across runs without reseeding the environment.
                episode_seed = np.random.SeedSequence([eval_seed, index]).generate_state(1).item()
                yield self.episode_result(
                    env, observation, eval_seed=eval_seed, index=index, video=video, eval_dir=eval_dir,
                    replay_state=replay_state, episode_seed=episode_seed,
                )

    def validate_env(self, env):
        processing = dexjoco_observation_processing(env.data_processing, self.observation_dims)
        if processing != self.data_processing:
            raise ValueError(f"DexJoCo observation mismatch: checkpoint={self.data_processing}, environment={processing}")
        super().validate_env(env)
