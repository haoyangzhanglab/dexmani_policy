"""Run a policy against the shared DexManiSim and DexJoCo step interface."""

from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from dexmani_policy.common.config import positive_int
from dexmani_policy.deployment import PolicyRuntime
from dexmani_policy.evaluation.artifact import save_artifact, save_episode_video


class EpisodeRunner:
    simulator: str
    action_blender: Callable[[np.ndarray, np.ndarray], None] | None = None

    def __init__(
        self,
        policy: PolicyRuntime,
        *,
        action_steps: int | None,
        env_kwargs: dict[str, Any] | None = None,
        skip_intermediate_observations: bool = False,
    ):
        self.policy = policy
        self.env_kwargs = env_kwargs or {}
        if action_steps is None:
            action_steps = policy.info.n_action_steps
        elif positive_int(action_steps, "action_steps") > policy.info.future_steps:
            raise ValueError(f"action_steps must not exceed future_steps ({policy.info.future_steps})")
        self.action_steps = action_steps
        self.skip_intermediate_observations = skip_intermediate_observations
        self.history_start = max(0, action_steps - policy.info.n_obs_steps)
        self.physics_kwargs: dict[str, bool] = {}

    def rollout(self, env, initial_observation, episode_seed: int, actions: list[np.ndarray] | None):
        n_obs_steps = self.policy.info.n_obs_steps
        # Pad once at reset. Environments may overwrite their arrays on the next step.
        history = {
            name: deque([initial_observation[name].copy()] * n_obs_steps, maxlen=n_obs_steps)
            for name in self.policy.info.observation_fields
        }
        self.policy.reset_episode(seed=episode_seed)

        task_done_step = None
        remaining = None
        while True:
            plan = self.policy.predict(history)
            if self.action_blender is not None:
                if remaining is not None:
                    self.action_blender(remaining, plan[:len(remaining)])
                remaining = plan[self.action_steps:]
            for index, action in enumerate(plan[:self.action_steps]):
                keep_frame = index >= self.history_start
                if self.skip_intermediate_observations and not keep_frame:
                    _, _, done, truncated, info = env.step_physics(action, **self.physics_kwargs)
                else:
                    obs, _, done, truncated, info = env.step(action)
                    # Video may need all frames. Only the last n_obs_steps enter the next plan.
                    if keep_frame and not (done or truncated):
                        for name, frames in history.items():
                            frames.append(obs[name].copy())
                if actions is not None:
                    actions.append(info["executed_joint_action"] if self.simulator == "dexmani_sim" else action.copy())
                if info["success_condition"] and task_done_step is None:
                    task_done_step = env.action_cnt

                if done or truncated:
                    return task_done_step, info, bool(done), bool(truncated)

    def run_episode(
        self, env, observation, *, eval_dir: Path, eval_seed: int, index: int, video: bool,
        replay_state: dict | None, episode_seed: int,
    ) -> dict[str, Any]:
        actions: list[np.ndarray] = []
        steps, info, terminated, truncated = self.rollout(
            env, observation, episode_seed, actions if replay_state is not None else None,
        )
        result: dict[str, Any] = {
            "episode_index": index, "episode_seed": episode_seed, "steps": steps, "total_steps": env.action_cnt,
            "success": bool(info["success"]), "terminated": terminated, "truncated": truncated,
        }
        if self.simulator == "dexmani_sim":
            result["failed"] = bool(info["failed"])
        else:
            diagnostics = {k: v for k, v in info.items() if k not in {"success", "success_condition", "is_success"}}
            if diagnostics:
                result["task_info"] = diagnostics
        if video:
            path = Path("videos") / f"seed_{eval_seed}" / f"episode_{index}.mp4"
            fps = 1 / env.dt if self.simulator == "dexmani_sim" else env.metadata["render_fps"]
            save_episode_video(env.get_video(), fps, eval_dir / path)
            result["video"] = path.as_posix()
        if replay_state is not None:
            path = Path("replay") / f"seed_{eval_seed}" / f"episode_{index:03d}.npz"
            save_artifact(eval_dir / path, np.stack(actions), replay_state)
            result["replay_artifact"] = path.as_posix()
        return result
