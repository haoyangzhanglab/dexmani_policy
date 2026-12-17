"""Run a policy against the shared DexManiSim and DexJoCo step interface."""

from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dexmani_policy.common.actions import validate_action_steps
from dexmani_policy.common.runtime import set_seed
from dexmani_policy.evaluation import recording

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime


class EpisodeRunner:
    simulator: str
    supported_action_keys: tuple[str, ...]
    action_blender: Callable[[np.ndarray, np.ndarray], None] | None = None

    def __init__(
        self, policy: "PolicyRuntime", *, action_steps: int | None,
        env_kwargs: dict[str, Any] | None = None, skip_intermediate_observations: bool = False,
    ):
        self.policy = policy
        self.env_kwargs = env_kwargs or {}
        info = policy.info
        self.action_steps = info.n_action_steps
        if action_steps is not None:
            self.action_steps = validate_action_steps(action_steps, info.future_steps)
        self.skip_intermediate_observations = skip_intermediate_observations
        self.history_start = max(0, self.action_steps - info.n_obs_steps)
        self.physics_kwargs: dict[str, bool] = {}

    def rollout(self, env, initial_observation, episode_seed: int, actions: list[np.ndarray] | None):
        policy_info = self.policy.info
        n_obs_steps = policy_info.n_obs_steps
        # Pad once at reset. Environments may overwrite their arrays on the next step.
        history = {
            name: np.repeat(initial_observation[name][None], n_obs_steps, axis=0)
            for name in policy_info.observation_fields
        }
        self.policy.reset_episode(seed=episode_seed)

        task_done_step = None
        sim = self.simulator == "dexmani_sim"
        track_ik = sim and policy_info.action_mode == "eef"
        ik_failures = 0
        remaining = None
        while True:
            plan = self.policy.predict(history)
            if self.action_blender is not None:
                if remaining is not None:
                    self.action_blender(remaining, plan[:len(remaining)])
                remaining = plan[self.action_steps:]
            # Short plans retain the tail of the previous history. Longer ones replace it entirely.
            if self.action_steps < n_obs_steps:
                for frames in history.values():
                    frames[:-self.action_steps] = frames[self.action_steps:]
            for index, action in enumerate(plan[:self.action_steps]):
                keep_frame = index >= self.history_start
                if self.skip_intermediate_observations and not keep_frame:
                    _, _, done, truncated, info = env.step_physics(action, **self.physics_kwargs)
                else:
                    obs, _, done, truncated, info = env.step(action)
                    # Video may need all frames. Only the last n_obs_steps enter the next plan.
                    if keep_frame and not (done or truncated):
                        for name, frames in history.items():
                            frame = obs[name]
                            if frame.shape != frames.shape[1:]:
                                raise ValueError(f"{name} changed shape from {frames.shape[1:]} to {frame.shape}")
                            np.copyto(frames[index - self.action_steps], frame, casting="no")
                if actions is not None:
                    actions.append(info["executed_joint_action"] if sim else action.copy())
                if track_ik:
                    # A failed solve holds the previous joint target, including on physics-only steps.
                    ik_failures += int(info["ik_failed"])
                if info["success_condition"] and task_done_step is None:
                    task_done_step = env.action_cnt

                if done or truncated:
                    result = {
                        "steps": task_done_step, "total_steps": env.action_cnt, "success": bool(info["success"]),
                        "terminated": bool(done), "truncated": bool(truncated),
                    }
                    if sim:
                        result["failed"] = bool(info["failed"])
                    if track_ik:
                        result["ik_failures"] = ik_failures
                    return result

    def episodes(self, eval_seed, episode_seeds, /, *, video, save_replay):
        """Yield each seed, its environment, initial observation and optional replay state."""
        raise NotImplementedError

    def run(self, *, eval_dir: Path, eval_seed: int, episode_seeds, video=False, save_replay=False):
        """Each simulator owns reset and teardown. Both use the same rollout and recording loop."""
        set_seed(eval_seed)
        with closing(self.episodes(eval_seed, episode_seeds, video=video, save_replay=save_replay)) as episodes:
            for index, (episode_seed, env, observation, state) in enumerate(episodes):
                actions: list[np.ndarray] | None = [] if save_replay else None
                result = {
                    "episode_index": index, "episode_seed": episode_seed,
                    **self.rollout(env, observation, episode_seed, actions),
                }
                if video:
                    path = Path("videos") / f"seed_{eval_seed}" / f"episode_{index}.mp4"
                    fps = 1 / env.dt if self.simulator == "dexmani_sim" else env.metadata["render_fps"]
                    recording.save_episode_video(env.get_video(), fps, eval_dir / path)
                    result["video"] = path.as_posix()
                if actions is not None:
                    path = Path("replay") / f"seed_{eval_seed}" / f"episode_{index:03d}.npz"
                    recording.save_replay(eval_dir / path, np.stack(actions), state)
                    result["replay_artifact"] = path.as_posix()
                yield result
