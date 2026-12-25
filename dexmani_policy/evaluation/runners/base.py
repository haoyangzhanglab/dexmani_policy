"""Run a policy against the shared DexManiSim and DexJoCo step interface."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.runtime import set_seed
from dexmani_policy.evaluation import recording

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime

Episode = tuple[int, Any, dict[str, NDArray[Any]], dict[str, Any] | None]


class EpisodeRunner:
    """Plan simulator trials and execute action chunks against a shared history buffer."""

    simulator: str
    action_blender: Callable[[NDArray[np.float32], NDArray[np.float32]], None] | None = None

    def __init__(
        self,
        policy: PolicyRuntime,
        *,
        env_kwargs: dict[str, Any] | None = None,
        video: bool = False,
        save_replay: bool = False,
        skip_intermediate_observations: bool = False,
    ) -> None:
        self.policy = policy
        self.env_kwargs = dict(env_kwargs or {})
        self.video = video
        self.save_replay = save_replay
        self.skip_intermediate_observations = skip_intermediate_observations

    def episode_plan(self, eval_seeds: Sequence[int], episodes_per_seed: int) -> dict[int, list[int]]:
        """Map evaluation seeds to ordered episode seeds."""
        raise NotImplementedError

    def episodes(self, eval_seed: int, episode_seeds: Sequence[int]) -> Generator[Episode, None, None]:
        """Yield seed, live environment, initial observations and optional replay state."""
        raise NotImplementedError

    def rollout(
        self,
        env: Any,
        initial_observation: dict[str, NDArray[Any]],
        episode_seed: int,
        actions: list[NDArray[Any]] | None,
    ) -> dict[str, Any]:
        policy_info = self.policy.info
        n_obs_steps, action_steps = policy_info.n_obs_steps, policy_info.n_action_steps
        history_start = action_steps - n_obs_steps
        # Pad once at reset. Environments may overwrite their arrays on the next step.
        history = {
            name: np.repeat(initial_observation[name][None], n_obs_steps, axis=0)
            for name in policy_info.observation_fields
        }
        self.policy.reset_episode(seed=episode_seed)

        task_done_step = None
        sim = self.simulator == "dexmani_sim"
        # DexManiSim resets contact forces every step, so skipped frames need no tactile samples.
        physics_kwargs = {"collect_tactile": False} if sim else {}
        remaining = None
        while True:
            plan = self.policy.predict(history)
            if self.action_blender is not None:
                if remaining is not None:
                    self.action_blender(remaining, plan[: len(remaining)])
                remaining = plan[action_steps:]
            # Short plans retain the tail of the previous history. Longer ones replace it entirely.
            if action_steps < n_obs_steps:
                for frames in history.values():
                    frames[:-action_steps] = frames[action_steps:]
            for index, action in enumerate(plan[:action_steps]):
                keep_frame = index >= history_start
                if self.skip_intermediate_observations and not keep_frame:
                    _, _, done, truncated, info = env.step_physics(action, **physics_kwargs)
                else:
                    obs, _, done, truncated, info = env.step(action)
                    # Video may need all frames. Only the last n_obs_steps enter the next plan.
                    if keep_frame and not (done or truncated):
                        for name, frames in history.items():
                            frame = obs[name]
                            if frame.shape != frames.shape[1:]:
                                raise ValueError(f"{name} changed shape from {frames.shape[1:]} to {frame.shape}")
                            np.copyto(frames[index - action_steps], frame, casting="no")
                if actions is not None:
                    actions.append(info["executed_joint_action"] if sim else action.copy())
                if info["success_condition"] and task_done_step is None:
                    task_done_step = env.action_cnt

                if done or truncated:
                    result = {
                        "steps": task_done_step,
                        "total_steps": env.action_cnt,
                        "success": bool(info["success"]),
                        "terminated": bool(done),
                        "truncated": bool(truncated),
                    }
                    if sim:
                        result["failed"] = bool(info["failed"])
                    return result

    def run(self, eval_dir: Path, eval_seed: int, episode_seeds: Sequence[int]) -> Iterator[dict[str, Any]]:
        """Each simulator owns reset and teardown. Both use the same rollout and recording loop."""
        set_seed(eval_seed)
        with closing(self.episodes(eval_seed, episode_seeds)) as episodes:
            for index, (episode_seed, env, observation, state) in enumerate(episodes):
                actions: list[NDArray[Any]] | None = [] if self.save_replay else None
                result = {
                    "episode_index": index,
                    "episode_seed": episode_seed,
                    **self.rollout(env, observation, episode_seed, actions),
                }
                if self.video:
                    path = Path("videos") / f"seed_{eval_seed}" / f"episode_{index}.mp4"
                    fps = 1 / env.dt if self.simulator == "dexmani_sim" else env.metadata["render_fps"]
                    recording.save_episode_video(env.get_video(), fps, eval_dir / path)
                    result["video"] = path.as_posix()
                if actions is not None:
                    assert state is not None
                    path = Path("replay") / f"seed_{eval_seed}" / f"episode_{index:03d}.npz"
                    recording.save_replay(eval_dir / path, np.stack(actions), state)
                    result["replay_artifact"] = path.as_posix()
                yield result
