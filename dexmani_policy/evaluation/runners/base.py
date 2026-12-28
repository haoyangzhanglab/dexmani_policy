"""Execute closed-loop policy chunks and record episodes across simulators."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.evaluation import recording

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime

Episode = tuple[int, Any, dict[str, NDArray[Any]], dict[str, Any] | None]


class EpisodeRunner:
    """Plan simulator trials and execute action chunks against a shared history buffer."""

    simulator: str
    physics_kwargs: ClassVar[dict[str, bool]] = {}
    executed_action_key: str | None = None
    action_blender: Callable[[NDArray[np.float32], NDArray[np.float32]], None] | None = None

    def __init__(
        self,
        policy: PolicyRuntime,
        *,
        env_kwargs: dict[str, Any],
        video: bool = False,
        save_replay: bool = False,
        skip_intermediate_observations: bool | None = None,
    ) -> None:
        self.policy = policy
        self.protocol_options: dict[str, Any] = {}
        self.env_kwargs = env_kwargs.copy()
        self.video = video
        self.save_replay = save_replay
        if video and skip_intermediate_observations:
            raise ValueError("--skip-intermediate-observations requires video=False")
        self.skip_intermediate_observations = (
            not video if skip_intermediate_observations is None else skip_intermediate_observations
        )

    def episode_plan(self, eval_seeds: Sequence[int], episodes_per_seed: int) -> dict[int, list[int]]:
        """Pair policy noise by evaluation seed and position in the group."""
        return {
            eval_seed: [
                np.random.SeedSequence([eval_seed, episode_index]).generate_state(1).item()
                for episode_index in range(episodes_per_seed)
            ]
            for eval_seed in eval_seeds
        }

    def check_scene_seeds(self, seeds: Iterable[int]) -> None:
        """Reject training scenes without resampling a different plan for each policy."""
        cfg = self.policy.config
        excluded = {row[0] for row in cfg["training_windows"]["episodes"]} | set(cfg["validation_ids"])
        if overlap := excluded.intersection(seeds):
            raise ValueError(f"{self.simulator} evaluation includes training or validation scenes: {sorted(overlap)}")

    def episodes(self, eval_seed: int, episode_seeds: Sequence[int]) -> Generator[Episode, None, None]:
        """Yield seed, live environment, initial observations and optional replay state."""
        raise NotImplementedError

    @staticmethod
    def video_fps(env: Any) -> float:
        return 1 / env.dt

    @staticmethod
    def outcome(env: Any, info: dict[str, Any]) -> dict[str, Any]:
        return {"success": bool(info["success"])}

    def rollout(
        self,
        env: Any,
        initial_observation: dict[str, NDArray[Any]],
        episode_seed: int,
        actions: list[NDArray[Any]] | None,
    ) -> dict[str, Any]:
        policy_info = self.policy.info
        n_obs_steps, n_action_steps = policy_info.n_obs_steps, policy_info.n_action_steps

        # Pad once at reset. Environments may overwrite their arrays on the next step.
        history = {
            name: np.repeat(initial_observation[name][None], n_obs_steps, axis=0)
            for name in policy_info.observation_fields
        }
        self.policy.reset_episode(seed=episode_seed)

        first_success_step = None
        previous_tail = None
        while True:
            plan = self.policy.predict(history)
            if self.action_blender is not None:
                # The unexecuted tail of the previous plan starts at the new plan's first step.
                if previous_tail is not None:
                    self.action_blender(previous_tail, plan[: len(previous_tail)])
                previous_tail = plan[n_action_steps:]

            # Keep older observations when the executed prefix is shorter than the history.
            if n_action_steps < n_obs_steps:
                for frames in history.values():
                    frames[:-n_action_steps] = frames[n_action_steps:]

            # Index from the end so the last command always writes to history[-1].
            for history_index, action in enumerate(plan[:n_action_steps], start=-n_action_steps):
                keep_frame = history_index >= -n_obs_steps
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
                            np.copyto(frames[history_index], frame, casting="no")

                if actions is not None:
                    action_key = self.executed_action_key
                    actions.append(action.copy() if action_key is None else info[action_key])

                if info["success_condition"] and first_success_step is None:
                    first_success_step = env.action_cnt

                if done or truncated:
                    return {
                        "steps": first_success_step,
                        "total_steps": env.action_cnt,
                        **self.outcome(env, info),
                        "terminated": bool(done),
                        "truncated": bool(truncated),
                    }

    def run(self, eval_dir: Path, eval_seed: int, episode_seeds: Sequence[int]) -> Iterator[dict[str, Any]]:
        """Record each episode before the simulator resets or closes."""
        from dexmani_policy.common.runtime import set_seed

        set_seed(eval_seed)
        with closing(self.episodes(eval_seed, episode_seeds)) as episodes:
            for index, (episode_seed, env, observation, state) in enumerate(episodes):
                actions: list[NDArray[Any]] = []
                outcome = self.rollout(env, observation, episode_seed, actions if state is not None else None)
                result = {"episode_seed": episode_seed, **outcome}

                if self.video:
                    path = Path("videos") / f"seed_{eval_seed}" / f"episode_{index}.mp4"
                    recording.save_episode_video(env.get_video(), self.video_fps(env), eval_dir / path)
                    result["video"] = path.as_posix()
                if state is not None:
                    path = Path("replay") / f"seed_{eval_seed}" / f"episode_{index:03d}.npz"
                    recording.save_replay(eval_dir / path, np.stack(actions), state)
                    result["replay_artifact"] = path.as_posix()

                yield result
