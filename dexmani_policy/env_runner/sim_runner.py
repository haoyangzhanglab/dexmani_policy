from __future__ import annotations

from collections import deque
from collections.abc import Callable, Generator
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from dexmani_policy.common.config import positive_int
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.deployment import predict_actions
from dexmani_policy.evaluation.artifact import save_artifact
from dexmani_policy.evaluation.seeds import sample_episode_seeds

if TYPE_CHECKING:
    from dexmani_policy.agents.policies.base import Policy


class EpisodeRunner:
    simulator: str

    def __init__(
        self,
        task_name: str,
        *,
        agent: Policy,
        action_steps: int | None,
        observation_dims: dict[str, int],
        rgb_preprocessing: dict[str, Any],
        control_dt_s: float,
        env_kwargs: dict[str, Any] | None = None,
        skip_intermediate_observations: bool = False,
        action_blender: Callable[[np.ndarray, np.ndarray], None] | None = None,
    ):
        self.task_name = task_name
        self.control_dt_s = control_dt_s
        self.env_kwargs = env_kwargs or {}
        self.agent = agent
        if action_steps is None:
            action_steps = agent.n_action_steps
        elif positive_int(action_steps, "action_steps") > agent.future_steps:
            raise ValueError(f"action_steps must not exceed future_steps ({agent.future_steps})")
        self.action_steps = action_steps
        self.action_blender = action_blender
        self.n_obs_steps = agent.n_obs_steps
        self.observation_dims = observation_dims
        self.rgb_preprocessing = rgb_preprocessing
        self.skip_intermediate_observations = skip_intermediate_observations

        self.obs_buffer: deque[dict[str, np.ndarray]] = deque(maxlen=self.n_obs_steps)

    def update_obs(self, observation: dict[str, np.ndarray]):
        # Environments can reuse their observation arrays on the next control step.
        self.obs_buffer.append({name: observation[name].copy() for name in self.observation_dims})

    def observation_history(self) -> dict[str, list[np.ndarray]]:
        history = list(self.obs_buffer)
        history = [history[0]] * (self.n_obs_steps - len(history)) + history
        return {name: [obs[name] for obs in history] for name in self.observation_dims}

    def run_episode(self, env, initial_observation, episode_seed: int | None, actions: list[np.ndarray] | None):
        self.obs_buffer.clear()
        self.update_obs(initial_observation)
        generator = None
        if episode_seed is not None:
            device = next(self.agent.parameters()).device
            generator = torch.Generator(device=device).manual_seed(episode_seed)

        task_done_step = None
        skip_observations = self.skip_intermediate_observations and self.action_steps > self.n_obs_steps
        if skip_observations:
            from dexmani_sim import TACTILE_OBSERVATION_KEYS

            collect_tactile = not self.observation_dims.keys().isdisjoint(TACTILE_OBSERVATION_KEYS)

        remaining = None
        while True:
            plan = predict_actions(
                self.agent, self.observation_history(), observation_dims=self.observation_dims,
                rgb_preprocessing=self.rgb_preprocessing,
                generator=generator,
            )
            if self.action_blender is not None:
                if remaining is not None:
                    self.action_blender(remaining, plan[:len(remaining)])
                remaining = plan[self.action_steps:]
            action_chunk = plan[:self.action_steps]
            skip_steps = len(action_chunk) - self.n_obs_steps if skip_observations else 0
            for index, action in enumerate(action_chunk):
                if index < skip_steps:
                    obs, _, done, truncated, info = env.step_physics(action, collect_tactile=collect_tactile)
                else:
                    obs, _, done, truncated, info = env.step(action)
                if actions is not None:
                    actions.append(info["executed_joint_action"] if self.simulator == "dexmani_sim" else action.copy())
                if index >= skip_steps and not (done or truncated):
                    self.update_obs(obs)
                if info["success_condition"] and task_done_step is None:
                    task_done_step = env.action_cnt

                if done or truncated:
                    return task_done_step, info, bool(done), bool(truncated)

    def episode_result(
        self, env, observation, *, eval_dir: Path, eval_seed: int, index: int, video: bool,
        replay_state: dict | None, episode_seed: int | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {"episode_index": index}
        if episode_seed is not None:
            result["episode_seed"] = episode_seed
        actions: list[np.ndarray] = []
        steps, info, terminated, truncated = self.run_episode(
            env, observation, episode_seed, actions if replay_state is not None else None,
        )
        if self.simulator == "dexjoco":
            diagnostics = {k: v for k, v in info.items() if k not in {"success", "success_condition", "is_success"}}
            if diagnostics:
                result["task_info"] = diagnostics
        outcome = {"success": bool(info["success"]), "terminated": terminated, "truncated": truncated}
        if self.simulator == "dexmani_sim":
            outcome["failed"] = bool(info["failed"])
        result.update(steps=steps, total_steps=env.action_cnt, **outcome)
        if video:
            from dexmani_policy.env_runner.video import save_episode_video

            path = Path("videos") / f"seed_{eval_seed}" / f"episode_{index}.mp4"
            fps = getattr(env, "metadata", {}).get("render_fps", 1 / env.dt)
            save_episode_video(env.get_video(), fps, eval_dir / path)
            result["video"] = path.as_posix()
        if replay_state is not None:
            path = Path("replay") / f"seed_{eval_seed}" / f"episode_{index:03d}.npz"
            save_artifact(eval_dir / path, np.stack(actions), replay_state)
            result["replay_artifact"] = path.as_posix()
        return result

    def validate_env(self, env):
        if not np.isclose(env.dt, self.control_dt_s, rtol=1e-6, atol=1e-9):
            raise ValueError(f"Control period mismatch: Sim dt={env.dt} s, Policy control_dt_s={self.control_dt_s} s")


class SimRunner(EpisodeRunner):
    simulator = "dexmani_sim"

    def __init__(self, *args, env_rebuild_interval=None, **kwargs):
        super().__init__(*args, **kwargs)
        if env_rebuild_interval is None:
            env_rebuild_interval = 25
        if type(env_rebuild_interval) is not int or env_rebuild_interval < 0:
            raise ValueError("env_rebuild_interval must be a non-negative integer")
        self.env_rebuild_interval = env_rebuild_interval
        self.env_kwargs = {"render_mode": "rgb_array", **self.env_kwargs}

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int,
            video: bool = False, save_replay: bool = False) -> Generator[dict[str, Any], None, None]:
        if self.skip_intermediate_observations and video:
            raise ValueError("--skip-intermediate-observations requires video=False")
        from dexmani_sim import DATA_DIR, EpisodeRejected, resolve_env_class
        from dexmani_sim.envs.lifecycle import open_env

        pool_path = DATA_DIR / "eval_seeds" / f"{self.task_name}.txt"
        pool = [int(value) for value in pool_path.read_text().split()]
        episode_seeds = sample_episode_seeds(pool, eval_seed, episodes_per_seed)
        set_seed(eval_seed)
        env_class = resolve_env_class(self.task_name)
        env_kwargs = {**self.env_kwargs, "record_video": video, "observation_keys": tuple(self.observation_dims)}
        interval = self.env_rebuild_interval
        with ExitStack() as resources:
            def fresh_env():
                resources.close()
                env = resources.enter_context(open_env(env_class, **env_kwargs))
                self.validate_env(env)
                return env

            for index, episode_seed in enumerate(episode_seeds):
                fresh = index == 0 or (interval > 0 and index % interval == 0)
                if fresh:
                    env = fresh_env()
                rejection = None
                try:
                    observation, _ = env.reset(seed=episode_seed)
                except EpisodeRejected as exc:
                    if fresh:
                        raise
                    # A reused PhysX scene can reject a layout which settles in a fresh scene.
                    rejection = str(exc)
                    env = fresh_env()
                    observation, _ = env.reset(seed=episode_seed)
                result = self.episode_result(
                    env, observation, eval_seed=eval_seed, index=index, episode_seed=episode_seed, video=video,
                    eval_dir=eval_dir, replay_state={"scene_info": env.scene_info} if save_replay else None,
                )
                if rejection is not None:
                    result["reset_rebuilt_after"] = rejection
                yield result
