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
        self.observation_dims = observation_dims
        self.rgb_preprocessing = rgb_preprocessing
        self.skip_intermediate_observations = skip_intermediate_observations

    def run_episode(self, env, initial_observation, episode_seed: int, actions: list[np.ndarray] | None):
        n_obs_steps = self.agent.n_obs_steps
        # Pad once at reset. Environments may overwrite their arrays on the next step.
        history = {
            name: deque([initial_observation[name].copy()] * n_obs_steps, maxlen=n_obs_steps)
            for name in self.observation_dims
        }
        device = next(self.agent.parameters()).device
        generator = torch.Generator(device=device).manual_seed(episode_seed)

        task_done_step = None
        skip_steps = max(0, self.action_steps - n_obs_steps) if self.skip_intermediate_observations else 0
        physics_kwargs = {}
        if skip_steps and self.simulator == "dexmani_sim":
            from dexmani_sim import TACTILE_OBSERVATION_KEYS

            physics_kwargs["collect_tactile"] = not self.observation_dims.keys().isdisjoint(TACTILE_OBSERVATION_KEYS)

        remaining = None
        while True:
            plan = predict_actions(
                self.agent, history, observation_dims=self.observation_dims,
                rgb_preprocessing=self.rgb_preprocessing,
                generator=generator,
            )
            if self.action_blender is not None:
                if remaining is not None:
                    self.action_blender(remaining, plan[:len(remaining)])
                remaining = plan[self.action_steps:]
            for index, action in enumerate(plan[:self.action_steps]):
                if index < skip_steps:
                    _, _, done, truncated, info = env.step_physics(action, **physics_kwargs)
                else:
                    obs, _, done, truncated, info = env.step(action)
                    if not (done or truncated):
                        for name, frames in history.items():
                            frames.append(obs[name].copy())
                if actions is not None:
                    actions.append(info["executed_joint_action"] if self.simulator == "dexmani_sim" else action.copy())
                if info["success_condition"] and task_done_step is None:
                    task_done_step = env.action_cnt

                if done or truncated:
                    return task_done_step, info, bool(done), bool(truncated)

    def episode_result(
        self, env, observation, *, eval_dir: Path, eval_seed: int, index: int, video: bool,
        replay_state: dict | None, episode_seed: int,
    ) -> dict[str, Any]:
        actions: list[np.ndarray] = []
        steps, info, terminated, truncated = self.run_episode(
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
            from dexmani_policy.env_runner.video import save_episode_video

            path = Path("videos") / f"seed_{eval_seed}" / f"episode_{index}.mp4"
            fps = 1 / env.dt if self.simulator == "dexmani_sim" else env.metadata["render_fps"]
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

    def __init__(self, *args, env_rebuild_interval=25, **kwargs):
        super().__init__(*args, **kwargs)
        if type(env_rebuild_interval) is not int or env_rebuild_interval < 0:
            raise ValueError("env_rebuild_interval must be a non-negative integer")
        self.env_rebuild_interval = env_rebuild_interval
        self.env_kwargs = {"render_mode": "rgb_array", **self.env_kwargs}

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int,
            video: bool = False, save_replay: bool = False) -> Generator[dict[str, Any], None, None]:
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
