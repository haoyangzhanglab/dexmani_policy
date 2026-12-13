from __future__ import annotations

from collections import deque
from collections.abc import Generator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from dexmani_policy.common.config import positive_int, validate_control_dt
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.deployment import PolicyRuntime
from dexmani_policy.evaluation.artifact import save_artifact
from dexmani_policy.evaluation.seeds import sample_episode_seeds


class EpisodeRunner:
    simulator: str
    action_blender = None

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
        self.skip_steps = max(0, action_steps - policy.info.n_obs_steps) if skip_intermediate_observations else 0
        self.physics_kwargs = {}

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
                if index < self.skip_steps:
                    _, _, done, truncated, info = env.step_physics(action, **self.physics_kwargs)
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


class SimRunner(EpisodeRunner):
    simulator = "dexmani_sim"

    def __init__(self, policy, *, env_rebuild_interval=25, blend_actions=False, **kwargs):
        super().__init__(policy, **kwargs)
        if blend_actions:
            raise ValueError("--blend-actions requires DexJoCo")
        if type(env_rebuild_interval) is not int or env_rebuild_interval < 0:
            raise ValueError("env_rebuild_interval must be a non-negative integer")
        self.env_rebuild_interval = env_rebuild_interval
        control_mode = {"joint": "joint", "eef": "ee"}[policy.info.action_mode]
        self.env_kwargs = {"render_mode": "rgb_array", **self.env_kwargs, "control_mode": control_mode}
        if self.skip_steps:
            from dexmani_sim import TACTILE_OBSERVATION_KEYS

            self.physics_kwargs["collect_tactile"] = not set(policy.info.observation_fields).isdisjoint(
                TACTILE_OBSERVATION_KEYS
            )

    def run(self, *, eval_dir: Path, eval_seed: int, episodes_per_seed: int,
            video: bool = False, save_replay: bool = False) -> Generator[dict[str, Any], None, None]:
        from dexmani_sim import DATA_DIR, EpisodeRejected, resolve_env_class
        from dexmani_sim.envs.lifecycle import open_env

        pool_path = DATA_DIR / "eval_seeds" / f"{self.policy.info.task_name}.txt"
        pool = [int(value) for value in pool_path.read_text().split()]
        episode_seeds = sample_episode_seeds(pool, eval_seed, episodes_per_seed)
        set_seed(eval_seed)
        env_class = resolve_env_class(self.policy.info.task_name)
        env_kwargs = {**self.env_kwargs, "record_video": video, "observation_keys": self.policy.info.observation_fields}
        interval = self.env_rebuild_interval
        with ExitStack() as resources:
            def fresh_env():
                resources.close()
                env = resources.enter_context(open_env(env_class, **env_kwargs))
                validate_control_dt(env.dt, self.policy.info.control_dt_s)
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
                result = self.run_episode(
                    env, observation, eval_seed=eval_seed, index=index, episode_seed=episode_seed, video=video,
                    eval_dir=eval_dir, replay_state={"scene_info": env.scene_info} if save_replay else None,
                )
                if rejection is not None:
                    result["reset_rebuilt_after"] = rejection
                yield result
