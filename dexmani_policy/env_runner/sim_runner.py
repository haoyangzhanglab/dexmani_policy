from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from dexmani_policy.common.config import (
    TACTILE_FEATURE_SHAPES,
    InvalidObservationError,
    positive_int,
)
from dexmani_policy.common.pytorch_util import set_seed
from dexmani_policy.deployment import predict_actions
from dexmani_policy.evaluation.artifact import save_artifact

if TYPE_CHECKING:
    from dexmani_policy.agents.policies.base import Policy


class EpisodeRunner:
    simulator: str
    replay_action_space: str

    def __init__(
        self,
        task_name: str,
        *,
        agent: Policy,
        inference_steps: int,
        action_steps: int | None,
        rgb_preprocessing: dict[str, Any],
        control_dt_s: float,
        env_kwargs: dict[str, Any] | None = None,
        skip_intermediate_observations: bool = False,
    ):
        self.task_name = task_name
        self.control_dt_s = control_dt_s
        self.env_kwargs = env_kwargs or {}
        self.agent = agent
        self.inference_steps = inference_steps
        if action_steps is None:
            action_steps = agent.n_action_steps
        elif positive_int(action_steps, "action_steps") > agent.future_steps:
            raise ValueError(f"action_steps must not exceed future_steps ({agent.future_steps})")
        self.action_steps = action_steps
        self.n_obs_steps = agent.n_obs_steps
        self.sensor_modalities = [key for key in agent.normalization_dims if key != "action"]
        self.rgb_preprocessing = rgb_preprocessing
        self.skip_intermediate_observations = skip_intermediate_observations

        self.obs_buffer: deque[dict[str, np.ndarray]] = deque(maxlen=self.n_obs_steps)

    def update_obs(self, observation: dict[str, np.ndarray]):
        # Environments can reuse their observation arrays on the next control step.
        try:
            self.obs_buffer.append({name: observation[name].copy() for name in self.sensor_modalities})
        except KeyError as exc:
            raise InvalidObservationError(f"Missing policy observation field: {exc.args[0]}") from exc

    def observation_history(self) -> dict[str, list[np.ndarray]]:
        history = list(self.obs_buffer)
        history = [history[0]] * (self.n_obs_steps - len(history)) + history
        return {name: [obs[name] for obs in history] for name in self.sensor_modalities}

    def _run_episode(self, env, initial_observation, episode_seed: int | None, actions: list[np.ndarray] | None):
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

            collect_tactile = not set(self.sensor_modalities).isdisjoint(TACTILE_OBSERVATION_KEYS)

        while True:
            action_chunk = predict_actions(
                self.agent, self.observation_history(), rgb_preprocessing=self.rgb_preprocessing,
                inference_steps=self.inference_steps, generator=generator,
            )[:self.action_steps]
            skip_steps = len(action_chunk) - self.n_obs_steps if skip_observations else 0
            for index, action in enumerate(action_chunk):
                if index < skip_steps:
                    obs, _, done, truncated, info = env.step_physics(action, collect_tactile=collect_tactile)
                else:
                    obs, _, done, truncated, info = env.step(action)
                if actions is not None:
                    executed = info["executed_joint_action"] if self.replay_action_space == "joint" else action
                    actions.append(executed.copy())
                if index >= skip_steps and not (done or truncated):
                    self.update_obs(obs)
                if info["success_condition"] and task_done_step is None:
                    task_done_step = env.action_cnt

                if done or truncated:
                    return task_done_step, info, bool(done), bool(truncated)

    def _episode_result(
        self, env, observation, *, eval_dir: Path, eval_seed: int, index: int, video: bool,
        replay_state: dict | None, episode_seed: int | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {"episode_index": index}
        if episode_seed is not None:
            result["episode_seed"] = episode_seed
        actions: list[np.ndarray] | None = [] if replay_state is not None else None
        try:
            steps, info, terminated, truncated = self._run_episode(env, observation, episode_seed, actions)
        except InvalidObservationError as exc:
            steps, info, terminated, truncated = None, {"success": False, "failed": False}, False, False
            result["failure_reason"] = str(exc)
        else:
            if self.simulator == "dexjoco":
                diagnostics = {k: v for k, v in info.items() if k not in {"success", "success_condition", "is_success"}}
                if diagnostics:
                    result["task_info"] = diagnostics
        outcome = {"success": bool(info["success"]), "terminated": terminated, "truncated": truncated}
        if self.simulator == "dexmani_sim":
            outcome["failed"] = bool(info["failed"])
        result.update(steps=steps, total_steps=env.action_cnt, **outcome)
        if video and env.action_cnt:
            from dexmani_policy.env_runner.video import save_episode_video

            path = Path("videos") / f"seed_{eval_seed}" / f"episode_{index}.mp4"
            fps = getattr(env, "metadata", {}).get("render_fps", 1 / env.dt)
            save_episode_video(env.get_video(), fps, eval_dir / path)
            result["video"] = path.as_posix()
        if replay_state is not None:
            path = Path("replay") / f"seed_{eval_seed}" / f"episode_{index:03d}.npz"
            if actions:
                commands = np.stack(actions)
            else:
                width = env.robot.dof if self.replay_action_space == "joint" else env.action_space.shape[0]
                commands = np.empty((0, width), dtype=np.float32)
            save_artifact(eval_dir / path, commands, replay_state)
            result["replay_artifact"] = path.as_posix()
        return result

    def _validate_env(self, env):
        if not np.isclose(env.dt, self.control_dt_s, rtol=1e-6, atol=1e-9):
            raise ValueError(f"Control period mismatch: Sim dt={env.dt} s, Policy control_dt_s={self.control_dt_s} s")


class SimRunner(EpisodeRunner):
    simulator = "dexmani_sim"
    replay_action_space = "joint"

    def __init__(self, *args, env_rebuild_interval=None, **kwargs):
        super().__init__(*args, **kwargs)
        if env_rebuild_interval is None:
            env_rebuild_interval = 25
        if type(env_rebuild_interval) is not int or env_rebuild_interval < 0:
            raise ValueError("env_rebuild_interval must be a non-negative integer")
        self.env_rebuild_interval = env_rebuild_interval
        self.env_kwargs = {"render_mode": "rgb_array", **self.env_kwargs}
        self.env_kwargs.pop("observation_keys", None)  # Derived from the policy's sensor modalities.
        unsupported = (TACTILE_FEATURE_SHAPES.keys() & set(self.sensor_modalities)) - {"finger_tactile_force"}
        if unsupported:
            raise ValueError(f"Sim has no dense tactile producer for: {sorted(unsupported)}")

    @staticmethod
    def load_seed_pool(task_name: str) -> list[int]:
        from dexmani_sim import DATA_DIR

        return [int(value) for value in (DATA_DIR / "eval_seeds" / f"{task_name}.txt").read_text().split()]

    def run(self, *, eval_dir: Path, eval_seed: int, episode_seeds: list[int],
            video: bool = False, save_replay: bool = False):
        if self.skip_intermediate_observations and video:
            raise ValueError("--skip-intermediate-observations requires video=False")
        from dexmani_sim import EpisodeRejected, resolve_env_class
        from dexmani_sim.envs.lifecycle import open_env

        set_seed(eval_seed)
        env_class = resolve_env_class(self.task_name)
        interval = self.env_rebuild_interval
        with ExitStack() as resources:
            def fresh_env():
                resources.close()
                env = resources.enter_context(open_env(
                    env_class, record_video=video, observation_keys=tuple(self.sensor_modalities), **self.env_kwargs,
                ))
                self._validate_env(env)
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
                result = self._episode_result(
                    env, observation, eval_seed=eval_seed, index=index, episode_seed=episode_seed, video=video,
                    eval_dir=eval_dir, replay_state={"scene_info": env.scene_info} if save_replay else None,
                )
                if rejection is not None:
                    result["reset_rebuilt_after"] = rejection
                yield result
