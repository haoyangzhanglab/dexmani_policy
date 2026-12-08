from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dexmani_policy.common.config import (
    TACTILE_FEATURE_SHAPES,
    InvalidObservationError,
    positive_int,
)
from dexmani_policy.common.io_util import cleanup_after_error, cleanup_on_exit
from dexmani_policy.deployment import predict_actions


def resolve_action_steps(steps: int | None, *, n_action_steps: int, future_steps: int) -> int:
    steps = positive_int(n_action_steps if steps is None else steps, "action_steps")
    if steps > future_steps:
        raise ValueError(f"action_steps must not exceed future_steps ({future_steps})")
    return steps


class SimRunner:
    default_env_rebuild_interval = 25
    seed_action_noise_per_episode = True

    @classmethod
    def resolve_rebuild_interval(cls, interval: int | None) -> int:
        if interval is None:
            return cls.default_env_rebuild_interval
        if type(interval) is not int or interval < 0:
            raise ValueError(f"env_rebuild_interval must be a non-negative integer, got {interval!r}")
        return interval

    @staticmethod
    def load_seed_pool(task_name):
        from dexmani_sim import DATA_DIR

        return [int(value) for value in (DATA_DIR / "eval_seeds" / f"{task_name}.txt").read_text().split()]

    def __init__(
        self,
        task_name: str,
        n_obs_steps: int,
        sensor_modalities: list[str],
        rgb_preprocessing: dict[str, Any],
        control_dt_s: float,
        env_kwargs: dict[str, Any] | None = None,
        env_rebuild_interval: int | None = None,
        *,
        skip_intermediate_observations: bool = False,
    ):
        self.task_name = task_name
        self.control_dt_s = control_dt_s
        self.env_kwargs = env_kwargs or {}
        self.env_rebuild_interval = self.resolve_rebuild_interval(env_rebuild_interval)
        self.n_obs_steps = n_obs_steps
        self.sensor_modalities = list(sensor_modalities)
        self.rgb_preprocessing = rgb_preprocessing
        self.skip_intermediate_observations = skip_intermediate_observations

        self.obs_buffer: deque[dict[str, np.ndarray]] = deque(maxlen=n_obs_steps)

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

    def reset(self):
        self.obs_buffer.clear()

    def _run_episode(
        self,
        agent,
        env,
        episode_seed,
        inference_steps: int | None = None,
        *,
        action_steps: int,
        initial_observation,
    ) -> tuple[bool, int | None]:
        """Record first raw success separately from the final hold/grace success."""
        self.reset()
        self.update_obs(initial_observation)
        device = next(agent.parameters()).device
        generator = torch.Generator(device=device).manual_seed(episode_seed) if self.seed_action_noise_per_episode else None

        task_done_step = None
        skip_observations = self.skip_intermediate_observations and action_steps > self.n_obs_steps
        if skip_observations:
            from dexmani_sim import TACTILE_OBSERVATION_KEYS

            collect_tactile = not set(self.sensor_modalities).isdisjoint(TACTILE_OBSERVATION_KEYS)

        while True:
            action_chunk = predict_actions(
                agent, self.observation_history(), rgb_preprocessing=self.rgb_preprocessing,
                inference_steps=inference_steps, generator=generator,
            )[:action_steps]
            skip_steps = len(action_chunk) - self.n_obs_steps if skip_observations else 0
            for index, action in enumerate(action_chunk):
                if index < skip_steps:
                    _, _, done, truncated, info = env.step_physics(action, collect_tactile=collect_tactile)
                else:
                    obs, _, done, truncated, info = env.step(action)
                    if not (done or truncated):
                        self.update_obs(obs)
                if info["success_condition"] and task_done_step is None:
                    task_done_step = env.action_cnt

                if done or truncated:
                    return bool(info["success"]), task_done_step

    def run(self, agent, *, seeds, inference_steps, action_steps, video_save_dir=None):
        if self.skip_intermediate_observations and video_save_dir is not None:
            raise ValueError("Skipping intermediate observations requires video=False")
        action_steps = resolve_action_steps(
            action_steps, n_action_steps=agent.n_action_steps, future_steps=agent.future_steps,
        )
        unsupported = (TACTILE_FEATURE_SHAPES.keys() & set(self.sensor_modalities)) - {"finger_tactile_force"}
        if unsupported:
            raise ValueError(f"Sim has no dense tactile producer for: {sorted(unsupported)}")
        reset_rejections: tuple[type[Exception], ...] = ()
        if type(self) is SimRunner:
            from dexmani_sim import EpisodeRejected

            reset_rejections = (EpisodeRejected,)
        with ExitStack() as resources:
            def fresh_env():
                resources.close()
                instance = self.make_env(record_video=video_save_dir is not None)
                resources.enter_context(cleanup_on_exit(instance.close))
                return instance

            for index, seed in enumerate(seeds):
                freshly_built = index == 0 or (
                    self.env_rebuild_interval > 0 and index % self.env_rebuild_interval == 0
                )
                if freshly_built:
                    env = fresh_env()
                rejection = None
                try:
                    initial_observation, _ = env.reset(seed=seed)
                except reset_rejections as exc:
                    if freshly_built:
                        raise
                    # A previously used PhysX scene can reject a layout which settles in a fresh scene.
                    rejection = str(exc)
                    env = fresh_env()
                    initial_observation, _ = env.reset(seed=seed)
                observation_error = None
                try:
                    success, steps = self._run_episode(
                        agent, env, seed, inference_steps, action_steps=action_steps,
                        initial_observation=initial_observation,
                    )
                except InvalidObservationError as exc:
                    success, steps = False, None
                    observation_error = str(exc)
                result = {
                    "task_name": self.task_name,
                    "seed": seed,
                    "success": success,
                    "steps": steps,
                    "total_steps": env.action_cnt,
                    "video": None,
                }
                if rejection is not None:
                    result["reset_rebuilt_after"] = rejection
                if observation_error is not None:
                    result["failure_reason"] = observation_error
                if video_save_dir is not None and (observation_error is None or env.action_cnt > 0):
                    from dexmani_policy.env_runner.video import save_episode_video

                    fps = getattr(env, "metadata", {}).get("render_fps", 1 / env.dt)
                    result["video"] = save_episode_video(env.get_video(), fps, Path(video_save_dir) / f"episode_{seed}.mp4")
                yield result

    @staticmethod
    def resolve_env_kwargs(env_kwargs: dict) -> dict:
        kwargs = {"render_mode": "rgb_array", **env_kwargs}
        kwargs.pop("observation_keys", None)  # Derived from the policy's sensor_modalities.
        return kwargs

    def _make_env(self, *, record_video: bool):
        from dexmani_sim import resolve_env_class

        env_class = resolve_env_class(self.task_name)
        return env_class(
            record_video=record_video, observation_keys=tuple(self.sensor_modalities),
            **self.resolve_env_kwargs(self.env_kwargs),
        )

    def make_env(self, *, record_video: bool):
        env = self._make_env(record_video=record_video)
        try:
            self._validate_env(env)
        except BaseException as error:
            cleanup_after_error(env.close, error)
            raise
        return env

    def _validate_env(self, env):
        dt = env.dt
        if not np.isclose(dt, self.control_dt_s, rtol=1e-6, atol=1e-9):
            raise ValueError(f"Control period mismatch: Sim dt={dt} s, Policy control_dt_s={self.control_dt_s} s")
