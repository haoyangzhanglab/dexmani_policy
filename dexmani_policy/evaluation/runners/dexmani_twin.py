"""Evaluate absolute joint policies in a separate Isaac Lab process."""

from __future__ import annotations

import os
from collections.abc import Generator, Sequence
from functools import partialmethod
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from subprocess import CalledProcessError, Popen
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from dexmani_policy.common.actions import validate_control_dt
from dexmani_policy.evaluation import validate_seeds
from dexmani_policy.evaluation.runners.base import Episode, EpisodeRunner

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime

TWIN_ROOT = Path(os.environ.get("DEXMANI_TWIN_ROOT", Path(__file__).resolve().parents[4] / "dexmani_twin")).resolve()
Observation = dict[str, NDArray[Any]]


class TwinEnv:
    """Expose the shared step interface over a local pipe, separate from Kit logs."""

    def __init__(self, pipe: Connection, video: bool) -> None:
        self.pipe = pipe
        self.video = video
        self.dt = float(pipe.recv())

    def reset(self, seed: int) -> tuple[Observation, dict[str, Any]]:
        self.pipe.send(("reset", seed))
        obs, scene = self.pipe.recv()
        self.task_options = scene["task_options"]
        if self.video:
            self.frames = [obs["rgb"]]
        return obs, scene

    def step(
        self, action: NDArray[Any], *, observe: bool = True
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        self.pipe.send(("step" if observe else "physics", action))
        obs, reward, done, truncated, info = self.pipe.recv()
        self.action_cnt = info["step"]
        info["success_condition"] = info["success"]
        if self.video:
            self.frames.append(obs["rgb"])
        return obs, reward, done, truncated, info

    step_physics = partialmethod(step, observe=False)

    def get_video(self) -> list[NDArray[np.uint8]]:
        return self.frames


class DexManiTwinRunner(EpisodeRunner):
    """Pair held-out Twin layouts and policy noise across checkpoints."""

    simulator = "dexmani_twin"
    executed_action_key = "executed_joint_action"

    def __init__(self, policy: PolicyRuntime, *, visual_randomization: bool | None = None, **kwargs: Any) -> None:
        super().__init__(policy, **kwargs)
        if policy.info.action_mode != "joint" or policy.info.control_action_dim != 19:
            raise ValueError("DexMani Twin requires 19 absolute joint targets")
        if visual_randomization is not None:
            self.env_kwargs["visual_randomization"] = visual_randomization

    def episode_plan(self, eval_seeds: Sequence[int], episodes_per_seed: int) -> dict[int, list[int]]:
        groups = super().episode_plan(eval_seeds, episodes_per_seed)
        scene_seeds = [seed for group in groups.values() for seed in group]
        validate_seeds(scene_seeds, "Twin scene seeds")
        self.check_scene_seeds(scene_seeds)
        return groups

    def episodes(self, eval_seed: int, episode_seeds: Sequence[int]) -> Generator[Episode, None, None]:
        info = self.policy.info
        keys = info.observation_fields
        if self.video and "rgb" not in keys:
            keys = (*keys, "rgb")

        options = dict(self.env_kwargs, observation_keys=keys)
        if info.task_name == "serve_with_tongs" and "food" not in options:
            lemon_count = (len(episode_seeds) + 1) // 2
            scene_batches = [
                (dict(options, food="lemon"), episode_seeds[:lemon_count]),
                (dict(options, food="brioche"), episode_seeds[lemon_count:]),
            ]
        else:
            scene_batches = [(options, episode_seeds)]

        for settings, seeds in scene_batches:
            if not seeds:
                continue

            parent_pipe, child_pipe = Pipe()
            cmd = [str(TWIN_ROOT / ".venv/bin/python"), "-m", "scripts.policy_env", str(child_pipe.fileno())]

            # Close the parent endpoint before waiting so the child sees EOF and exits make_env.
            with Popen(cmd, cwd=TWIN_ROOT, pass_fds=(child_pipe.fileno(),)) as proc, parent_pipe:
                child_pipe.close()
                parent_pipe.send((info.task_name, settings))
                env = TwinEnv(parent_pipe, self.video)
                validate_control_dt(env.dt, info.control_dt_s)

                for seed in seeds:
                    obs, scene = env.reset(seed)
                    yield seed, env, obs, {"scene_info": scene} if self.save_replay else None

            if proc.returncode:
                raise CalledProcessError(proc.returncode, cmd)

    @staticmethod
    def outcome(env: TwinEnv, info: dict[str, Any]) -> dict[str, Any]:
        return env.task_options | {key: info[key] for key in ("success", "failed", "target", "stage", "failure_reason")}
