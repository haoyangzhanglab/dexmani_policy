"""Run a policy against the shared DexManiSim and DexJoCo step interface."""

from contextlib import closing
from pathlib import Path

import numpy as np

from dexmani_policy.common.runtime import set_seed
from dexmani_policy.evaluation import recording


class EpisodeRunner:
    simulator: str
    action_blender = None

    def __init__(
        self, policy, *, env_kwargs=None, video=False, save_replay=False, skip_intermediate_observations=False,
    ):
        self.policy = policy
        self.env_kwargs = dict(env_kwargs or {})
        self.video = video
        self.save_replay = save_replay
        self.skip_intermediate_observations = skip_intermediate_observations

    def rollout(self, env, initial_observation, episode_seed: int, actions: list[np.ndarray] | None):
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
        track_ik = sim and policy_info.action_mode == "eef"
        ik_failures = 0
        remaining = None
        while True:
            plan = self.policy.predict(history)
            if self.action_blender is not None:
                if remaining is not None:
                    self.action_blender(remaining, plan[:len(remaining)])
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

    def run(self, eval_dir: Path, eval_seed: int, episode_seeds):
        """Each simulator owns reset and teardown. Both use the same rollout and recording loop."""
        set_seed(eval_seed)
        with closing(self.episodes(eval_seed, episode_seeds)) as episodes:
            for index, (episode_seed, env, observation, state) in enumerate(episodes):
                actions = [] if self.save_replay else None
                result = {
                    "episode_index": index, "episode_seed": episode_seed,
                    **self.rollout(env, observation, episode_seed, actions),
                }
                if self.video:
                    path = Path("videos") / f"seed_{eval_seed}" / f"episode_{index}.mp4"
                    fps = 1 / env.dt if self.simulator == "dexmani_sim" else env.metadata["render_fps"]
                    recording.save_episode_video(env.get_video(), fps, eval_dir / path)
                    result["video"] = path.as_posix()
                if actions is not None:
                    path = Path("replay") / f"seed_{eval_seed}" / f"episode_{index:03d}.npz"
                    recording.save_replay(eval_dir / path, np.stack(actions), state)
                    result["replay_artifact"] = path.as_posix()
                yield result
