"""Select evaluation episodes and aggregate seed-level success rates."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, stdev
from time import strftime
from typing import TYPE_CHECKING, Any

from dexmani_policy.common.io import write_json
from dexmani_policy.common.runtime import torch_precision
from dexmani_policy.common.validation import positive_int
from dexmani_policy.evaluation import DEFAULT_EPISODES_PER_SEED, DEFAULT_EVAL_SEEDS, validate_seeds
from dexmani_policy.evaluation.recording import output_path

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime
    from dexmani_policy.evaluation.runners.base import EpisodeRunner


def episode_statistics(episodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    steps = [row["steps"] for row in episodes if row["success"]]
    return {
        "avg_steps": sum(steps) / len(steps) if steps else None,
        "n_success": len(steps),
        "n_episodes": len(episodes),
    }


def summarize_seed_results(seed_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rates = [seed["statistics"]["success_rate"] for seed in seed_results]
    # Pool episode counts and step lengths, but give every seed equal weight for success.
    episodes = [ep for seed in seed_results for ep in seed["episodes"]]
    return {
        "success_rate_mean": mean(rates),
        "success_rate_std": stdev(rates) if len(rates) > 1 else None,
        "n_seeds": len(rates),
        **episode_statistics(episodes),
    }


def experiment_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Keep the training settings used by --by and cross-seed comparisons, independent of the run directory."""
    saved = {k: v for k, v in cfg.items() if k not in {"output_dir", "zarr_path", "env_runner"}}
    runtime = {"device", "log_interval_steps", "save_interval_steps"}
    saved["training"] = {k: v for k, v in cfg["training"].items() if k not in runtime}
    saved["dataset"] = {k: v for k, v in cfg["dataset"].items() if k != "stream_fields"}
    saved["dataloader"] = {"batch_size": cfg["dataloader"]["batch_size"]}
    return saved


def build_runner(policy: PolicyRuntime, **options: Any) -> EpisodeRunner:
    """Combine the platform saved at training time with this evaluation's rollout options."""
    from hydra.utils import get_class

    env = policy.config["env_runner"].copy()
    runner_cls = get_class(env.pop("_target_"))
    return runner_cls(policy, **env, **options)


def build_eval_protocol(runner: EpisodeRunner) -> dict[str, Any]:
    """Record the settings used by this rollout, including inference overrides."""
    info = runner.policy.info
    protocol = {
        "simulator": runner.simulator,
        "task_name": info.task_name,
        "action_key": runner.policy.action_key,
        "control_dt_s": info.control_dt_s,
        "action_steps": info.n_action_steps,
        "inference_steps": info.inference_steps,
        "compile_mode": info.compile_mode,
        "skip_intermediate_observations": runner.skip_intermediate_observations,
        "env_kwargs": runner.env_kwargs,
        **runner.protocol_options,
    }
    if info.sampler is not None:
        protocol.update(sampler=info.sampler, timestep_spacing=info.timestep_spacing)
    if info.inference_init is not None:
        protocol["inference_init"] = info.inference_init
    return protocol


def evaluate_seed(
    runner: EpisodeRunner, directory: Path, group: dict[str, Any], episode_seeds: Sequence[int]
) -> dict[str, Any]:
    """Append trials as they finish so an interrupted seed retains completed episodes."""
    episodes = group["episodes"]
    episodes.extend(runner.run(directory, group["eval_seed"], episode_seeds))
    stats = episode_statistics(episodes)
    stats["success_rate"] = stats["n_success"] / stats["n_episodes"]
    return stats


@torch_precision(enabled=True, benchmark=False, deterministic=True, allow_tf32=True)
def evaluate_policy(
    run_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    eval_seeds: Sequence[int] = DEFAULT_EVAL_SEEDS,
    episodes_per_seed: int = DEFAULT_EPISODES_PER_SEED,
    blend_actions: bool = False,
    video: bool = False,
    save_replay: bool = False,
    output_dir: str | Path | None = None,
    skip_intermediate_observations: bool | None = None,
    **policy_options: Any,
) -> tuple[dict[str, Any], Path]:
    """Run the paired evaluation plan with inference options accepted by load_policy."""
    from dexmani_policy.deployment import load_policy

    validate_seeds(eval_seeds, "eval_seeds")
    positive_int(episodes_per_seed, "episodes_per_seed")
    if skip_intermediate_observations is None:
        skip_intermediate_observations = not video
    if skip_intermediate_observations and video:
        raise ValueError("--skip-intermediate-observations requires video=False")

    run_dir = Path(run_dir).expanduser().resolve()
    source = run_dir if checkpoint is None else run_dir / Path(checkpoint).expanduser()
    policy = load_policy(source, **policy_options)
    checkpoint = Path(policy.info.checkpoint_path)
    runner = build_runner(
        policy,
        blend_actions=blend_actions,
        video=video,
        save_replay=save_replay,
        skip_intermediate_observations=skip_intermediate_observations,
    )
    groups = runner.episode_plan(eval_seeds, episodes_per_seed)
    record: dict[str, Any] = {
        "config": experiment_config(policy.config),
        "checkpoint": str(checkpoint.relative_to(run_dir) if checkpoint.is_relative_to(run_dir) else checkpoint),
        "global_step": policy.global_step,
        "weights": policy.info.weights,
        "protocol": build_eval_protocol(runner),
        "seed_results": [],
    }
    if output_dir is None:
        root = run_dir / "eval"
        root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=strftime("%Y%m%d_%H%M%S_"), dir=root))
    else:
        directory = output_path(output_dir)
        directory.mkdir(exist_ok=True)
    path = directory / "result_details.json"
    results = record["seed_results"]
    for eval_seed, episode_seeds in groups.items():
        group: dict[str, Any] = {"eval_seed": eval_seed, "episodes": []}
        results.append(group)
        try:
            stats = group["statistics"] = evaluate_seed(runner, directory, group, episode_seeds)
            if len(results) == len(groups):
                record["statistics"] = summarize_seed_results(results)
        finally:
            # On interruption, keep completed episodes without publishing aggregate statistics.
            if group["episodes"]:
                write_json(path, record)
        print(
            f"Seed {eval_seed}: {stats['n_success']}/{stats['n_episodes']} successful ({stats['success_rate']:.2%})",
            flush=True,
        )

    stats = record["statistics"]
    if stats["n_seeds"] > 1:
        print(f"Overall: {stats['n_success']}/{stats['n_episodes']} successful ({stats['success_rate_mean']:.2%})")
    print(path)
    return record, path
