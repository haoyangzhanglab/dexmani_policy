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
from dexmani_policy.evaluation import DEFAULT_EPISODES_PER_SEED, DEFAULT_EVAL_SEEDS, INFERENCE_FIELDS, validate_seeds
from dexmani_policy.evaluation.recording import output_path

if TYPE_CHECKING:
    from dexmani_policy.deployment import PolicyRuntime
    from dexmani_policy.evaluation.runners.base import EpisodeRunner


def summarize_seed_results(seed_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    # Pool episode counts and step lengths, but give every seed equal weight for success.
    seed_rates = [seed_result["success_rate"] for seed_result in seed_results]
    success_steps = [
        episode["steps"] for seed_result in seed_results for episode in seed_result["episodes"] if episode["success"]
    ]

    return {
        "success_rate_mean": mean(seed_rates),
        "success_rate_std": stdev(seed_rates) if len(seed_rates) > 1 else None,
        "n_seeds": len(seed_rates),
        "n_episodes": sum(len(seed_result["episodes"]) for seed_result in seed_results),
        "n_success": len(success_steps),
        "avg_steps": sum(success_steps) / len(success_steps) if success_steps else None,
    }


def build_runner(policy: PolicyRuntime, **options: Any) -> EpisodeRunner:
    """Apply explicit evaluation overrides to the runner selected by the checkpoint."""
    from hydra.utils import get_class

    runner_cfg = policy.config["env_runner"].copy()
    runner_cls = get_class(runner_cfg.pop("_target_"))
    runner_cfg.update({key: value for key, value in options.items() if value is not None})
    return runner_cls(policy, **runner_cfg)


def build_eval_protocol(runner: EpisodeRunner) -> dict[str, Any]:
    """Record the settings used by this rollout, including inference overrides."""
    info = runner.policy.info
    protocol = {
        "simulator": runner.simulator,
        "task_name": info.task_name,
        "control_dt_s": info.control_dt_s,
        "action_steps": info.n_action_steps,
        "compile_mode": info.compile_mode,
        "skip_intermediate_observations": runner.skip_intermediate_observations,
        "env_kwargs": runner.env_kwargs,
        **runner.protocol_options,
    }

    for field in INFERENCE_FIELDS.values():
        value = getattr(info, field)
        if value is not None:
            protocol[field] = value
    return protocol


@torch_precision(enabled=True, benchmark=False, deterministic=True, allow_tf32=True)
def evaluate_policy(
    run_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    eval_seeds: Sequence[int] = DEFAULT_EVAL_SEEDS,
    episodes_per_seed: int = DEFAULT_EPISODES_PER_SEED,
    blend_actions: bool | None = None,
    video: bool = False,
    save_replay: bool = False,
    output_dir: str | Path | None = None,
    visual_randomization: bool | None = None,
    skip_intermediate_observations: bool | None = None,
    **policy_options: Any,
) -> tuple[dict[str, Any], Path]:
    """Run the paired evaluation plan with inference options accepted by load_policy."""
    from dexmani_policy.deployment import load_policy

    validate_seeds(eval_seeds, "eval_seeds")
    positive_int(episodes_per_seed, "episodes_per_seed")

    run_dir = Path(run_dir).expanduser().resolve()
    source = run_dir if checkpoint is None else run_dir / Path(checkpoint).expanduser()
    policy = load_policy(source, **policy_options)
    checkpoint = Path(policy.info.checkpoint_path)

    runner = build_runner(
        policy,
        blend_actions=blend_actions,
        visual_randomization=visual_randomization,
        video=video,
        save_replay=save_replay,
        skip_intermediate_observations=skip_intermediate_observations,
    )
    episode_plan = runner.episode_plan(eval_seeds, episodes_per_seed)

    record: dict[str, Any] = {
        "config": policy.config,
        "checkpoint": str(checkpoint.relative_to(run_dir) if checkpoint.is_relative_to(run_dir) else checkpoint),
        "global_step": policy.global_step,
        "weights": policy.info.weights,
        "protocol": build_eval_protocol(runner),
        "seed_results": [],
    }

    if output_dir is None:
        eval_root = run_dir / "eval"
        eval_root.mkdir(parents=True, exist_ok=True)
        eval_dir = Path(tempfile.mkdtemp(prefix=strftime("%Y%m%d_%H%M%S_"), dir=eval_root))
    else:
        eval_dir = output_path(output_dir)
        eval_dir.mkdir(exist_ok=True)
    results_path = eval_dir / "result_details.json"

    seed_results = record["seed_results"]
    for eval_seed, episode_seeds in episode_plan.items():
        episodes: list[dict[str, Any]] = []
        seed_result: dict[str, Any] = {"eval_seed": eval_seed, "episodes": episodes}
        seed_results.append(seed_result)

        try:
            episodes.extend(runner.run(eval_dir, eval_seed, episode_seeds))
            successes = sum(episode["success"] for episode in episodes)
            seed_result["success_rate"] = successes / len(episodes)

            if len(seed_results) == len(episode_plan):
                record["statistics"] = summarize_seed_results(seed_results)
        finally:
            # On interruption, keep completed episodes without publishing aggregate statistics.
            if episodes:
                write_json(results_path, record)

        print(
            f"Seed {eval_seed}: {successes}/{len(episodes)} successful ({seed_result['success_rate']:.2%})", flush=True
        )

    stats = record["statistics"]
    if stats["n_seeds"] > 1:
        print(f"Overall: {stats['n_success']}/{stats['n_episodes']} successful ({stats['success_rate_mean']:.2%})")
    print(results_path)
    return record, results_path
