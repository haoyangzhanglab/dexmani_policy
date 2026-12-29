"""Select evaluation episodes and aggregate seed-level success rates."""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, stdev
from time import strftime
from typing import TYPE_CHECKING, Any

from dexmani_policy.common.io import output_path, write_json
from dexmani_policy.common.runtime import torch_precision
from dexmani_policy.common.validation import positive_int
from dexmani_policy.deployment import PolicyRuntime, load_policy
from dexmani_policy.evaluation import DEFAULT_EPISODES_PER_SEED, DEFAULT_EVAL_SEEDS, INFERENCE_FIELDS, validate_seeds

if TYPE_CHECKING:
    from dexmani_policy.evaluation.runners.base import EpisodeRunner


def summarize_seed_results(seed_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Average success rates across evaluation seeds and first-success steps across successful episodes."""
    seed_rates = [result["success_rate"] for result in seed_results]
    success_steps = [
        episode["steps"] for result in seed_results for episode in result["episodes"] if episode["success"]
    ]

    return {
        "success_rate_mean": mean(seed_rates),
        "success_rate_std": stdev(seed_rates) if len(seed_rates) > 1 else None,
        "n_seeds": len(seed_rates),
        "n_episodes": sum(len(result["episodes"]) for result in seed_results),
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

    for field in (*INFERENCE_FIELDS.values(), "refresh_interval"):
        value = getattr(info, field)
        if value is not None:
            protocol[field] = value
    return protocol


def create_eval_dir(run_dir: Path, output_dir: str | Path | None) -> Path:
    """Use an empty destination so artifacts from separate evaluations cannot mix."""
    if output_dir is not None:
        eval_dir = output_path(output_dir)
        eval_dir.mkdir(exist_ok=True)
        return eval_dir

    eval_root = run_dir / "eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=strftime("%Y%m%d_%H%M%S_"), dir=eval_root))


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
    validate_seeds(eval_seeds, "eval_seeds")
    positive_int(episodes_per_seed, "episodes_per_seed")

    run_dir = Path(run_dir).expanduser().resolve()
    source = run_dir if checkpoint is None else run_dir / Path(checkpoint).expanduser()
    policy = load_policy(source, **policy_options)
    checkpoint_path = Path(policy.info.checkpoint_path)

    runner = build_runner(
        policy,
        blend_actions=blend_actions,
        visual_randomization=visual_randomization,
        video=video,
        save_replay=save_replay,
        skip_intermediate_observations=skip_intermediate_observations,
    )
    episode_plan = runner.episode_plan(eval_seeds, episodes_per_seed)

    if checkpoint_path.is_relative_to(run_dir):
        checkpoint_path = checkpoint_path.relative_to(run_dir)

    seed_results: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "config": policy.config,
        "checkpoint": str(checkpoint_path),
        "global_step": policy.global_step,
        "weights": policy.info.weights,
        "protocol": build_eval_protocol(runner),
        "seed_results": seed_results,
    }

    eval_dir = create_eval_dir(run_dir, output_dir)
    results_path = eval_dir / "result_details.json"

    for eval_seed, episode_seeds in episode_plan.items():
        episodes: list[dict[str, Any]] = []
        seed_result: dict[str, Any] = {"eval_seed": eval_seed, "episodes": episodes}
        seed_results.append(seed_result)

        try:
            episodes.extend(runner.run(eval_dir, eval_seed, episode_seeds))
            n_success = sum(episode["success"] for episode in episodes)
            seed_result["success_rate"] = n_success / len(episodes)

            if len(seed_results) == len(episode_plan):
                record["statistics"] = summarize_seed_results(seed_results)
        finally:
            # On interruption, keep completed episodes without publishing aggregate statistics.
            if episodes:
                write_json(results_path, record)

        print(
            f"Seed {eval_seed}: {n_success}/{len(episodes)} successful ({seed_result['success_rate']:.2%})", flush=True
        )

    stats = record["statistics"]
    if stats["n_seeds"] > 1:
        print(f"Overall: {stats['n_success']}/{stats['n_episodes']} successful ({stats['success_rate_mean']:.2%})")
    print(results_path)
    return record, results_path
