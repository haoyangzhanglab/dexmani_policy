"""Summarize independent training seeds from RUN/eval/NAME/result_details.json as CSV."""

import argparse
import csv
import json
import re
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from dexmani_policy.evaluation import INFERENCE_FIELDS


def variant_value(config: dict[str, Any], path: Sequence[str]) -> str:
    # An encoder trained from scratch has no upstream stage. Keep all other lookups strict.
    if path[0] == "pretraining" and "pretraining" not in config:
        init = config["initialization"]
        if "encoder" in init and init["encoder"] is None:
            return "scratch"
    value: Any = config
    for part in path:
        value = value[int(part) if isinstance(value, list) else part]
    return str(value)


def remove_run_settings(cfg: dict[str, Any]) -> None:
    """Reduce the parsed record in place after --by has read the original values."""
    # The rollout protocol records the actual environment.
    for key in ("output_dir", "zarr_path", "env_runner"):
        cfg.pop(key, None)
    cfg["dataset"].pop("stream_fields", None)
    cfg["dataloader"] = {"batch_size": cfg["dataloader"]["batch_size"]}

    stages = [cfg["training"]]
    if "pretraining" in cfg:
        # Only ignore an artifact path when its training conditions are known.
        stages.append(cfg["pretraining"]["training"])
        for key in ("codebook", "action_vae", "encoder"):
            cfg["initialization"].pop(key, None)
    for training in stages:
        for key in ("seed", "device", "log_interval_steps", "save_interval_steps"):
            training.pop(key, None)

    decoder = cfg["policy"].get("decoder", {})
    # Compare actual sampling settings once. Keep n_action_steps because it also sets training windows.
    for key, field in INFERENCE_FIELDS.items():
        if field in cfg["protocol"]:
            decoder.pop(key, None)
    if decoder.get("time_sample_mode") != "shifted_uniform":
        decoder.pop("time_shift_alpha", None)


def summarize(root: Path, *, by: Sequence[str], evaluation: str) -> Iterator[tuple[str | float | int, ...]]:
    # Resolve list indices such as policy.backbone.down_dims[0] once for the table.
    paths = [re.sub(r"\[(-?\d+)\]", r".\1", key).split(".") for key in by]
    groups: dict[tuple[str, ...], tuple[dict[str, Any], dict[int, dict[str, Any]]]] = {}
    plans: dict[tuple[str, str], list[tuple[int, list[int]]]] = {}
    for path in sorted(root.rglob(f"eval/{evaluation}/result_details.json")):
        result = json.loads(path.read_text())
        if "statistics" not in result:
            raise ValueError(f"Incomplete evaluation: {path}")

        cfg = result["config"]
        cfg.update(protocol=result["protocol"], global_step=result["global_step"], weights=result["weights"])
        group = (cfg["task_name"], cfg["policy_name"], *(variant_value(cfg, parts) for parts in paths))
        seed = cfg["training"]["seed"]
        remove_run_settings(cfg)
        reference, runs = groups.setdefault(group, (cfg, {}))
        if seed in runs:
            raise ValueError(f"{group} repeats training seed {seed}. Select one --eval or split variants with --by.")

        # Every policy and ablation for a task in one table must face the same ordered trials.
        task = (result["protocol"]["simulator"], cfg["task_name"])
        episodes = [(s["eval_seed"], [e["episode_seed"] for e in s["episodes"]]) for s in result["seed_results"]]
        if plans.setdefault(task, episodes) != episodes:
            raise ValueError(f"Different episode plans for {task}. Check {path} or select one --eval.")

        if reference != cfg:
            raise ValueError(f"Inconsistent settings in {group}. Check {path} or split variants with --by.")
        runs[seed] = result["statistics"]

    if not groups:
        raise FileNotFoundError(f"No eval/{evaluation}/result_details.json under {root}")
    for group, (cfg, runs) in sorted(groups.items()):
        # Each model contributes one success rate, already averaged over its evaluation seeds.
        rates = [100 * stats["success_rate_mean"] for stats in runs.values()]
        steps = [stats["avg_steps"] for stats in runs.values() if stats["avg_steps"] is not None]
        seeds = " ".join(map(str, sorted(runs)))
        std = round(stdev(rates), 2) if len(rates) > 1 else ""
        demos = len({episode[0] for episode in cfg["training_windows"]["episodes"]})
        count = next(iter(runs.values()))["n_episodes"]
        yield (*group, seeds, demos, count, round(mean(rates), 2), std, round(mean(steps), 2) if steps else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--by",
        nargs="+",
        default=[],
        help="Group by experiment settings, e.g. pretraining.model.delta_weight protocol.action_steps",
    )
    parser.add_argument("--eval", default="*", help="Name of one evaluation directory per run")
    args = parser.parse_args()
    rows = list(summarize(args.root, by=args.by, evaluation=args.eval))
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "task",
            "policy",
            *args.by,
            "train_seeds",
            "train_demos",
            "eval_episodes",
            "success_pct",
            "train_std_pp",
            "avg_steps",
        ]
    )
    writer.writerows(rows)


if __name__ == "__main__":
    main()
