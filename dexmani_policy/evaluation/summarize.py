"""Summarize independent training seeds from RUN/eval/NAME/result_details.json as CSV."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev


def variant_values(config, keys):
    """Select fields from resolved JSON, including list indices like policy.backbone.down_dims[0]."""
    fields = []
    for key in keys:
        value = config
        for part in re.sub(r"\[(-?\d+)\]", r".\1", key).split("."):
            value = value[int(part) if isinstance(value, list) else part]
        fields.append(str(value))
    return tuple(fields)


def summarize(root, *, by, evaluation):
    groups: dict[tuple[str, ...], tuple[dict, dict[int, dict]]] = {}
    plans: dict[tuple[str, str], list[tuple[int, list[int]]]] = {}
    for path in sorted(root.rglob(f"eval/{evaluation}/result_details.json")):
        result = json.loads(path.read_text())
        if "statistics" not in result:
            raise ValueError(f"Incomplete evaluation: {path}")

        cfg = result["config"]
        cfg.update(protocol=result["protocol"], global_step=result["global_step"], weights=result["weights"])
        training = cfg["training"]
        # Expose omitted options to explicit --by queries before comparing effective settings.
        if not training.setdefault("use_compile", False):
            training.setdefault("compile_mode", None)
        group = (cfg["task_name"], cfg["policy_name"], *variant_values(cfg, by))
        seed = training.pop("seed")
        # Storage choices and disabled compiler options do not change the training recipe.
        cfg["dataset"].pop("stream_fields")
        if not training["use_compile"]:
            del training["compile_mode"]
        reference, runs = groups.setdefault(group, (cfg, {}))
        if seed in runs:
            raise ValueError(f"{group} repeats training seed {seed}. Select one --eval or split variants with --by.")

        # A prior is identified by its actual artifact. Paths are still available for explicit --by queries.
        init = cfg["initialization"]
        for key in ("codebook", "encoder", "action_vae"):
            if init.get(key) is not None:
                if "pretraining" not in cfg:
                    raise ValueError(f"Unverified pretraining budget in {path}")
                del init[key]

        # Every policy and ablation for a task in one table must face the same ordered trials.
        task = (result["protocol"]["simulator"], cfg["task_name"])
        episodes = [(s["eval_seed"], [e["episode_seed"] for e in s["episodes"]]) for s in result["seed_results"]]
        if plans.setdefault(task, episodes) != episodes:
            raise ValueError(f"Different episode plans for {task}. Check {path} or select one --eval.")

        if reference != cfg:
            keys = reference.keys() | cfg.keys()
            different = sorted(k for k in keys if reference.get(k, ...) != cfg.get(k, ...))
            raise ValueError(f"{different} differ in {group}. Check {path} or split variants with --by.")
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
        extra = cfg["pretraining"]["extra_demos"] if "pretraining" in cfg else 0
        count = next(iter(runs.values()))["n_episodes"]
        yield (*group, seeds, demos, extra, count, round(mean(rates), 2), std, round(mean(steps), 2) if steps else "")


def main():
    parser = argparse.ArgumentParser(prog="summarize.sh", description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--by", nargs="+", default=[],
        help="Group by training or evaluation keys, e.g. policy.encoder.use_tactile protocol.action_steps",
    )
    parser.add_argument("--eval", default="*", help="Name of one evaluation directory per run")
    args = parser.parse_args()
    rows = list(summarize(args.root, by=args.by, evaluation=args.eval))
    writer = csv.writer(sys.stdout)
    writer.writerow(["task", "policy", *args.by, "train_seeds", "train_demos", "extra_demos", "eval_episodes",
                     "success_pct", "train_std_pp", "avg_steps"])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
