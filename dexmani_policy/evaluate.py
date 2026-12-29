"""Evaluate a policy using the simulator saved in its checkpoint."""

import argparse

from dexmani_policy.evaluation import DEFAULT_EPISODES_PER_SEED, DEFAULT_EVAL_SEEDS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("run_dir", help="Training run directory")
    parser.add_argument("--checkpoint", help="Absolute or relative to run_dir (default: checkpoints/latest.pt)")

    parser.add_argument(
        "--eval-seeds",
        nargs="+",
        type=int,
        help=f"Distinct evaluation seeds in run order (default: {DEFAULT_EVAL_SEEDS})",
    )
    parser.add_argument(
        "--episodes-per-seed",
        type=int,
        help=f"Episodes per evaluation seed (default: {DEFAULT_EPISODES_PER_SEED}). "
        "DexManiSim samples without replacement across all groups.",
    )

    parser.add_argument("--device", help="Inference device (default: cuda:0)")
    parser.add_argument("--weights", choices=("ema", "raw"), help="Inference weights (default from checkpoint)")
    parser.add_argument("--action-steps", type=int, help="Execution prefix length for each predicted chunk")
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead"),
        help="Compile the action backbone for inference. Omit for eager execution.",
    )

    parser.add_argument("--inference-steps", type=int)
    parser.add_argument("--sampler", choices=("ddim", "ddpm"), help="Override the diffusion sampler in the checkpoint")
    parser.add_argument("--timestep-spacing", choices=("leading", "trailing"), help="Diffusion inference grid")
    parser.add_argument("--inference-init", choices=("zeros", "gaussian"), help="SAT initial action sample")
    parser.add_argument("--refresh-interval", type=int, help="Policy calls between R3DP geometry refreshes")

    parser.add_argument("--output-dir", help="Empty result directory (default: run_dir/eval/<eval_id>)")
    parser.add_argument("--video", action="store_true", help="Save episode videos")
    parser.add_argument(
        "--save-replay",
        action="store_true",
        help="Save controls and reset state. Calibrated sensor export supports DexManiSim and DexJoCo.",
    )
    parser.add_argument(
        "--skip-intermediate-observations",
        action=argparse.BooleanOptionalAction,
        help="Only read frames used for inference (default when not recording video)",
    )

    parser.add_argument_group("DexJoCo").add_argument(
        "--blend-actions", action=argparse.BooleanOptionalAction, help="Blend overlapping wrist and finger plans"
    )
    parser.add_argument_group("DexMani Twin").add_argument(
        "--visual-randomization",
        action=argparse.BooleanOptionalAction,
        help="Override the Twin environment's visual_randomization setting",
    )
    args = parser.parse_args()

    from dexmani_policy.evaluation.evaluator import evaluate_policy

    evaluate_policy(**vars(args))


if __name__ == "__main__":
    main()
