"""Export calibrated sensor data from a DexManiSim or DexJoCo episode recorded with --save-replay."""

import argparse

from dexmani_policy.evaluation import CAMERA_MODALITIES, EXPORT_MODALITIES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--eval-seed", required=True, type=int, help="Evaluation seed in result_details.json")
    parser.add_argument("--episode-index", required=True, type=int, help="Zero-based episode index within that seed")

    parser.add_argument("--width", type=int, help="Render width (default: 640)")
    parser.add_argument("--height", type=int, help="Render height (default: 480)")
    parser.add_argument("--cameras", nargs="+", help="Camera names (default: all task views)")
    parser.add_argument(
        "--modalities",
        nargs="+",
        help=f"Available: {' '.join(EXPORT_MODALITIES)}. Default: {' '.join(CAMERA_MODALITIES)}",
    )
    parser.add_argument("--frame-stride", type=int, help="Keyframe interval in control steps (default: 10)")

    output = parser.add_mutually_exclusive_group()
    output.add_argument("--fps", type=float, help="Override video playback rate")
    output.add_argument("--rrd", action="store_true", help="Save keyframes to frames.rrd for Rerun (no video)")
    parser.add_argument(
        "--output-dir", help="Empty export directory. Defaults to a per-episode directory under EVAL_DIR/exports."
    )
    args = parser.parse_args()

    from dexmani_policy.evaluation.replay import replay_episode

    print(replay_episode(**vars(args)))


if __name__ == "__main__":
    main()
