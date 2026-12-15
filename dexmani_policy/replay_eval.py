"""Replay the recorded controls of one evaluation episode and export calibrated sensor data."""

import argparse
from pathlib import Path

from dexmani_policy.evaluation.frame_export import EXPORT_MODALITIES
from dexmani_policy.evaluation.replay import replay_episode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--eval-dir", required=True, type=Path)
    parser.add_argument("--eval-seed", required=True, type=int, help="Evaluation seed in result_details.json")
    parser.add_argument("--episode-index", required=True, type=int, help="Zero-based episode index within that seed")
    parser.add_argument("--width", type=int, help="Render width (default: 640)")
    parser.add_argument("--height", type=int, help="Render height (default: 480)")
    parser.add_argument("--cameras", nargs="+", help="Camera names (default: all task views)")
    parser.add_argument("--modalities", nargs="+", choices=EXPORT_MODALITIES,
                        help="Default: rgb depth point_cloud")
    parser.add_argument("--frame-stride", type=int, help="Keyframe interval in control steps (default: 10)")
    parser.add_argument("--fps", type=float, help="Override video playback rate")
    parser.add_argument("--output-dir", type=Path,
                        help="Empty export directory. Defaults to a per-episode directory under EVAL_DIR/exports.")
    print(replay_episode(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
