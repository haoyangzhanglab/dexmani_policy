from contextlib import contextmanager
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from dexmani_policy.common.io_util import cleanup_on_exit


@contextmanager
def open_video(path: Path, fps: float, width: int, height: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = iio.imopen(path, "w", plugin="pyav")
    with cleanup_on_exit(writer.close):
        writer.init_video_stream("libx264", fps=float(fps), pixel_format="yuv444p" if width % 2 or height % 2 else "yuv420p")
        yield writer


def save_episode_video(frames: np.ndarray | None, fps: float, path: Path) -> None:
    if frames is None or len(frames) == 0:
        raise ValueError(f"No video frames for {path}")
    _, height, width, _ = frames.shape
    with open_video(path, fps, width, height) as writer:
        for frame in frames:
            writer.write_frame(frame)
