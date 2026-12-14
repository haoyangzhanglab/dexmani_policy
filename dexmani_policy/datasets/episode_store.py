from collections.abc import Sequence
from math import prod
from pathlib import Path

import numpy as np
import zarr

from dexmani_policy.common.observations import POINT_CLOUD_FIELDS, frame_dtype, validate_frame_array, validate_frames
from dexmani_policy.common.validation import positive_int


class EpisodeStore:
    """Read selected fields from a local Zarr 2 demonstration store."""

    def __init__(self, zarr_path, *, keys, pc_dim=None, point_cloud_key="point_cloud"):
        if pc_dim not in (None, 3, 6):
            raise ValueError("Point clouds require XYZ or XYZRGB")
        if point_cloud_key not in ("point_cloud", "point_cloud_dense"):
            raise ValueError(f"Unknown point cloud field: {point_cloud_key}")
        self.path = str(Path(zarr_path).expanduser().resolve())
        group = zarr.open_group(self.path, mode="r")
        self.attrs = group.attrs.asdict()
        self.meta = group["meta"]
        ends = self.meta["episode_ends"][:]
        if ends.ndim != 1 or not ends.size or ends.dtype.kind not in "iu":
            raise ValueError("episode_ends must be a nonempty vector of integers")
        self.episode_ends = ends.astype(np.int64, copy=False)
        self.episode_starts = np.r_[0, self.episode_ends[:-1]]
        self.episode_lengths = self.episode_ends - self.episode_starts
        if np.any(self.episode_lengths <= 0):
            raise ValueError("Episode boundaries must be positive and strictly increasing")

        self.episode_ids: Sequence[int | str]
        if self.attrs.get("format") == "dexmani.real.canonical":
            sources = self.attrs["source_episodes"]
            if not isinstance(sources, list) or len(sources) != len(ends) or not all(
                isinstance(s, str) and s for s in sources
            ):
                raise ValueError("source_episodes must identify every real demonstration segment")
            self.episode_ids = sources
        elif "episode_seeds" in self.meta:
            seeds = self.meta["episode_seeds"][:]
            if seeds.shape != ends.shape or seeds.dtype.kind not in "iu":
                raise ValueError("episode_seeds must contain one integer per episode")
            self.episode_ids = seeds.tolist()
        else:
            # DexJoCo exports episodes in their original episode_index order.
            self.episode_ids = range(len(ends))

        fields = group["data"]
        self.data = {key: fields[point_cloud_key if key == "point_cloud" else key] for key in keys}
        if "point_cloud" in self.data and point_cloud_key != "point_cloud":
            processing = self.attrs["data_processing"]
            processing["point_cloud"] = processing[point_cloud_key]
        self.frame_shapes = {}
        for key, array in self.data.items():
            width = pc_dim if key in POINT_CLOUD_FIELDS else None
            validate_frame_array(key, array, width=width)
            if array.shape[0] != ends[-1]:
                raise ValueError(f"{key} must have {ends[-1]} frames, got {array.shape[0]}")
            self.frame_shapes[key] = array.shape[1:] if width is None else (array.shape[1], width)

    def __getitem__(self, key):
        return self.data[key]

    def check_task(self, task_name):
        if self.attrs["task_name"] != task_name:
            raise ValueError(f"Dataset task mismatch: dataset={self.attrs['task_name']}, config={task_name}")

    def split(
        self, *, seed: int = 42,
        max_train_episodes: int | None = None, val_episodes: int = 0, val_after_train: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Split source demonstrations once and keep every segment of a source together."""
        sources = list(dict.fromkeys(self.episode_ids))
        if type(val_episodes) is not int or not 0 <= val_episodes < len(sources):
            raise ValueError("val_episodes must be a nonnegative integer leaving at least one training source")
        available = len(sources) - val_episodes
        train_count = available
        if max_train_episodes is not None:
            train_count = min(available, positive_int(max_train_episodes, "max_train_episodes"))

        order = np.random.default_rng(seed).permutation(len(sources))
        # VQ selection follows the fitting subset. Policy validation stays at the end.
        val_start = train_count if val_after_train else available
        train = {sources[i] for i in order[:train_count]}
        val = {sources[i] for i in order[val_start:val_start + val_episodes]}
        train_mask = np.array([source in train for source in self.episode_ids])
        val_mask = np.array([source in val for source in self.episode_ids])
        return train_mask, val_mask, {"train_episode_ids": sorted(train), "val_episode_ids": sorted(val)}

    def read_episodes(self, key, episode_mask):
        """Pack a split once, before DataLoader workers fork. Windows use independent gathers."""
        count = self.episode_lengths[episode_mask].sum()
        values = np.empty((count, *self.frame_shapes[key]), dtype=frame_dtype(key))
        # Group small adjacent chunks into ~8 MiB reads without crossing split boundaries.
        array = self[key]
        chunk_bytes = array.chunks[0] * prod(array.shape[1:]) * array.dtype.itemsize
        chunks_per_read = max(1, (8 << 20) // chunk_bytes)
        start = 0
        for block in self.iter_chunks(key, episode_mask, chunks_per_read=chunks_per_read):
            values[start:start + len(block)] = block
            start += len(block)
        return values

    def read_rows(self, key, rows):
        """Gather image, point or label windows with one read per touched Zarr chunk."""
        array = self[key]
        shape = self.frame_shapes[key]
        flat = rows.ravel()
        if not flat.size:
            return np.empty(rows.shape + shape, dtype=frame_dtype(key))
        if np.all(np.diff(flat) == 1):
            return self.read_chunk(key, flat[0], flat[-1] + 1).reshape(rows.shape + shape)

        output = np.empty((flat.size, *shape), dtype=frame_dtype(key))
        order = flat.argsort()
        chunks = flat[order] // array.chunks[0]
        for positions in np.split(order, np.flatnonzero(np.diff(chunks)) + 1):
            selected = flat[positions]
            first = selected[0]
            block = array[first:selected[-1] + 1, ..., :shape[-1]]
            output[positions] = block[selected - first]
        validate_frames(key, output, flat)
        return output.reshape(rows.shape + shape)

    def read_chunk(self, key, start, stop):
        data = self[key][start:stop, ..., :self.frame_shapes[key][-1]]
        values = np.asarray(data, dtype=frame_dtype(key), order="C")
        validate_frames(key, values, range(start, stop))
        return values

    def iter_chunks(self, key, episode_mask, *, chunks_per_read=1):
        """Stream selected spans. Normalization consumes one storage chunk at a time."""
        step = self[key].chunks[0] * chunks_per_read
        edges = np.flatnonzero(np.diff(episode_mask, prepend=False, append=False))
        spans = np.r_[0, self.episode_ends][edges].reshape(-1, 2)
        for start, end in spans.tolist():
            while start < end:
                stop = min(end, (start // step + 1) * step)
                yield self.read_chunk(key, start, stop)
                start = stop
