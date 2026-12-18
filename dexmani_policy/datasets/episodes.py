from collections.abc import Sequence
from math import prod
from pathlib import Path

import numpy as np
import zarr

from dexmani_policy.common.observations import POINT_CLOUD_FIELDS, frame_dtype, validate_frame_array, validate_frames


def source_episode_ids(attrs, meta, count: int) -> Sequence[int | str]:
    """Identify the original demonstration for each stored episode or real-world segment."""
    if attrs.get("format") == "dexmani.real.canonical":
        sources = attrs["source_episodes"]
        if len(sources) != count or not all(isinstance(source, str) and source for source in sources):
            raise ValueError("source_episodes must identify every real demonstration segment")
        return sources
    if "episode_seeds" in meta:
        seeds = meta["episode_seeds"][:]
        if seeds.shape != (count,) or seeds.dtype.kind not in "iu":
            raise ValueError("episode_seeds must contain one integer per episode")
        return seeds.tolist()
    if attrs.get("action_space") == "joint":
        raise ValueError("DexManiSim requires meta/episode_seeds to identify training scenes")
    # DexJoCo preserves the original episode_index order.
    return range(count)


class EpisodeStore:
    """Read selected fields from a local Zarr 2 demonstration store."""

    def __init__(self, zarr_path, *, keys, pc_dim=None, point_cloud_key="point_cloud"):
        if pc_dim not in (None, 3, 6):
            raise ValueError("Point clouds require XYZ or XYZRGB")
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

        self.episode_ids = source_episode_ids(self.attrs, self.meta, len(ends))

        self.arrays = group["data"]
        self.data = {}
        self.frame_shapes = {}
        for key in keys:
            source = point_cloud_key if key == "point_cloud" else key
            if source != key:
                processing = self.attrs["data_processing"]
                processing[key] = processing[source]
            array = self.data[key] = self.arrays[source]
            width = pc_dim if key in POINT_CLOUD_FIELDS else None
            validate_frame_array(key, array, width=width)
            if array.shape[0] != ends[-1]:
                raise ValueError(f"{key} must have {ends[-1]} frames, got {array.shape[0]}")
            self.frame_shapes[key] = array.shape[1:] if width is None else (array.shape[1], width)

        if "rgb" in self.data:
            processing = self.attrs.get("data_processing") or {}
            size = processing.get("rgb", {}).get("size")
            if size is not None and tuple(size) != self.frame_shapes["rgb"][:2]:
                raise ValueError(f"RGB shape {self.frame_shapes['rgb']} disagrees with camera size {size}")

    def validate_task(self, task_name):
        if self.attrs["task_name"] != task_name:
            raise ValueError(f"Dataset task mismatch: dataset={self.attrs['task_name']}, config={task_name}")

    def episode_ranges(self, mask):
        """Keep each selected segment in storage order, including repeated source IDs."""
        return [
            [self.episode_ids[i], int(self.episode_starts[i]), int(self.episode_ends[i])]
            for i in np.flatnonzero(mask).tolist()
        ]

    def split(
        self, *, seed: int, max_train_episodes: int | None, val_episodes: int, val_after_train: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Split source demonstrations once and keep every segment of a source together."""
        sources = list(dict.fromkeys(self.episode_ids))
        available = len(sources) - val_episodes
        train_count = available if max_train_episodes is None else min(available, max_train_episodes)
        if val_episodes < 0 or train_count < 1:
            raise ValueError("The split needs at least one training source and nonnegative val_episodes")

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
        array = self.data[key]
        chunk_bytes = array.chunks[0] * prod(array.shape[1:]) * array.dtype.itemsize
        chunks_per_read = max(1, (8 << 20) // chunk_bytes)
        start = 0
        for block in self.iter_chunks(key, episode_mask, chunks_per_read=chunks_per_read):
            values[start:start + len(block)] = block
            start += len(block)
        return values

    def read_rows(self, key, rows):
        """Gather image, point or label windows with one read per touched Zarr chunk."""
        flat = rows.ravel()
        shape = self.frame_shapes[key]
        if np.all(np.diff(flat) == 1):
            return self.read_chunk(key, flat[0], flat[-1] + 1).reshape(rows.shape + shape)

        array = self.data[key]
        output = np.empty((flat.size, *shape), dtype=frame_dtype(key))
        chunk_size = array.chunks[0]
        chunks, offsets = np.divmod(flat, chunk_size)
        order = chunks.argsort()
        for positions in np.split(order, np.flatnonzero(np.diff(chunks[order])) + 1):
            # A whole-chunk read lets Zarr decompress directly into the block.
            start = chunks[positions[0]] * chunk_size
            block = array[start:start + chunk_size][..., :shape[-1]]
            for i in positions:
                output[i] = block[offsets[i]]
        validate_frames(key, output)
        return output.reshape(rows.shape + shape)

    def read_chunk(self, key, start, stop):
        data = self.data[key][start:stop, ..., :self.frame_shapes[key][-1]]
        values = np.asarray(data, dtype=frame_dtype(key), order="C")
        validate_frames(key, values)
        return values

    def iter_chunks(self, key, episode_mask, *, chunks_per_read=1):
        """Stream selected spans. Normalization consumes one storage chunk at a time."""
        step = self.data[key].chunks[0] * chunks_per_read
        edges = np.flatnonzero(np.diff(episode_mask, prepend=False, append=False))
        spans = np.r_[0, self.episode_ends][edges].reshape(-1, 2)
        for start, end in spans.tolist():
            while start < end:
                stop = min(end, (start // step + 1) * step)
                yield self.read_chunk(key, start, stop)
                start = stop
