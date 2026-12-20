from itertools import groupby
from math import prod
from pathlib import Path

import numpy as np
import zarr

from dexmani_policy.common.observations import POINT_CLOUD_FIELDS, frame_dtype, validate_frame_array, validate_frames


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

        self.source_ranges = None
        if self.attrs.get("format") == "dexmani.real.canonical":
            sources = self.attrs["source_metadata"]
            self.episode_ids = [sources[name]["episode_id"] for name in self.attrs["source_episodes"]]
            if len(self.episode_ids) != len(ends) or not all(isinstance(uid, str) and uid for uid in self.episode_ids):
                raise ValueError("Every real segment requires a Raw episode ID")
            ranges = np.asarray(self.attrs["source_row_ranges"])
            if (ranges.shape != (len(ends), 2) or ranges.dtype.kind not in "iu"
                    or (ranges[:, 0] < 0).any() or (ranges[:, 1] <= ranges[:, 0]).any()
                    or not np.array_equal(ranges[:, 1] - ranges[:, 0], self.episode_lengths)):
                raise ValueError("Raw row ranges disagree with episode lengths")
            self.source_ranges = ranges.tolist()
            if set(self.episode_ids).intersection(self.attrs.get("holdout_ids", ())):
                raise ValueError("Training store contains a fixed holdout source")
        elif "episode_seeds" in self.meta:
            seeds = self.meta["episode_seeds"][:]
            if seeds.shape != ends.shape or seeds.dtype.kind not in "iu":
                raise ValueError("episode_seeds must contain one integer per episode")
            self.episode_ids = seeds.tolist()
        elif self.attrs.get("action_space") == "joint":
            raise ValueError("DexManiSim requires meta/episode_seeds to identify training scenes")
        else:
            self.episode_ids = range(len(ends))  # DexJoCo preserves the original episode_index order.

        fields = group["data"]
        self.data = {}
        self.frame_shapes = {}
        for key in keys:
            source = point_cloud_key if key == "point_cloud" else key
            if source != key:
                processing = self.attrs["data_processing"]
                processing[key] = processing[source]
            array = self.data[key] = fields[source]
            width = pc_dim if key in POINT_CLOUD_FIELDS else None
            validate_frame_array(key, array, width=width)
            if array.shape[0] != ends[-1]:
                raise ValueError(f"{key} must have {ends[-1]} frames, got {array.shape[0]}")
            self.frame_shapes[key] = array.shape[1:] if width is None else (array.shape[1], width)

        if "rgb" in self.data:
            rgb = (self.attrs.get("data_processing") or {}).get("rgb", {})
            if self.source_ranges is not None:
                held = "object_pointcloud" in self.data and "point_cloud" not in self.data
                expected = "hoi_camera_sequence" if held else "camera_sequence"
                if rgb.get("source") != expected:
                    raise ValueError(f"RGB source must be {expected}. Export the model's input fields together.")
            size = rgb.get("size")
            if size is not None and tuple(size) != self.frame_shapes["rgb"][:2]:
                raise ValueError(f"RGB shape {self.frame_shapes['rgb']} disagrees with camera size {size}")

    def validate_task(self, task_name):
        if self.attrs["task_name"] != task_name:
            raise ValueError(f"Dataset task mismatch: dataset={self.attrs['task_name']}, config={task_name}")

    def episode_ranges(self, mask):
        """Keep each selected segment in storage order, including repeated source IDs."""
        if self.source_ranges is not None:
            return [[self.episode_ids[i], *self.source_ranges[i]] for i in np.flatnonzero(mask)]
        return [
            [self.episode_ids[i], int(self.episode_starts[i]), int(self.episode_ends[i])]
            for i in np.flatnonzero(mask).tolist()
        ]

    def split(
        self, *, seed: int, max_train_episodes: int | None, val_episodes: int, val_after_train: bool = False,
        min_frames: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Split source demonstrations once and keep every segment of a source together."""
        order = list(dict.fromkeys(self.episode_ids))
        if self.source_ranges is not None:
            order.sort()  # Real UUIDs do not depend on export order or directory names.
            if "supervision" not in self.attrs:
                raise ValueError("Real pretraining requires the policy's action-supervised Zarr")
        np.random.default_rng(seed).shuffle(order)
        usable = self.episode_lengths >= min_frames
        eligible = {uid for uid, ok in zip(self.episode_ids, usable) if ok}
        count = len(eligible) if val_after_train else len(order)
        limit = count if max_train_episodes is None else max_train_episodes
        if not 0 <= val_episodes < count or limit < 1:
            raise ValueError(f"Need a training source after reserving {val_episodes} of {count} sources")

        if val_after_train:
            # XHand selects its codebook on the next usable sources after fitting.
            pool = [uid for uid in order if uid in eligible]
            fit = min(count - val_episodes, limit)
            train = set(pool[:fit])
            val = set(pool[fit:fit + val_episodes])
        else:
            # Reserve policy validation before filtering short segments.
            split = count - val_episodes
            val = set(order[split:])
            pool = [uid for uid in order[:split] if uid in eligible]
            train = set(pool[:limit])
        if not train:
            raise ValueError(f"No usable training source (min_frames={min_frames})")
        if val and val.isdisjoint(eligible):
            raise ValueError(f"No usable validation source (min_frames={min_frames})")
        train_mask = usable & np.array([source in train for source in self.episode_ids])
        val_mask = usable & np.array([source in val for source in self.episode_ids])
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
        for chunk, positions in groupby(chunks.argsort(), key=chunks.__getitem__):
            start = chunk * chunk_size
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
