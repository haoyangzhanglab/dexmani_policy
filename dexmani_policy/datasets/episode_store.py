from itertools import compress
from pathlib import Path

import numpy as np
import zarr

from dexmani_policy.common.config import (
    POINT_CLOUD_FIELDS,
    InvalidObservationError,
    validate_observation_shape,
    validate_point_cloud,
)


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

        self.n_episodes = len(ends)
        if self.attrs.get("format") == "dexmani.real.canonical":
            sources = self.attrs["source_episodes"]
            if not isinstance(sources, list) or len(sources) != self.n_episodes or not all(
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
            self.episode_ids = range(self.n_episodes)

        fields = group["data"]
        self.data = {key: fields[point_cloud_key if key == "point_cloud" else key] for key in keys}
        if "point_cloud" in self.data and point_cloud_key != "point_cloud":
            processing = self.attrs["data_processing"]
            processing["point_cloud"] = processing[point_cloud_key]
        self.frame_shapes = {}
        for key, array in self.data.items():
            if array.shape[0] != ends[-1]:
                raise ValueError(f"{key} must have {ends[-1]} frames, got {array.shape[0]}")
            if key == "rgb" and array.dtype != np.uint8:
                raise ValueError("Stored RGB must have dtype uint8")
            if array.dtype.kind not in "uif":
                raise ValueError(f"{key} must contain real numeric values")
            shape = array.shape[1:]
            width = pc_dim if key in POINT_CLOUD_FIELDS else None
            validate_observation_shape(key, shape, width=width)
            self.frame_shapes[key] = shape if width is None else (shape[0], width)

    def __getitem__(self, key):
        return self.data[key]

    def source_groups(self, episode_mask=None):
        return set(self.episode_ids if episode_mask is None else compress(self.episode_ids, episode_mask))

    def read_vectors(self, key, rows, *, start_dim=0):
        """Load selected action or state frames once, in episode order."""
        values = self[key].oindex[rows, start_dim:].astype(np.float32, copy=False)
        self.validate_rows(key, values, rows, start_dim)
        return values

    def read_rows_by_chunk(self, key, rows):
        """Gather image, point or label windows with one read per touched Zarr chunk."""
        array = self[key]
        shape = self.frame_shapes[key]
        flat = rows.ravel()
        dtype = np.uint8 if key == "rgb" else np.float32
        if not flat.size:
            return np.empty(rows.shape + shape, dtype=dtype)
        if np.all(np.diff(flat) == 1):
            return self.read_chunk(key, flat[0], flat[-1] + 1).reshape(rows.shape + shape)

        output = np.empty((flat.size, *shape), dtype=dtype)
        order = flat.argsort()
        chunks = flat[order] // array.chunks[0]
        for positions in np.split(order, np.flatnonzero(np.diff(chunks)) + 1):
            selected = flat[positions]
            first = selected[0]
            block = array[first:selected[-1] + 1, ..., :shape[-1]]
            output[positions] = block[selected - first]
        self.validate_rows(key, output, flat)
        return output.reshape(rows.shape + shape)

    def read_chunk(self, key, start, stop):
        data = self[key][start:stop, ..., :self.frame_shapes[key][-1]]
        values = np.asarray(data, dtype=np.uint8 if key == "rgb" else np.float32, order="C")
        self.validate_rows(key, values, range(start, stop))
        return values

    def iter_chunks(self, key, episode_mask):
        """Stream only training spans, keeping point-cloud statistics bounded by chunk size."""
        step = self[key].chunks[0]
        edges = np.flatnonzero(np.diff(episode_mask, prepend=False, append=False))
        spans = np.r_[0, self.episode_ends][edges].reshape(-1, 2)
        for start, end in spans.tolist():
            while start < end:
                stop = min(end, (start // step + 1) * step)
                yield self.read_chunk(key, start, stop)
                start = stop

    def validate_rows(self, key, values, rows, start_dim=0):
        def describe_frame(frame):
            row = rows[frame]
            episode = self.episode_ends.searchsorted(row, side="right")
            return f"path={self.path}, episode={episode}, source={self.episode_ids[episode]!r}, row={row}"

        if key in POINT_CLOUD_FIELDS:
            validate_point_cloud(key, values, describe_frame=describe_frame)
        elif key != "rgb":
            finite = np.isfinite(values)
            if not finite.all():
                frame, *channel = map(int, np.unravel_index(finite.argmin(), finite.shape))
                channel[-1] += start_dim
                raise InvalidObservationError(f"Nonfinite {key}: {describe_frame(frame)}, channel={tuple(channel)}")
