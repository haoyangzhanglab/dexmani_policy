from pathlib import Path

import numpy as np
import zarr

from dexmani_policy.common.config import (
    FIXED_OBSERVATION_SHAPES,
    POINT_CLOUD_FIELDS,
    InvalidObservationError,
    validate_observation_shape,
    validate_point_cloud,
)


class EpisodeStore:
    """Read-only arrays from a local Zarr 2 directory."""

    def __init__(self, zarr_path, *, keys, pc_dim=None, point_cloud_key="point_cloud"):
        if point_cloud_key not in ("point_cloud", "point_cloud_dense"):
            raise ValueError(f"point_cloud_key must be point_cloud or point_cloud_dense, got {point_cloud_key!r}")
        self.path = str(Path(zarr_path).expanduser().resolve())
        group = zarr.open_group(zarr.DirectoryStore(self.path), mode="r")
        fields = group["data"]
        self.data = {key: fields[point_cloud_key if key == "point_cloud" else key] for key in keys}
        self.attrs = dict(group.attrs)
        if "point_cloud" in self.data and point_cloud_key != "point_cloud":
            processing = self.attrs["data_processing"]
            processing["point_cloud"] = processing[point_cloud_key]
        self.meta = group["meta"]
        ends = np.asarray(self.meta["episode_ends"])
        if (
            ends.ndim != 1
            or ends.size == 0
            or ends.dtype.kind not in "iu"
            or ends[0] <= 0
            or np.any(ends[1:] <= ends[:-1])
        ):
            raise ValueError(
                "episode_ends must be nonempty 1D positive, strictly increasing integers (not bool)"
            )
        for key, values in self.data.items():
            shape = values.shape
            if values.dtype.kind not in "uif":
                raise ValueError(f"{self.path}: data/{key} requires a real numeric dtype, got {values.dtype}")
            if not shape or shape[0] != ends[-1]:
                raise ValueError(
                    f"Data field {key!r}: shape={shape}, expected time dimension {ends[-1]}"
                )
            validate_observation_shape(key, shape[1:], width=pc_dim if key in POINT_CLOUD_FIELDS else None)
            if key == "rgb" and values.dtype != np.uint8:
                raise ValueError("Stored RGB must have dtype uint8")
            if key in FIXED_OBSERVATION_SHAPES and values.dtype.kind != "f":
                raise ValueError(f"Stored {key} must be floating point; observations are read as FP32")
        self.episode_ends = ends.astype(np.int64, copy=False)
        self.episode_starts = np.r_[0, self.episode_ends[:-1]]
        self.episode_lengths = self.episode_ends - self.episode_starts
        if self.attrs.get("format") == "dexmani.real.canonical":
            sources = self.attrs.get("source_episodes")
            if (
                not isinstance(sources, list) or len(sources) != self.n_episodes
                or any(not isinstance(source, str) or not source for source in sources)
            ):
                raise ValueError(f"{self.path}: source_episodes must identify every Real segment")
            self.episode_groups = sources
        else:
            self.episode_groups = list(range(self.n_episodes))

    def read_rows(self, key, start, stop, columns):
        tail = () if columns is None else (Ellipsis, columns)
        return self[key].get_basic_selection((slice(start, stop), *tail))

    def read_dtype(self, key):
        dtype = self[key].dtype
        return np.float32 if dtype.kind == "f" or key in POINT_CLOUD_FIELDS else dtype

    def read_rows_by_chunk(self, key: str, rows: np.ndarray, *, columns: slice | None = None) -> np.ndarray:
        """Read nonempty window rows in chunk order and restore the original window layout."""
        flat = rows.ravel()
        # An unpadded, contiguous window can go straight from Zarr into its final layout.
        first, stop = flat[0], int(flat[-1]) + 1
        if stop - int(first) == flat.size and np.all(np.diff(flat) == 1):
            block = self.read_validated_chunk(key, first, stop, columns=columns)
            return block.reshape(rows.shape + block.shape[1:])

        arr = self[key]
        frame_shape = arr.shape[1:]
        if columns is not None:
            frame_shape = (*frame_shape[:-1], len(range(frame_shape[-1])[columns]))
        output = np.empty((rows.size, *frame_shape), dtype=self.read_dtype(key))

        order = flat.argsort()
        chunks = flat[order] // arr.chunks[0]
        boundaries = np.flatnonzero(chunks[1:] != chunks[:-1]) + 1
        for positions in np.split(order, boundaries):
            selected = flat[positions]
            first = selected[0]
            block = self.read_rows(key, first, int(selected[-1]) + 1, columns)
            output[positions] = block[selected - first]
        self.validate_rows(key, output, flat, columns)
        return output.reshape(rows.shape + frame_shape)

    def iter_validated_chunks(self, key, *, episode_mask, columns=None):
        step = self[key].chunks[0]
        # Merge adjacent episodes, then bound reads by both selected spans and chunks.
        edges = np.flatnonzero(np.diff(episode_mask, prepend=False, append=False))
        spans = np.r_[0, self.episode_ends][edges].reshape(-1, 2)
        for start, end in spans.tolist():
            while start < end:
                stop = min(end, (start // step + 1) * step)
                yield self.read_validated_chunk(key, start, stop, columns=columns)
                start = stop

    def read_action_frames(self, key, episode_mask, *, start_dim=0) -> np.ndarray:
        """Pack selected episodes in source order without materializing overlapping windows."""
        _, width = self[key].shape
        count = self.episode_lengths[episode_mask].sum()
        actions = np.empty((count, width - start_dim), dtype=np.float32)
        cursor = 0
        for chunk in self.iter_validated_chunks(key, episode_mask=episode_mask, columns=slice(start_dim, None)):
            actions[cursor:cursor + len(chunk)] = chunk
            cursor += len(chunk)
        return actions

    def read_validated_chunk(self, key: str, start: int, stop: int, *, columns: slice | None = None) -> np.ndarray:
        values = np.asarray(self.read_rows(key, start, stop, columns), dtype=self.read_dtype(key), order="C")
        self.validate_rows(key, values, range(start, stop), columns)
        return values

    def validate_rows(self, key, values, rows, columns):
        def describe_frame(frame):
            row = rows[frame]
            episode = self.episode_ends.searchsorted(row, side="right")
            return (
                f"path={self.path}, episode={episode}, source={self.episode_groups[episode]!r}, "
                f"row={row}"
            )

        if key in POINT_CLOUD_FIELDS:
            validate_point_cloud(key, values, describe_frame=describe_frame)
            return
        if values.dtype.kind != "f":
            return
        finite = np.isfinite(values)
        if not finite.all():
            frame, *channel = map(int, np.unravel_index(finite.argmin(), finite.shape))
            if columns is not None:
                channel[-1] = range(self[key].shape[-1])[columns][channel[-1]]
            raise InvalidObservationError(
                f"Nonfinite data: field={key}, {describe_frame(frame)}, channel={tuple(channel)}"
            )

    @property
    def n_episodes(self):
        return len(self.episode_ends)

    def source_groups(self, episode_mask=None):
        return {
            source for index, source in enumerate(self.episode_groups)
            if episode_mask is None or episode_mask[index]
        }

    def __getitem__(self, key):
        return self.data[key]
