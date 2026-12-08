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

    def __init__(self, zarr_path, *, keys, pc_dim=None):
        self.path = str(Path(zarr_path).expanduser().resolve())
        group = zarr.open_group(zarr.DirectoryStore(self.path), mode="r")
        fields = group["data"]
        self.data = {key: fields[key] for key in keys}
        self.attrs = dict(group.attrs)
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
            if values.dtype.kind not in "buif":
                raise ValueError(f"Data field {key!r} must be real numeric, got {values.dtype}")
            if not shape or shape[0] != ends[-1]:
                raise ValueError(
                    f"Data field {key!r}: shape={shape}, expected time dimension {ends[-1]}"
                )
            try:
                validate_observation_shape(key, shape[1:], width=pc_dim if key in POINT_CLOUD_FIELDS else None)
            except InvalidObservationError as exc:
                raise InvalidObservationError(f"{self.path}: {exc}") from exc
            if key == "rgb" and values.dtype != np.uint8:
                raise ValueError("Stored RGB must have dtype uint8")
            if key in FIXED_OBSERVATION_SHAPES and values.dtype.kind != "f":
                raise ValueError(f"Stored {key} must be floating point; observations are read as FP32")
        self.episode_ends = ends.astype(np.int64, copy=False)
        if self.attrs.get("format") == "dexmani.real.canonical":
            sources = self.attrs.get("source_episodes")
            if (
                not isinstance(sources, list) or len(sources) != self.n_episodes
                or any(not isinstance(source, str) or not source for source in sources)
            ):
                raise ValueError(f"{self.path}: source_episodes must identify every Real segment")
            self.episode_groups = sources
        else:
            # Current simulation stores contain independent episodes.
            self.episode_groups = list(range(self.n_episodes))

    def read_chunk(self, key, start, stop, *, columns=None):
        arr = self[key]
        rows = slice(start, stop)
        selection = rows if columns is None else (rows,) + (slice(None),) * (arr.ndim - 2) + (columns,)
        return np.asarray(arr[selection], dtype=self._read_dtype(key))

    def _read_dtype(self, key):
        dtype = self[key].dtype
        return np.float32 if dtype.kind == "f" or key in POINT_CLOUD_FIELDS else dtype

    def read_rows_by_chunk(self, key, rows, *, columns=None):
        arr = self[key]
        dtype = self._read_dtype(key)
        tail = () if columns is None else (Ellipsis, columns)
        flat = rows.ravel()
        # An unpadded, contiguous window can go straight from Zarr into its final layout.
        if flat.size:
            first, stop = flat[0], int(flat[-1]) + 1
            if stop - int(first) == flat.size and np.all(np.diff(flat) == 1):
                values = arr.get_orthogonal_selection((slice(first, stop), *tail))
                return np.asarray(values, dtype=dtype, order="C").reshape(rows.shape + values.shape[1:])

        # Infer the selected frame shape without reading a Zarr chunk, including for empty batches.
        template = np.empty((0, *arr.shape[1:]), dtype=dtype)
        frame_shape = template[(slice(None), *tail)].shape[1:]
        output = np.empty((rows.size, *frame_shape), dtype=dtype)

        order = flat.argsort()
        sorted_rows = flat[order]
        _, counts = np.unique(sorted_rows // arr.chunks[0], return_counts=True)
        start = 0
        for stop in counts.cumsum():
            selected = sorted_rows[start:stop]
            first = selected[0]
            block = arr.get_orthogonal_selection((slice(first, int(selected[-1]) + 1), *tail))
            output[order[start:stop]] = block[selected - first]
            start = stop
        return output.reshape(rows.shape + frame_shape)

    def iter_chunks(self, key, *, episode_mask, columns=None):
        step = self[key].chunks[0]
        # Merge adjacent episodes, then bound reads by both selected spans and chunks.
        edges = np.flatnonzero(np.diff(episode_mask, prepend=False, append=False))
        spans = np.r_[0, self.episode_ends][edges].reshape(-1, 2)
        for start, end in spans.tolist():
            while start < end:
                stop = min(end, (start // step + 1) * step)
                yield start, self.read_chunk(key, start, stop, columns=columns)
                start = stop

    def iter_validated_chunks(self, key, *, episode_mask, columns=None):
        if key == "rgb":  # uint8 RGB is checked from metadata.
            return
        for start, values in self.iter_chunks(key, episode_mask=episode_mask, columns=columns):
            self.validate_chunk(key, start, values, columns=columns)
            yield values

    def validate_fields(self, fields: dict[str, slice | None], episode_mask: np.ndarray) -> None:
        for key, columns in fields.items():
            for _ in self.iter_validated_chunks(key, episode_mask=episode_mask, columns=columns):
                pass

    def validate_chunk(self, key: str, start: int, values: np.ndarray, *, columns: slice | None = None) -> None:
        def describe_frame(frame):
            row = start + frame
            episode = self.episode_ends.searchsorted(row, side="right")
            return (
                f"path={self.path}, episode={episode}, source={self.episode_groups[episode]!r}, "
                f"row={row}, rows=[{start},{start + len(values)})"
            )

        if key in POINT_CLOUD_FIELDS:
            validate_point_cloud(key, values, describe_frame=describe_frame)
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

    def keys(self):
        return self.data.keys()

    def __getitem__(self, key):
        return self.data[key]
