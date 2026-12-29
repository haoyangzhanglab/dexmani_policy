"""Read and partition demonstration sources without splitting related segments."""

from collections.abc import Iterable, Iterator
from itertools import groupby
from math import prod
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from numpy.typing import NDArray

from dexmani_policy.common.observations import (
    POINT_CLOUD_FIELDS,
    frame_dtype,
    resolve_pc_dim,
    validate_frame_array,
    validate_frames,
)


class EpisodeStore:
    """Read selected fields from a local Zarr 2 demonstration store."""

    def __init__(
        self,
        zarr_path: str | Path,
        *,
        keys: Iterable[str],
        pc_dim: int | None = None,
        point_cloud_key: str | None = None,
        xyz_only: bool = False,
    ) -> None:
        self.path = str(Path(zarr_path).expanduser().resolve())
        group = zarr.open_group(self.path, mode="r")
        self.attrs = group.attrs.asdict()
        self.meta = group["meta"]
        self.episode_offsets = np.concatenate(([0], self.meta["episode_ends"][:]), dtype=np.int64)
        self.episode_lengths = np.diff(self.episode_offsets)
        if not self.episode_lengths.size or np.any(self.episode_lengths <= 0):
            raise ValueError("Episode boundaries must be positive and strictly increasing")

        self.is_real = self.attrs.get("format") == "dexmani.real.canonical"
        self.episode_ids = self.read_sources()

        self.select_fields(group["data"], keys, point_cloud_key=point_cloud_key, pc_dim=pc_dim, xyz_only=xyz_only)

    def read_sources(self) -> list[str | int]:
        """Identify each source before splitting. Multiple real segments can share one Raw episode."""
        count = len(self.episode_lengths)
        if self.is_real:
            sources = self.attrs["source_metadata"]
            ids = [sources[name]["episode_id"] for name in self.attrs["source_episodes"]]
            if len(ids) != count or not all(isinstance(uid, str) and uid for uid in ids):
                raise ValueError("Every real segment requires a Raw episode ID")

            ranges = np.asarray(self.attrs["source_row_ranges"])
            if (
                ranges.shape != (count, 2)
                or ranges.dtype.kind not in "iu"
                or (ranges[:, 0] < 0).any()
                or not np.array_equal(ranges[:, 1] - ranges[:, 0], self.episode_lengths)
            ):
                raise ValueError("Raw row ranges disagree with episode lengths")
            if set(ids).intersection(self.attrs["holdout_ids"]):
                raise ValueError("Training store contains a fixed holdout source")
            return ids

        if self.attrs["action_space"] == "eef_rotvec":
            return list(range(count))  # DexJoCo preserves the original episode_index order.

        seeds = self.meta["episode_seeds"][:]
        if seeds.shape != (count,) or seeds.dtype.kind not in "iu":
            raise ValueError("episode_seeds must contain one integer per episode")
        return seeds.tolist()

    def select_fields(
        self,
        fields: zarr.Group,
        keys: Iterable[str],
        *,
        pc_dim: int | None,
        point_cloud_key: str | None,
        xyz_only: bool = False,
    ) -> None:
        """Resolve logical sensor names and channel widths without loading frame data."""
        num_frames = self.episode_offsets[-1]
        self.processing = self.attrs.get("data_processing", {}).copy()
        self.data: dict[str, zarr.Array] = {}
        self.frame_shapes: dict[str, tuple[int, ...]] = {}

        for key in keys:
            source = point_cloud_key if key == "point_cloud" and point_cloud_key is not None else key
            if source != key:
                self.processing[key] = self.processing[source]

            array = fields[source]
            self.data[key] = array
            validate_frame_array(key, array)
            if array.shape[0] != num_frames:
                raise ValueError(f"{key} must have {num_frames} frames, got {array.shape[0]}")

            shape = array.shape[1:]
            if key == "point_cloud":
                channels = resolve_pc_dim(shape[-1], pc_dim)
                shape = (shape[0], 3 if xyz_only else channels)
            elif key in POINT_CLOUD_FIELDS:
                shape = (shape[0], 3)
            self.frame_shapes[key] = shape

        if "rgb" in self.data and (self.is_real or "rgb" in self.processing):
            rgb = self.processing["rgb"]
            if self.is_real and rgb["source"] != "camera_sequence":
                raise ValueError("RGB source must be camera_sequence")
            size = rgb["size"]
            if tuple(size) != self.frame_shapes["rgb"][:2]:
                raise ValueError(f"RGB shape {self.frame_shapes['rgb']} disagrees with camera size {size}")

    def validate_task(self, task_name: str) -> None:
        if self.attrs["task_name"] != task_name:
            raise ValueError(f"Dataset task mismatch: dataset={self.attrs['task_name']}, config={task_name}")

    @property
    def dexjoco_group(self) -> str:
        return "rand_full" if self.attrs["randomize"] else "rand_obj"

    def episode_ranges(self, mask: NDArray[np.bool_] | None = None) -> list[list[str | int]]:
        """Keep each selected segment in storage order, including repeated source IDs."""
        selected = range(len(self.episode_ids)) if mask is None else np.flatnonzero(mask).tolist()
        if self.is_real:
            ranges = self.attrs["source_row_ranges"]
            return [[self.episode_ids[i], *ranges[i]] for i in selected]
        return [[self.episode_ids[i], *self.episode_offsets[i : i + 2].tolist()] for i in selected]

    def training_windows(self, mask: NDArray[np.bool_], count: int) -> dict[str, Any]:
        """Bind selected segments and their supervision to the checkpoint."""
        windows: dict[str, Any] = {"episodes": self.episode_ranges(mask), "num_windows": count}
        if not self.is_real:
            return windows

        attrs = self.attrs
        windows.update(supervision=attrs["supervision"], holdout_ids=sorted(attrs["holdout_ids"]))

        # Several segments may share the same Raw annotations.
        selected = (attrs["source_episodes"][i] for i in np.flatnonzero(mask))
        for name in dict.fromkeys(selected):
            source = attrs["source_metadata"][name]
            annotations = source.get("annotations", {})
            used = {key: value for key, value in annotations.items() if key in self.data}
            if used:
                windows.setdefault("annotations", {})[source["episode_id"]] = used
        return windows

    def split(
        self, data: dict[str, Any], min_frames: int
    ) -> tuple[NDArray[np.bool_], list[str | int], list[str | int]]:
        """Split source demonstrations once and keep every segment of a source together."""
        source_ids = list(dict.fromkeys(self.episode_ids))
        if self.is_real:
            source_ids.sort()  # Real UUIDs do not depend on export order or directory names.
            if self.attrs["supervision"] is None:
                raise ValueError("Real pretraining requires the policy's action-supervised Zarr")

        np.random.default_rng(data["seed"]).shuffle(source_ids)
        usable_segments = self.episode_lengths >= min_frames
        eligible_ids = {uid for uid, keep in zip(self.episode_ids, usable_segments) if keep}

        # Reserve whole sources before filtering so holdouts are independent of the policy window.
        val_start = len(source_ids) - data["val_episodes"]
        budget = data["max_train_episodes"]
        if not 0 < val_start <= len(source_ids) or (budget is not None and budget < 1):
            raise ValueError("Need at least one training source after reserving holdouts")

        train_ids = [uid for uid in source_ids[:val_start] if uid in eligible_ids][:budget]
        if not train_ids:
            raise ValueError(f"No usable training source (min_frames={min_frames})")

        train_mask = usable_segments & np.isin(self.episode_ids, train_ids)
        return train_mask, train_ids, source_ids[val_start:]

    def read_episodes(self, key: str, episode_mask: NDArray[np.bool_]) -> NDArray[Any]:
        """Pack a split once, before DataLoader workers fork. Windows use independent gathers."""
        count = self.episode_lengths[episode_mask].sum()
        values = np.empty((count, *self.frame_shapes[key]), dtype=frame_dtype(key))

        # Group small adjacent chunks into ~8 MiB reads without crossing split boundaries.
        array = self.data[key]
        chunk_rows = array.chunks[0]
        chunk_bytes = chunk_rows * prod(array.shape[1:]) * array.dtype.itemsize
        rows_per_read = chunk_rows * max(1, (8 << 20) // chunk_bytes)

        packed_start = 0
        for start, stop in self.chunk_ranges(episode_mask, rows_per_read):
            packed_stop = packed_start + (stop - start)
            self.read_chunk(key, start, stop, out=values[packed_start:packed_stop])
            packed_start = packed_stop
        return values

    def read_rows(self, key: str, rows: NDArray[np.int64]) -> NDArray[Any]:
        """Gather image, point or label windows with one read per touched Zarr chunk."""
        flat_rows = rows.ravel()
        shape = self.frame_shapes[key]
        if np.all(np.diff(flat_rows) == 1):
            return self.read_chunk(key, flat_rows[0], flat_rows[-1] + 1).reshape(rows.shape + shape)

        array = self.data[key]
        output = np.empty((flat_rows.size, *shape), dtype=frame_dtype(key))
        chunk_size = array.chunks[0]
        chunk_ids, row_offsets = np.divmod(flat_rows, chunk_size)

        # Read in chunk order and scatter back to the requested order, including duplicate rows.
        for chunk_id, positions in groupby(chunk_ids.argsort(), key=chunk_ids.__getitem__):
            start = chunk_id * chunk_size
            block = array[start : start + chunk_size, ..., : shape[-1]]
            for position in positions:
                output[position] = block[row_offsets[position]]

        validate_frames(key, output)
        return output.reshape(rows.shape + shape)

    def read_chunk(self, key: str, start: int, stop: int, *, out: NDArray[Any] | None = None) -> NDArray[Any]:
        """Read a contiguous frame range, optionally straight into the split cache."""
        array = self.data[key]
        shape = self.frame_shapes[key]
        selection = np.s_[start:stop, ..., : shape[-1]]
        if out is None:
            out = np.empty((stop - start, *shape), dtype=frame_dtype(key))

        # Zarr 2 can decompress whole chunks as raw bytes. NumPy must handle dtype conversion.
        if array.dtype == out.dtype:
            array.get_basic_selection(selection, out=out)
        else:
            out[...] = array[selection]
        validate_frames(key, out)
        return out

    def iter_chunks(self, key: str, episode_mask: NDArray[np.bool_]) -> Iterator[NDArray[Any]]:
        """Stream one storage chunk at a time for normalization."""
        for start, stop in self.chunk_ranges(episode_mask, self.data[key].chunks[0]):
            yield self.read_chunk(key, start, stop)

    def chunk_ranges(self, episode_mask: NDArray[np.bool_], step: int) -> Iterator[tuple[int, int]]:
        """Split selected episode spans at storage chunk boundaries."""
        edges = np.flatnonzero(np.diff(episode_mask, prepend=False, append=False))
        spans = self.episode_offsets[edges].reshape(-1, 2)
        for start, end in spans.tolist():
            while start < end:
                stop = min(end, (start // step + 1) * step)
                yield start, stop
                start = stop
