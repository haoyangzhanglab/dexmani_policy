import numpy as np

from dexmani_policy.common.config import POINT_CLOUD_FIELDS, validate_point_cloud
from dexmani_policy.datasets.episode_store import EpisodeStore


def _clip_window_rows(window_info, offsets):
    window, start, end = window_info
    return np.clip(window + offsets, start, end - 1)


class SequenceSampler:
    def __init__(
        self,
        episode_store: EpisodeStore,
        sequence_length: int,
        pad_before: int = 0,
        pad_after: int = 0,
        *,
        episode_mask: np.ndarray,
        fields: dict[str, slice | None] | None = None,
        field_horizons: dict[str, int] | None = None,
        frame_stride: int = 1,
    ):
        if sequence_length < 1 or not 0 <= pad_before < sequence_length or not 0 <= pad_after < sequence_length:
            raise ValueError("Require positive sequence_length and 0 <= padding < sequence_length")

        self.episode_ends = np.asarray(episode_store.episode_ends, dtype=np.int64)
        self.episode_starts = np.r_[0, self.episode_ends][:-1]
        lengths = self.episode_ends - self.episode_starts
        self.window_starts = self.episode_starts - pad_before
        self.window_counts = np.maximum(lengths - sequence_length + pad_before + pad_after + 1, 0)
        self.window_counts[~episode_mask] = 0
        self._update_cum_counts()
        self.episode_store = episode_store
        offsets = range(sequence_length)
        horizons = field_horizons or {}
        columns_by_key = dict.fromkeys(episode_store.keys()) if fields is None else fields
        self.fields: dict[str, tuple[slice | None, range | tuple[int, ...]]] = {
            key: (columns, offsets[:horizons.get(key):frame_stride]) for key, columns in columns_by_key.items()
        }

    def __len__(self):
        return self.size

    def _update_cum_counts(self):
        self.cum_counts = self.window_counts.cumsum()
        self.size = int(self.cum_counts[-1]) if self.cum_counts.size else 0

    def keep_window_ranges(self, first, stop):
        """Keep [first, stop) relative to each episode's currently retained windows."""
        first = np.asarray(first, dtype=np.int64)
        stop = np.asarray(stop, dtype=np.int64)
        shapes = ((), self.window_counts.shape)
        if first.shape not in shapes or stop.shape not in shapes:
            raise ValueError("Window range bounds must be scalars or have one value per episode")
        first = np.clip(first, 0, self.window_counts)
        stop = np.clip(stop, first, self.window_counts)
        self.window_starts += first
        self.window_counts = stop - first
        self._update_cum_counts()

    def window_info(self, indices):
        """Return unclipped window starts, episode starts and exclusive episode ends."""
        indices = np.asarray(indices)
        if indices.size and indices.dtype.kind not in "iu":
            raise IndexError("Window indices must be integers")
        indices = indices.astype(np.int64, copy=False)
        if np.any(indices < 0) or np.any(indices >= self.size):
            raise IndexError(f"Window index outside [0, {self.size})")

        episode_idx = np.searchsorted(self.cum_counts, indices, side="right")
        previous_counts = self.cum_counts[episode_idx] - self.window_counts[episode_idx]
        local_idx = indices - previous_counts
        window_start = self.window_starts[episode_idx] + local_idx
        return window_start, self.episode_starts[episode_idx], self.episode_ends[episode_idx]

    def source_rows(self, indices, offsets):
        return _clip_window_rows(self.window_info(indices), offsets)

    def validate_point_clouds(self, sample, index):
        for key in POINT_CLOUD_FIELDS.intersection(sample):
            offsets = self.fields[key][1]

            def describe_frame(frame, offsets=offsets):
                row = self.source_rows(index, offsets[frame])
                return f"{self.episode_store.describe_row(row)}, sample={index}, frame={frame}"

            validate_point_cloud(key, sample[key], describe_frame=describe_frame)

    def sample_batch(self, indices: list[int]) -> list[dict[str, np.ndarray]]:
        samples: list[dict[str, np.ndarray]] = [{} for _ in indices]
        if not samples:
            return samples

        windows = self.window_info(np.asarray(indices)[:, None])
        rows_by_offsets = {}
        for key, (columns, offsets) in self.fields.items():
            if offsets not in rows_by_offsets:
                rows_by_offsets[offsets] = _clip_window_rows(windows, offsets)
            values = self.episode_store.read_rows_by_chunk(key, rows_by_offsets[offsets], columns=columns)
            for sample, value in zip(samples, values):
                sample[key] = value
        return samples
