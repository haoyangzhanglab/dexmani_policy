import numpy as np

from dexmani_policy.datasets.episode_store import EpisodeStore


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

        self.episode_ends = episode_store.episode_ends
        self.episode_starts = np.r_[0, self.episode_ends][:-1]
        lengths = self.episode_ends - self.episode_starts
        self.window_starts = self.episode_starts - pad_before
        self.window_counts = np.maximum(lengths - sequence_length + pad_before + pad_after + 1, 0)
        self.window_counts[~episode_mask] = 0
        self.cum_counts = self.window_counts.cumsum()
        self.episode_store = episode_store
        offsets = range(sequence_length)
        horizons = field_horizons or {}
        columns_by_key = dict.fromkeys(episode_store.keys()) if fields is None else fields
        self.fields: dict[str, tuple[slice | None, range | tuple[int, ...]]] = {
            key: (columns, offsets[:horizons.get(key):frame_stride]) for key, columns in columns_by_key.items()
        }

    def __len__(self) -> int:
        return int(self.cum_counts[-1])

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
        self.cum_counts = self.window_counts.cumsum()

    def batch_window_bounds(self, indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return [B,1] window starts, episode starts and exclusive ends for broadcasting over time."""
        rows = np.asarray(indices)
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise IndexError("Window indices must be a one-dimensional sequence of integers")
        rows = rows.astype(np.int64, copy=False)[:, None]
        if np.any(rows < 0) or np.any(rows >= len(self)):
            raise IndexError(f"Window index outside [0, {len(self)})")

        episode_idx = np.searchsorted(self.cum_counts, rows, side="right")
        previous_counts = self.cum_counts[episode_idx] - self.window_counts[episode_idx]
        local_idx = rows - previous_counts
        window_start = self.window_starts[episode_idx] + local_idx
        return window_start, self.episode_starts[episode_idx], self.episode_ends[episode_idx]

    def sample_batch(self, indices: list[int]) -> list[dict[str, np.ndarray]]:
        return self.read_windows(*self.batch_window_bounds(indices))

    def read_windows(self, window: np.ndarray, start: np.ndarray, end: np.ndarray) -> list[dict[str, np.ndarray]]:
        samples: list[dict[str, np.ndarray]] = [{} for _ in window]
        if not samples:
            return samples

        rows_by_offsets = {}
        for key, (columns, offsets) in self.fields.items():
            if offsets not in rows_by_offsets:
                rows_by_offsets[offsets] = np.clip(window + offsets, start, end - 1)
            values = self.episode_store.read_rows_by_chunk(key, rows_by_offsets[offsets], columns=columns)
            for sample, value in zip(samples, values):
                sample[key] = value
        return samples
