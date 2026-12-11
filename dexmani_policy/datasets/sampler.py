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
        fields: dict[str, slice | None],
        field_horizons: dict[str, int] | None = None,
    ):
        if sequence_length < 1 or not 0 <= pad_before < sequence_length or not 0 <= pad_after < sequence_length:
            raise ValueError("Require positive sequence_length and 0 <= padding < sequence_length")

        self.episode_ends = episode_store.episode_ends
        self.episode_starts = np.r_[0, self.episode_ends][:-1]
        lengths = self.episode_ends - self.episode_starts
        self.window_counts = np.maximum(lengths - sequence_length + pad_before + pad_after + 1, 0)
        self.window_counts[~episode_mask] = 0
        self.cum_counts = self.window_counts.cumsum()
        self.episode_store = episode_store
        self.frame_offsets = np.arange(sequence_length) - pad_before
        horizons = field_horizons or {}
        self.fields = {key: (columns, horizons.get(key)) for key, columns in fields.items()}

    def __len__(self) -> int:
        return int(self.cum_counts[-1])

    def sample_batch(self, indices: list[int]) -> tuple[list[dict[str, np.ndarray]], dict[str, np.ndarray]]:
        """Each sample carries its unclipped window validity; field rows index the padded data."""
        rows = np.asarray(indices)
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise IndexError("Window indices must be a one-dimensional sequence of integers")
        if not rows.size:
            return [], {}
        rows = rows.astype(np.int64, copy=False)[:, None]
        if np.any(rows < 0) or np.any(rows >= len(self)):
            raise IndexError(f"Window index outside [0, {len(self)})")

        episode_idx = np.searchsorted(self.cum_counts, rows, side="right")
        previous_counts = self.cum_counts[episode_idx] - self.window_counts[episode_idx]
        local_idx = rows - previous_counts
        start, end = self.episode_starts[episode_idx], self.episode_ends[episode_idx]
        frame_rows = start + local_idx + self.frame_offsets
        valid = (start <= frame_rows) & (frame_rows < end)
        samples = [{"frame_valid": mask} for mask in valid]
        frame_rows = np.clip(frame_rows, start, end - 1)

        field_rows = {}
        for key, (columns, horizon) in self.fields.items():
            field_rows[key] = frame_rows[:, :horizon]
            values = self.episode_store.read_rows_by_chunk(key, field_rows[key], columns=columns)
            for sample, value in zip(samples, values):
                sample[key] = value
        return samples, field_rows
