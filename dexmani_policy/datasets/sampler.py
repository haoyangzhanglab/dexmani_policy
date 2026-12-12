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

        counts = np.maximum(episode_store.episode_lengths - sequence_length + pad_before + pad_after + 1, 0)
        counts[~episode_mask] = 0
        self.window_offsets = np.r_[0, counts.cumsum()]
        self.episode_store = episode_store
        self.frame_offsets = np.arange(sequence_length) - pad_before
        horizons = field_horizons or {}
        self.fields = {key: (columns, horizons.get(key)) for key, columns in fields.items()}

    def __len__(self) -> int:
        return int(self.window_offsets[-1])

    def window_rows(self, indices: list[int] | np.ndarray, *, episode_starts=None) -> tuple[np.ndarray, np.ndarray]:
        """Index windows in the original store or a packed subset of its episodes."""
        rows = np.asarray(indices)
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise IndexError("Window indices must be a one-dimensional sequence of integers")
        rows = rows.astype(np.int64, copy=False)[:, None]
        if np.any(rows < 0) or np.any(rows >= len(self)):
            raise IndexError(f"Window index outside [0, {len(self)})")

        episode_idx = np.searchsorted(self.window_offsets[1:], rows, side="right")
        local_idx = rows - self.window_offsets[episode_idx]
        if episode_starts is None:
            episode_starts = self.episode_store.episode_starts
        start = episode_starts[episode_idx]
        end = start + self.episode_store.episode_lengths[episode_idx]
        frame_rows = start + local_idx + self.frame_offsets
        valid = (start <= frame_rows) & (frame_rows < end)
        return np.clip(frame_rows, start, end - 1), valid

    def sample_batch(self, indices: list[int]) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
        """Return samples with validity masks and their padded source frame indices."""
        frame_rows, valid = self.window_rows(indices)
        if not frame_rows.size:
            return [], frame_rows
        samples = [{"frame_valid": mask} for mask in valid]
        for key, (columns, horizon) in self.fields.items():
            values = self.episode_store.read_rows_by_chunk(key, frame_rows[:, :horizon], columns=columns)
            for sample, value in zip(samples, values):
                sample[key] = value
        return samples, frame_rows
