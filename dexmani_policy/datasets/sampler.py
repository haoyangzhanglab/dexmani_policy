import numpy as np

from dexmani_policy.datasets.episode_store import EpisodeStore


def window_indices(
    episode_ends: np.ndarray,
    sequence_length: int,
    episode_mask: np.ndarray,
    pad_before: int = 0,
    pad_after: int = 0,
) -> np.ndarray:
    """Rows are (window start before clipping, episode start, exclusive episode end)."""
    episode_starts = np.r_[0, episode_ends][:-1]
    counts = np.maximum(episode_ends - episode_starts - sequence_length + pad_before + pad_after + 1, 0)
    counts[~episode_mask] = 0
    # At each episode's first output row the window starts at episode_start - pad_before.
    first_rows = counts.cumsum() - counts
    offsets = episode_starts - pad_before - first_rows
    indices = np.repeat(np.column_stack((offsets, episode_starts, episode_ends)), counts, axis=0)
    indices[:, 0] += np.arange(len(indices))
    return indices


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

        self.indices = window_indices(
            episode_store.episode_ends,
            sequence_length=sequence_length,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=episode_mask,
        )
        self.episode_store = episode_store
        offsets = range(sequence_length)
        horizons = field_horizons or {}
        columns_by_key = dict.fromkeys(episode_store.keys()) if fields is None else fields
        self.fields: dict[str, tuple[slice | None, range | tuple[int, ...]]] = {
            key: (columns, offsets[:horizons.get(key):frame_stride]) for key, columns in columns_by_key.items()
        }

    def __len__(self):
        return len(self.indices)

    def source_rows(self, indices, offsets):
        window, start, end = np.moveaxis(self.indices[indices], -1, 0)
        return np.clip(window + offsets, start, end - 1)

    def sample_batch(self, indices: list[int]) -> list[dict[str, np.ndarray]]:
        samples: list[dict[str, np.ndarray]] = [{} for _ in indices]
        if not samples:
            return samples

        batch_indices = np.asarray(indices)[:, None]
        rows_by_offsets = {}
        for key, (columns, offsets) in self.fields.items():
            if offsets not in rows_by_offsets:
                rows_by_offsets[offsets] = self.source_rows(batch_indices, offsets)
            values = self.episode_store.read_rows_by_chunk(key, rows_by_offsets[offsets], columns=columns)
            for sample, value in zip(samples, values):
                sample[key] = value
        return samples
