"""GAP action windows and the corresponding current and future visual tokens."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
import zarr
from numpy.typing import NDArray
from torch import Tensor

from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.datasets.demo import DemoDataset
from dexmani_policy.datasets.sequence import BatchIndex


class GAPBatch(PolicyBatch):
    """The future geometry is a training target, never an observation."""

    future_pi3_features: Tensor


def read_features(features: zarr.Array, rows: NDArray[np.int64]) -> Tensor:
    """Decompress each one-frame chunk directly into its slot in the batch."""
    batch = np.empty((len(rows), *features.shape[1:]), dtype=features.dtype)
    for row, out in zip(rows, batch):
        features.get_basic_selection(row, out=out)
    return torch.from_numpy(batch)


class GAPDataset(DemoDataset):
    """Keep the RGB sensor layout for deployment but train from frozen features."""

    def __init__(self, cfg: dict[str, Any], *, mask_action_padding: bool = False) -> None:
        super().__init__(cfg, mask_action_padding=mask_action_padding)
        self.uncached_fields.add("rgb")  # Training reads tokens, never the source images.

        data = cfg["dataset"]
        encoder = cfg["policy"]["encoder"]
        rgb = encoder["rgb"]
        self.state_key = encoder["state_key"]
        store = self.episode_store
        if self.n_obs_steps != 1 or list(store.frame_shapes["rgb"][:2]) != rgb["image_size"]:
            raise ValueError("GAP requires one observation with the configured RGB resolution")

        source = Path(store.path)
        name = f"{source.stem}_s{data['seed']}_n{len(self.train_ids)}.zarr"
        self.feature_path = source.parent / "gap" / name
        self.feature_metadata = {
            "episodes": store.episode_ranges(self.episode_mask),
            "observation_chunk": data["observation_chunk"],
            "interval": data["interval"],
            "image_size": rgb["image_size"],
            "dinov3": rgb["dinov3_weights_path"],
            "pi3": rgb["pi3_model_name_or_path"],
        }

    def open_features(self) -> None:
        group = zarr.open_group(self.feature_path, mode="r")
        if group.attrs.asdict() != self.feature_metadata:
            raise ValueError(f"GAP feature cache does not match the demos or extraction settings: {self.feature_path}")
        self.dinov3_features = group["dinov3_features"]
        self.pi3_features = group["pi3_features"]

        # Zarr silently reads missing frame chunks as zeros.
        for features in (self.dinov3_features, self.pi3_features):
            count = features.nchunks_initialized
            if count != features.nchunks:
                raise ValueError(
                    f"Incomplete GAP cache {self.feature_path / features.path}: {count}/{features.nchunks} chunks"
                )

    def cache_episodes(self) -> None:
        if not self.feature_path.exists():
            raise FileNotFoundError(
                f"Missing {self.feature_path}. Run python -m dexmani_policy.datasets.preprocess.gap "
                "with the same task and dataset overrides."
            )
        self.open_features()
        super().cache_episodes()

    def __getitem__(self, index: BatchIndex) -> GAPBatch:
        indices, _ = index
        batch, packed_rows, _ = self.read_sequences(indices, keys=(self.state_key, self.action_key))
        current_rows, future_rows = packed_rows[:, 0], packed_rows[:, -1]

        return {
            "obs": {
                self.state_key: torch.from_numpy(batch[self.state_key]),
                "dinov3_features": read_features(self.dinov3_features, current_rows)[:, None],
                "pi3_features": read_features(self.pi3_features, current_rows)[:, None],
            },
            "action": torch.from_numpy(batch[self.action_key]),
            "future_pi3_features": read_features(self.pi3_features, future_rows),
        }
