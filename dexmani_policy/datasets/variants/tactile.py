import numpy as np

from dexmani_policy.common.config import TACTILE_FEATURE_SHAPES
from dexmani_policy.datasets.demonstration import DemonstrationDataset


class AdapTacDataset(DemonstrationDataset):
    def __init__(self, *args, sensor_modalities, **kwargs):
        fields = TACTILE_FEATURE_SHAPES.keys() & sensor_modalities
        if len(fields) != 1:
            raise ValueError(f"AdapTac requires exactly one tactile field, got {sorted(fields)}")
        self.force_key = next(iter(fields))
        super().__init__(*args, sensor_modalities=sensor_modalities, **kwargs)

    def build_sampler(self, episode_mask):
        sampler = super().build_sampler(episode_mask)
        query = sampler.source_rows(slice(None), self.action_start_index)
        sampler.indices = sampler.indices[query + 1 < sampler.indices[:, 2]]
        del sampler.fields[self.force_key]  # Read history and targets together below.
        return sampler

    def _samples_to_data(self, indices, samples):
        window, start, end = self.sampler.indices[indices].T
        # Even with extra left padding, future supervision starts after the first real observation.
        first = np.maximum(window, start - self.action_start_index)
        rows = first[:, None] + np.arange(self.horizon + 1)
        valid = rows[:, self.obs_horizon:] < end[:, None]
        rows = np.clip(rows, start[:, None], end[:, None] - 1)
        force = self.episode_store.read_rows_by_chunk(self.force_key, rows)
        history, future = np.split(force, [self.obs_horizon], axis=1)
        future[~valid] = 0
        for sample, obs_force, target, mask in zip(samples, history, future, valid):
            sample[self.force_key] = obs_force
            item = self.sample_to_data(sample)
            item["future_force"] = target
            item["future_force_valid"] = mask
            yield item
