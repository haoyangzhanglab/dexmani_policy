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
        first_target = sampler.window_starts + self.action_start_index + 1
        has_next = sampler.episode_starts + 1 < sampler.episode_ends
        stop = np.where(has_next, sampler.episode_ends - first_target, 0)
        sampler.keep_window_ranges(first=0, stop=stop)
        del sampler.fields[self.force_key]  # Read history and targets together below.
        return sampler

    def _read_samples(self, indices: list[int]) -> list[dict[str, np.ndarray]]:
        window, start, end = self.sampler.batch_window_bounds(indices)
        samples = self.sampler.read_windows(window, start, end)
        # Extra left padding still anchors future force at the next frame after the observed history.
        first = np.maximum(window, start - self.action_start_index)
        rows = np.clip(first + np.arange(self.horizon + 1), start, end - 1)
        force = self.episode_store.read_rows_by_chunk(self.force_key, rows)
        history, future = np.split(force, [self.obs_horizon], axis=1)
        for sample, obs_force, target in zip(samples, history, future):
            sample[self.force_key] = obs_force
            sample["future_force"] = target
        return samples

    def sample_to_data(self, sample):
        return {**super().sample_to_data(sample), "future_force": sample["future_force"]}
