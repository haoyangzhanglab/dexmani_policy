import numpy as np

from dexmani_policy.common.config import positive_int
from dexmani_policy.datasets.demonstration import DemonstrationDataset


class HandQueryForesightDataset(DemonstrationDataset):
    def __init__(self, *args, foresight_horizon: int, **kwargs):
        self.foresight_horizon = positive_int(foresight_horizon, "foresight_horizon")
        super().__init__(*args, **kwargs)

    def build_sampler(self, episode_mask):
        sampler = super().build_sampler(episode_mask)
        window, start, end = sampler.indices.T
        current = window + self.action_start_index
        sampler.indices = sampler.indices[(start <= current) & (current + self.foresight_horizon < end)]
        # Read force history together with its target so each compressed chunk is decoded once.
        del sampler.fields["finger_tactile_force"]
        return sampler

    def _samples_to_data(self, indices, samples):
        history = self.sampler.source_rows(np.asarray(indices)[:, None], np.arange(self.obs_horizon))
        rows = np.column_stack((history, history[:, -1] + self.foresight_horizon))
        force = self.episode_store.read_rows_by_chunk("finger_tactile_force", rows)
        for sample, values in zip(samples, force):
            sample["finger_tactile_force"] = values[:-1]
            item = self.sample_to_data(sample)
            item["future_finger_tactile_force"] = values[-1]
            yield item
