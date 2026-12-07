from dexmani_policy.common.config import positive_int
from dexmani_policy.datasets.demonstration import DemonstrationDataset


class HandQueryForesightDataset(DemonstrationDataset):
    def __init__(self, *args, future_horizon: int, foresight_enabled: bool, **kwargs):
        self.future_horizon = positive_int(future_horizon, "future_horizon")
        self.foresight_enabled = foresight_enabled
        super().__init__(*args, **kwargs)

    def build_sampler(self, episode_mask):
        sampler = super().build_sampler(episode_mask)
        # History may be padded; the conditioning actions must all be real transitions.
        first_action = sampler.window_starts + self.action_start_index
        sampler.keep_window_ranges(
            first=sampler.episode_starts - first_action,
            stop=sampler.episode_ends - self.future_horizon - first_action,
        )
        if self.foresight_enabled:
            offsets = (*range(self.obs_horizon), self.action_start_index + self.future_horizon)
            for key in self.sensor_modalities:
                sampler.fields[key] = (self.consumed_fields[key], offsets)
        return sampler

    def sample_to_data(self, sample):
        item = super().sample_to_data(sample)
        if self.foresight_enabled:
            obs = item["obs"]
            item["future_obs"] = {key: frames[-1] for key, frames in obs.items()}
            item["obs"] = {key: frames[:-1] for key, frames in obs.items()}
        return item
