from dexmani_policy.common.config import positive_int
from dexmani_policy.datasets.demonstration import DemonstrationDataset


class HandQueryForesightDataset(DemonstrationDataset):
    def __init__(
        self, *args, sensor_modalities: list[str], future_horizon: int,
        foresight_enabled: bool, foresight_loss_weight: float, **kwargs,
    ):
        self.future_horizon = positive_int(future_horizon, "future_horizon")
        self.future_fields: tuple[str, ...] = ()
        if foresight_enabled:
            self.future_fields = tuple(sensor_modalities) if foresight_loss_weight > 0 else ("finger_tactile_force",)
        super().__init__(*args, sensor_modalities=sensor_modalities, **kwargs)

    def build_sampler(self, episode_mask):
        sampler = super().build_sampler(episode_mask)
        # History may be padded; the conditioning actions must all be real transitions.
        first_action = sampler.window_starts + self.action_start_index
        sampler.keep_window_ranges(
            first=sampler.episode_starts - first_action,
            stop=sampler.episode_ends - self.future_horizon - first_action,
        )
        offsets = (*range(self.obs_horizon), self.action_start_index + self.future_horizon)
        for key in self.future_fields:
            sampler.fields[key] = (self.consumed_fields[key], offsets)
        return sampler

    def sample_to_data(self, sample):
        item = super().sample_to_data(sample)
        if self.future_fields:
            obs = item["obs"]
            future = {}
            for key in self.future_fields:
                frames = obs[key]
                obs[key], future[key] = frames[:-1], frames[-1]
            item["future_obs"] = future
        return item
