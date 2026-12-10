from dexmani_policy.datasets.demonstration import DemonstrationDataset


class HandQueryForesightDataset(DemonstrationDataset):
    def __init__(self, *args, n_action_steps: int, future_fields, **kwargs):
        self.n_action_steps = n_action_steps
        self.future_fields = future_fields
        super().__init__(*args, **kwargs)

    def build_sampler(self, episode_mask):
        sampler = super().build_sampler(episode_mask)
        # History may be padded; the conditioning actions must all be real transitions.
        first_action = sampler.window_starts + self.action_start_index
        sampler.keep_window_ranges(
            first=sampler.episode_starts - first_action,
            stop=sampler.episode_ends - self.n_action_steps - first_action,
        )
        offsets = (*range(self.obs_horizon), self.action_start_index + self.n_action_steps)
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
