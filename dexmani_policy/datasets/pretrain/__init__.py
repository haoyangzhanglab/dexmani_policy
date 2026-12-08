import copy

import torch
from torch.utils.data import Dataset

from dexmani_policy.datasets.split import format_split_summary, split_episodes


class ObservationPretrainDataset(Dataset):
    sensor_modalities: tuple[str, ...]

    def __init__(self, episode_store, *, consumed_fields, seed, val_episodes,
                 max_train_episodes):
        self.episode_store = episode_store
        self.consumed_fields = consumed_fields
        self.train_mask, self.val_mask = split_episodes(
            episode_store.episode_groups, seed=seed,
            val_episodes=val_episodes, max_train_episodes=max_train_episodes,
        )
        self.sampler = self.build_sampler(self.train_mask)
        if not len(self.sampler):
            raise ValueError(f"No {type(self).__name__} training windows")
        episode_store.validate_fields(consumed_fields, self.val_mask)

    def __len__(self):
        return len(self.sampler)

    def sample_to_data(self, sample):
        return {"obs": {key: torch.as_tensor(sample[key]) for key in self.sensor_modalities}}

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        indices = list(indices)
        samples = self.sampler.sample_batch(indices)
        return [self.sample_to_data(sample) for sample in samples]

    def training_summary(self):
        store = self.episode_store
        return (
            f"{store.path}: {format_split_summary(store, self.train_mask, self.val_mask)}; "
            f"train windows={len(self):,}"
        )

    def build_sampler(self, mask):
        raise NotImplementedError

    def iter_normalization_data(self, key):
        yield from self.episode_store.iter_validated_chunks(
            key, columns=self.consumed_fields[key], episode_mask=self.train_mask,
        )

    def validate_training_data(self):
        self.episode_store.validate_fields(self.consumed_fields, self.train_mask)

    def get_validation_dataset(self):
        if not self.val_mask.any():
            return None
        result = copy.copy(self)
        result.sampler = self.build_sampler(self.val_mask)
        if not len(result):
            raise ValueError(f"No {type(self).__name__} validation windows in selected val episodes")
        return result
