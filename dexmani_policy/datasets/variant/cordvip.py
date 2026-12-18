import torch

from dexmani_policy.datasets.episodes import EpisodeStore
from dexmani_policy.datasets.windows import EpisodeWindowDataset


class CordViPPretrainDataset(EpisodeWindowDataset):
    sensor_modalities = ("hand_pointcloud", "object_pointcloud", "joint_state")

    def __init__(self, zarr_path, *, contact_loss_weight, n_obs_steps, **window) -> None:
        keys = self.sensor_modalities + (("contact_map",) if contact_loss_weight > 0 else ())
        store = EpisodeStore(zarr_path, keys=keys, pc_dim=3)
        if "contact_map" in store.data:
            contact_map = store.data["contact_map"]
            if contact_map.shape != store.data["object_pointcloud"].shape[:2]:
                raise ValueError("Contact labels must match the object point slots in every frame")
            if contact_map.dtype.kind != "f":
                raise ValueError(f"{store.path}: contact_map must be floating point")
        super().__init__(store, horizon=n_obs_steps, n_obs_steps=n_obs_steps, **window)

    def window_batch(self, indices, _):
        batch, local, _ = self.read_windows(indices)
        obs = {key: torch.from_numpy(batch[key]) for key in self.sensor_modalities}
        result = {"obs": obs, "joint_history_mask": torch.from_numpy(local < local[:, -1:])}
        if "contact_map" in batch:
            result["contact_map"] = torch.from_numpy(batch["contact_map"])
        return result
