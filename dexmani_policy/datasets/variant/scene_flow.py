"""Episode anchors and aligned 3D motion labels for 3D FDP."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.datasets.demonstrations import DemonstrationDataset
from dexmani_policy.models.obs.pointcloud.sampling import sample_farthest_points


def flow_path(store, episode, num_queries):
    cloud = store.data["point_cloud"].basename
    return Path(store.path).with_suffix(".fdp3") / f"{cloud}_fps{num_queries}" / f"{episode:06d}.npz"


def initial_queries(store, episodes, num_queries):
    xyz = store.read_rows("point_cloud", store.episode_starts[episodes])
    return sample_farthest_points(torch.from_numpy(xyz), num_queries, random_start=False).numpy()


def cached_flow(path, episode_id, length, queries):
    if not path.exists():
        return None
    with np.load(path) as labels:
        if labels["episode_id"].item() != episode_id or not np.array_equal(labels["query_points"], queries):
            return None
        flow, valid = labels["scene_flow"], labels["flow_valid"]
    if flow.shape != (length, len(queries), 3) or valid.shape != (length, len(queries)):
        return None
    return flow, valid


class SceneFlowDataset(DemonstrationDataset):
    def __init__(self, zarr_path, *, num_queries, **kwargs):
        self.num_queries = num_queries
        super().__init__(zarr_path, **kwargs)

    def load_labels(self):
        # The window cache belongs to one split. Offline validation needs only held-out labels.
        if "scene_flow" in self.cache:
            return self.cache["scene_flow"]
        store = self.episode_store
        episodes = np.flatnonzero(self.episode_mask)
        queries = initial_queries(store, episodes, self.num_queries)
        if "query_points" in store.meta:
            anchors = store.meta["query_points"].oindex[episodes]
            flows, masks = store.arrays["scene_flow"], store.arrays["flow_valid"]
            shape = (store.episode_ends[-1], self.num_queries)
            if flows.shape != (*shape, 3) or masks.shape != shape or not np.array_equal(anchors, queries):
                raise ValueError(f"Misaligned scene flow in {store.path}")
            rows = np.flatnonzero(np.repeat(self.episode_mask, store.episode_lengths))
            flow, valid = flows.oindex[rows], masks.oindex[rows]
        else:
            flow = np.empty((self.lengths.sum(), self.num_queries, 3), np.float32)
            valid = np.empty(flow.shape[:2], bool)
            for episode, points, start, length in zip(episodes, queries, self.packed_starts, self.lengths):
                path = flow_path(store, episode, self.num_queries)
                labels = cached_flow(path, store.episode_ids[episode], length, points)
                if labels is None:
                    raise ValueError(f"Missing or stale flow in {path}. Regenerate scene flow.")
                flow[start:start + length], valid[start:start + length] = labels
        self.cache["scene_flow"] = queries, flow, valid
        return self.cache["scene_flow"]

    def cache_episodes(self):
        super().cache_episodes()
        self.load_labels()

    def training_metadata(self, *, validation=False):
        metadata = super().training_metadata()
        if not validation:
            digest = sha256()
            for values in self.load_labels():
                digest.update(values)
            metadata["scene_flow_digest"] = digest.hexdigest()
        return metadata

    def window_batch(self, batch, frames, seeds):
        queries, flow, visible = self.load_labels()
        batch["query_points"] = queries[frames.episode]
        result = super().window_batch(batch, frames, seeds)
        result["scene_flow"] = torch.from_numpy(flow[frames.packed])
        # The first frame and padding have no observed displacement.
        valid = frames.valid & (frames.local > 0)
        result["flow_valid"] = torch.from_numpy(visible[frames.packed] & valid[..., None])
        return result
