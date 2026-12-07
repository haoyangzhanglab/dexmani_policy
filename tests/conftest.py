import numpy as np
import pytest
import zarr


@pytest.fixture
def make_store(tmp_path):
    def write(episode_ends, **fields):
        path = tmp_path / "demo.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_dataset("meta/episode_ends", data=np.asarray(episode_ends))
        fields.setdefault("action", np.ones((episode_ends[-1], 19), dtype=np.float32))
        for name, values in fields.items():
            root.create_dataset(f"data/{name}", data=values, chunks=(3, *values.shape[1:]))
        return path

    return write
