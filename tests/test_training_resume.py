import json
from contextlib import closing
from itertools import islice
from math import ceil

import pytest
from omegaconf import OmegaConf

from dexmani_policy.training.data import build_train_loader, epoch_batch_groups
from dexmani_policy.training.logging import ExperimentLogger


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("drop_last", [False, True])
def test_epoch_groups_resume_at_next_window(shuffle, drop_last):
    cfg = OmegaConf.create({
        "training": {"seed": 42},
        "dataloader": {"num_workers": 0, "batch_size": 3, "shuffle": shuffle, "drop_last": drop_last},
    })
    loader = build_train_loader(cfg, range(14))
    updates = ceil(len(loader) / 2)

    def read_groups(step):
        epoch, sizes = epoch_batch_groups(loader, step, updates, accumulation=2)
        batches = iter(loader)
        groups = [[batch.tolist() for batch in islice(batches, size)] for size in sizes]
        assert next(batches, None) is None
        return epoch, groups

    for epoch in range(2):
        start = epoch * updates
        _, full = read_groups(start)
        assert len(full) == updates
        for offset in range(1, updates):
            assert read_groups(start + offset) == (epoch, full[offset:])


@pytest.mark.parametrize("tail", [b'{"step":3}\n', '{"指标'.encode()[:-1]])
def test_metrics_resume_preserves_checkpoint_rows(tmp_path, tail):
    cfg = OmegaConf.create({"workspace": {"output_dir": str(tmp_path)}})
    path = tmp_path / "metrics.jsonl"
    with closing(ExperimentLogger(cfg)) as logger:
        logger.log({"训练": 1}, step=2)
        logger.log({"验证": 2}, step=2)
    with path.open("ab") as stream:
        stream.write(tail)
    with closing(ExperimentLogger(cfg, resume_step=2)) as logger:
        logger.log({"训练": 3}, step=3)
    assert [json.loads(line) for line in path.read_bytes().splitlines()] == [
        {"step": 2, "训练": 1}, {"step": 2, "验证": 2}, {"step": 3, "训练": 3},
    ]


def test_resume_requires_saved_action_repeat(tmp_path):
    from dexmani_policy.common.checkpoint import Checkpoint, save_checkpoint
    from dexmani_policy.training.resume import prepare_resume

    checkpoint = Checkpoint(1, {}, {}, {}, {"agent": {}})
    save_checkpoint(tmp_path / "checkpoints/latest.pt", checkpoint)
    with pytest.raises(ValueError, match="agent.action_repeat"):
        prepare_resume(tmp_path)
