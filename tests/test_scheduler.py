from copy import deepcopy

import pytest
import torch

from dexmani_policy.training.optimization import build_scheduler


def optimizer():
    return torch.optim.SGD([
        {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr}
        for lr in (1e-4, 1e-5)
    ], lr=0.1)


@pytest.mark.parametrize("split", [1, 5])
def test_group_schedule_and_resume(split):
    opt = optimizer()
    args = ("cosine_with_min_lr", 3, 10)
    scheduler = build_scheduler(opt, *args, lr_min_ratio=0.005)
    history = [scheduler.get_last_lr()]
    for step in range(1, 11):
        opt.step()
        scheduler.step()
        history.append(scheduler.get_last_lr())
        if step == split:
            saved = deepcopy((opt.state_dict(), scheduler.state_dict()))
    assert history[0] == [0, 0]
    for step, (decoder, encoder) in enumerate(history):
        assert decoder == pytest.approx(10 * encoder)
        if 0 < step <= 3:
            assert decoder == pytest.approx(step / 3 * 1e-4)
        if step > 3:
            assert decoder < history[step - 1][0]
    assert history[-1] == pytest.approx([5e-7, 5e-8])

    opt = optimizer()
    opt.load_state_dict(saved[0])
    scheduler = build_scheduler(opt, *args, lr_min_ratio=0.005, state=saved[1])
    for expected in history[split:]:
        assert scheduler.get_last_lr() == expected
        opt.step()
        scheduler.step()


@pytest.mark.parametrize("name,ratio", [
    ("cosine_with_min_lr", ratio) for ratio in (None, -0.1, 1, float("nan"), float("inf"))
] + [("cosine", 0)])
def test_invalid_min_ratio(name, ratio):
    with pytest.raises(ValueError, match="lr_min_ratio"):
        build_scheduler(optimizer(), name, 2, 8, lr_min_ratio=ratio)
