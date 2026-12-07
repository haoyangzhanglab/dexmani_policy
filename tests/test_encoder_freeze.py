import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.training.trainer import PolicyTrainer


class ToyPolicy(Policy):
    def __init__(self):
        super().__init__(
            nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout(0.5)),
            nn.Linear(4, 1), horizon=1, n_obs_steps=1, n_action_steps=1, action_dim=1,
        )

    def compute_loss(self, batch, **kwargs):
        loss = (self.action_decoder(self.obs_encoder(batch["obs"])) - batch["action"]).square().mean()
        return loss, {"loss": loss.detach()}


@pytest.mark.parametrize(("lr", "obs_lr", "frozen"), [
    (0.01, 0, True), (0, None, True), (0.01, 0.02, False), (0.01, None, False),
])
def test_freeze_across_training_entries(tmp_path, lr, obs_lr, frozen):
    torch.manual_seed(42)
    model = ToyPolicy().eval()
    cfg = OmegaConf.create({
        "training": {"device": "cpu", "seed": 1, "use_ema": True, "use_bfloat16": False,
                     "lr_scheduler": "constant", "lr_warmup_steps": 0, "max_grad_norm": 0,
                     "loop": {"total_train_steps": 2, "log_interval_steps": 1, "gradient_accumulation_steps": 1}},
        "optimizer": {"lr": lr, "obs_lr": obs_lr, "weight_decay": 0},
        "dataloader": {"batch_size": 4, "num_workers": 0},
        "ema": {"_target_": "dexmani_policy.training.optimization.EMA"},
        "workspace": {"output_dir": str(tmp_path)},
    })
    x = torch.randn(8, 4)
    dataset = [{"obs": row, "action": row[:1]} for row in x]
    trainer = PolicyTrainer(cfg, model, dataset)
    try:
        enc = model.obs_encoder
        assert trainer.freeze_obs_encoder == frozen
        assert all(p.requires_grad == (not frozen) for p in enc.parameters())
        assert trainer.ema_model is not None and trainer.ema_updater is not None
        tracked = {id(p) for p in trainer.ema_updater.parameters + trainer.ema_updater.batch_norm_state}
        optimized = {id(p) for p in trainer.trainable_parameters}
        assert all((id(p) in tracked) == (not frozen) for p in enc.parameters())
        assert all((id(buf) in tracked) == (not frozen) for buf in enc.buffers())
        assert all((id(p) in optimized) == (not frozen) for p in enc.parameters())
        before = {k: v.clone() for k, v in enc.state_dict().items()}
        model.eval()
        trainer._set_training_mode()
        assert model.training and model.action_decoder.training
        assert all(m.training == (not frozen) for m in enc.modules())
        first, second = enc(x), enc(x)
        assert torch.equal(first, second) == frozen
        assert first.requires_grad == (not frozen)
        trainer.train(max_updates=1)
        trainer.train(max_updates=1)
        after = enc.state_dict()
        ema_state = trainer.ema_model.obs_encoder.state_dict()
        if frozen:
            for k, v in before.items():
                assert torch.equal(after[k], v)
                assert torch.equal(ema_state[k], v)
        else:
            for key in ("0.weight", "1.running_mean", "1.running_var"):
                assert not torch.equal(after[key], before[key])
            for key in ("1.running_mean", "1.running_var", "1.num_batches_tracked"):
                assert torch.equal(ema_state[key], after[key])
    finally:
        trainer.close()
