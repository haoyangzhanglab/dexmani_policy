import pytest
import torch
from torch import nn

from dexmani_policy.agents.action_decoders.ditx_flow import build_ditx_flow


@pytest.mark.parametrize("factorized", [False, True])
@pytest.mark.parametrize("action_repeat", [1, 3])
def test_shared_kv_matches_explicit_repeat(factorized, action_repeat):
    torch.manual_seed(42)
    flow = build_ditx_flow(
        horizon=3, action_dim=19, n_obs_steps=2, obs_token_dim=6, hidden_dim=16, n_layers=2,
        n_head=2, mlp_ratio=2, p_drop_attn=0, timestep_embed_dim=8, qkv_bias=True, qk_norm=True,
        factorized=factorized, num_inference_steps=2, action_repeat=action_repeat,
        time_sample_mode="uniform", time_shift_alpha=1,
    )
    model = flow.model
    # Fresh DiTX predicts zero velocity and gates off attention. Exercise trained-like weights.
    with torch.no_grad():
        nn.init.xavier_uniform_(model.adaln_modulation.projection.weight)
        model.adaln_modulation.projection.bias.fill_(0.5)
        heads = (model.action_io.arm_head, model.action_io.hand_head) if factorized else (model.final_layer,)
        for head in heads:
            nn.init.xavier_uniform_(head.ffn_final.fc2.weight)
    actions = torch.randn(2, 3, 19)
    condition = torch.randn(2, 4, 6)

    def run(shared):
        flow.share_context_kv = shared
        model.zero_grad(set_to_none=True)
        x = actions.clone().requires_grad_()
        cond = condition.clone().requires_grad_()
        forwards, kv_batches = [], []

        def capture(module, args, kwargs, prediction):
            query = kwargs["x"]
            query.retain_grad()
            forwards.append((query, kwargs["timestep"], prediction.detach()))

        def capture_kv_batch(module, args):
            kv_batches.append(args[0].shape[0])

        torch.manual_seed(7)  # Identical independent noise and timestep for each repeated action.
        with (
            model.register_forward_hook(capture, with_kwargs=True),
            model.ditx_blocks[0].cross_attn.kv.register_forward_pre_hook(capture_kv_batch),
        ):
            loss, _ = flow.compute_loss(cond, x)
        loss.backward()
        assert kv_batches == [len(cond) if shared else len(cond) * action_repeat]
        (query, timestep, prediction), = forwards
        assert cond.grad.norm() > 0 and model.ditx_blocks[0].cross_attn.kv.weight.grad.norm() > 0
        assert all(p.grad is not None for p in model.parameters())
        return {
            "query": query.detach(), "timestep": timestep, "prediction": prediction, "loss": loss.detach(),
            "query.grad": query.grad, "actions.grad": x.grad, "condition.grad": cond.grad,
            **{name: p.grad for name, p in model.named_parameters()},
        }

    torch.testing.assert_close(run(True), run(False), rtol=3e-5, atol=2e-6)
