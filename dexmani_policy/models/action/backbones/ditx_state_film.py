"""Current-state conditioning of the action tokens in ManiFlow V10."""

import torch
from torch import nn

from dexmani_policy.models.layers import initialize_linear

from .ditx import ConsistencyDiTX


class StateConditioner(nn.Sequential):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__(nn.Linear(input_dim, hidden_dim), nn.Mish(), nn.Linear(hidden_dim, output_dim))
        self.apply(initialize_linear)


class StateFiLMConsistencyDiTX(ConsistencyDiTX):
    """Add state to the two-time condition before the shared action AdaLN."""

    def __init__(
        self, *, hidden_dim: int, state_input_dim: int, state_hidden_dim: int,
        state_output_dim: int, state_condition_scale: float, **backbone,
    ) -> None:
        if state_output_dim != hidden_dim:
            raise ValueError(f"state_output_dim must match DiT-X hidden_dim={hidden_dim}")
        super().__init__(hidden_dim=hidden_dim, **backbone)
        # Initialize only the new layers, preserving the zero AdaLN and action projections.
        self.state_conditioner = StateConditioner(state_input_dim, state_hidden_dim, state_output_dim)
        self.state_condition_scale = state_condition_scale
        self.state_input_dim = state_input_dim

    def time_condition(self, timestep, target_t):
        if timestep.ndim != 1 or target_t.shape != timestep.shape:
            raise ValueError("timestep and target_t must be matching one-dimensional tensors")
        t_embed = self.timestep_embedder(timestep)
        target_embed = self.target_t_embedder(target_t)
        return self.timestep_and_target_t_fusion(torch.cat((t_embed, target_embed), dim=-1))

    def check_state_condition(self, state_condition, batch_size):
        expected = (batch_size, self.state_input_dim)
        if state_condition.shape != expected:
            raise ValueError(f"Expected state_condition of shape {expected}, got {tuple(state_condition.shape)}")

    def compute_time_modulation(self, timestep, target_t, state_condition):
        time = self.time_condition(timestep, target_t)
        self.check_state_condition(state_condition, time.shape[0])
        state = self.state_conditioner(state_condition)
        return self.adaln_modulation(time + self.state_condition_scale * state)

    def forward_conditioned(self, x, modulations, context_kv):
        # Repeated actions can share geometry K/V, but each needs its own modulation.
        if x.shape[0] != modulations.shape[0]:
            raise ValueError(f"Action and modulation batch sizes differ: {x.shape[0]} vs {modulations.shape[0]}")
        return super().forward_conditioned(x, modulations, context_kv)

    def prepare_sampling(self, context, timesteps, *, target_t, state_condition):
        self.check_state_condition(state_condition, context.shape[0])
        context_kv = tuple(self.iter_context_kv(context))
        time = self.time_condition(timesteps, target_t)
        state = self.state_conditioner(state_condition)
        # Sampling uses the Cartesian product of times and observations, unlike training.
        condition = time[:, None, :] + self.state_condition_scale * state[None, :, :]
        modulations = self.adaln_modulation(condition)

        def predict(x, step):
            return self(x, cached=(modulations[step], context_kv))

        return predict
