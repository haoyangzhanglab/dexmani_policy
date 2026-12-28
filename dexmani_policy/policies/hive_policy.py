"""Single-task HIVE policy with DINO patch tokens and current robot state."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor
from torch.nn import functional as F

from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.common.validation import positive_int
from dexmani_policy.models.action.backbones.gr00t_dit import GR00TDiT
from dexmani_policy.models.action.denoising.base import ActionDenoiser
from dexmani_policy.models.action.denoising.flow import flow_matching_pair
from dexmani_policy.models.obs.rgb.build import build_rgb_encoder, resolve_rgb_architecture
from dexmani_policy.policies.base import BasePolicy
from dexmani_policy.training.initialization import initialize_policy

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


def sample_time(actions: Tensor) -> Tensor:
    """Reverse the capped Beta(1.5, 1) draw in HIVE-Bench Eq. 3, with noise at t=0."""
    # Use (0, 1] for the inverse CDF so the last time bucket stays below t=1.
    cap = 0.999
    beta = (1 - torch.rand(len(actions), device=actions.device)).pow(2 / 3)
    return (cap - beta.clamp_max(cap)) / cap


class FlowMatchingActionHead(ActionDenoiser):
    """Fit a straight noise-to-action path and integrate its velocity with Euler steps."""

    def __init__(
        self, model: GR00TDiT, action_repeat: int, num_timestep_buckets: int, num_inference_steps: int
    ) -> None:
        super().__init__(model, num_inference_steps, action_repeat)
        self.num_timestep_buckets = positive_int(num_timestep_buckets, "num_timestep_buckets")

    def forward(self, visual_tokens: Tensor, state: Tensor | None, actions: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        actions = self.repeat_actions(visual_tokens, actions)
        cond = self.model.prepare_condition(visual_tokens, state, self.action_repeat)

        # Interpolate at continuous flow time. Only the DiT input uses integer buckets.
        t = sample_time(actions)
        x_t, v_target = flow_matching_pair(actions, torch.randn_like(actions), t)
        bucket = (t * self.num_timestep_buckets).long()

        v_pred = self.model(x_t, bucket, *cond)
        return F.mse_loss(v_pred.float(), v_target.float()), {}

    @torch.no_grad()
    def conditional_sample(
        self,
        visual_tokens: Tensor,
        state: Tensor | None,
        *,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        cond = self.model.prepare_condition(visual_tokens, state)
        x_t = self.initial_sample(visual_tokens, noise, generator)
        steps = self.num_inference_steps
        buckets = torch.arange(steps, device=x_t.device) * self.num_timestep_buckets // steps

        for bucket in buckets:
            v_pred = self.model(x_t, bucket.expand(len(x_t)), *cond)
            x_t = torch.add(x_t, v_pred, alpha=1 / steps)
        return x_t


class HivePolicy(BasePolicy):
    """Predict a physical action chunk from one RGB frame and an optional state token."""

    supported_action_keys = ("action", "action_rotvec")
    action_bounds: Tensor

    def __init__(
        self,
        horizon: int,
        n_obs_steps: int,
        action_dim: int,
        encoder: dict[str, Any],
        backbone: dict[str, Any],
        decoder: dict[str, Any],
        center_rotvec: bool = False,
    ) -> None:
        super().__init__(horizon, n_obs_steps, center_rotvec=center_rotvec)
        if n_obs_steps != 1 or encoder["rgb"]["readout"] != "patch":
            raise ValueError("HivePolicy requires one observation frame and RGB patch tokens")
        self.state_key = encoder.get("state_key")

        # Changing the pretrained backbone should not change the action network's initialization.
        with torch.random.fork_rng(devices=[]):
            self.obs_encoder = build_rgb_encoder(**encoder["rgb"])

        model = GR00TDiT(
            horizon=horizon,
            action_dim=action_dim,
            vision_dim=self.obs_encoder.out_dim,
            state_dim=encoder.get("state_dim"),
            **backbone,
        )
        self.action_decoder = FlowMatchingActionHead(model, **decoder)
        self.register_buffer("action_bounds", torch.tensor([[-1.0], [1.0]]).repeat(1, action_dim))

    @property
    def noise_shape(self) -> tuple[int, int]:
        return self.action_decoder.noise_shape

    def compile_backbone(self, *, mode: str) -> None:
        self.action_decoder.model.compile(mode=mode)

    def prepare_for_inference(self) -> None:
        self.obs_encoder.prepare_for_inference()

    def encode_obs(self, obs_dict: dict[str, Tensor]) -> Tensor:
        return self.obs_encoder(obs_dict["rgb"].squeeze(1))

    def normalize_state(self, obs_dict: dict[str, Tensor]) -> Tensor | None:
        if self.state_key is None:
            return None
        state = self.normalizer.normalize(obs_dict)[self.state_key]
        if state.shape[:2] != obs_dict["rgb"].shape[:2]:
            raise ValueError("State and RGB must share the same batch and observation steps")
        return state

    def forward(self, batch: PolicyBatch) -> tuple[Tensor, dict[str, Tensor]]:
        obs = batch["obs"]
        actions = self.encode_actions(batch["action"])
        return self.action_decoder(self.encode_obs(obs), self.normalize_state(obs), actions)

    @torch.no_grad()
    def predict_action(
        self, obs_dict: dict[str, Tensor], *, generator: torch.Generator | None = None, noise: Tensor | None = None
    ) -> Tensor:
        actions = self.action_decoder.conditional_sample(
            self.encode_obs(obs_dict), self.normalize_state(obs_dict), noise=noise, generator=generator
        )

        # Preserve nonfinite values for the runtime's physical action check.
        bounded = actions.clamp(*self.action_bounds.unbind())
        return self.decode_actions(torch.where(actions.isfinite(), bounded, actions))


def initialize_hive_policy(cfg: dict[str, Any], dataset: DemoDataset) -> HivePolicy:
    """Resolve DINO for offline restore and bound predictions in training coordinates."""
    encoder = cfg["policy"]["encoder"]
    sensors = set(dataset.sensor_modalities)
    if sensors == {"rgb"}:
        del encoder["state_key"]
    elif sensors not in ({"rgb", "joint_state"}, {"rgb", "proprio"}):
        raise ValueError("HivePolicy accepts RGB alone or with joint_state or proprio")

    del cfg["vision_architectures"]
    source = cfg["initialization"]["rgb"]
    resolve_rgb_architecture(encoder["rgb"], source)
    policy = deepcopy(cfg["policy"])
    policy["encoder"]["rgb"]["weights"] = source
    model = cast(HivePolicy, initialize_policy(dict(cfg, policy=policy), dataset))

    # Nearly constant joints occupy a much narrower interval than [-1, 1].
    values = dataset.cache.get(dataset.action_key)
    if values is None:
        values = dataset.episode_store.read_episodes(dataset.action_key, dataset.episode_mask)
    actions = torch.as_tensor(values, device=model.action_bounds.device)
    model.action_bounds.copy_(torch.stack(torch.aminmax(model.encode_actions(actions), dim=0)))
    return model
