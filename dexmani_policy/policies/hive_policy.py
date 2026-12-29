"""Single-task HIVE policy with DINO patch tokens and optional robot state."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor

from dexmani_policy.common.observations import PolicyBatch
from dexmani_policy.models.action.backbones.gr00t_dit import GR00TDiT
from dexmani_policy.models.action.denoising.gr00t_flowmatch import FlowMatchingActionHead
from dexmani_policy.models.obs.rgb.build import build_rgb_encoder, resolve_rgb_architecture
from dexmani_policy.policies.base import BasePolicy
from dexmani_policy.training.initialization import initialize_policy

if TYPE_CHECKING:
    from dexmani_policy.datasets.demo import DemoDataset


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
        visual_tokens = self.encode_obs(obs)
        state = self.normalize_state(obs)
        return self.action_decoder(visual_tokens, state, actions)

    @torch.no_grad()
    def predict_action(
        self, obs_dict: dict[str, Tensor], *, generator: torch.Generator | None = None, noise: Tensor | None = None
    ) -> Tensor:
        visual_tokens = self.encode_obs(obs_dict)
        state = self.normalize_state(obs_dict)
        actions = self.action_decoder.conditional_sample(visual_tokens, state, noise=noise, generator=generator)

        # Preserve nonfinite values for the runtime's physical action check.
        bounded = actions.clamp(*self.action_bounds.unbind())
        actions = torch.where(actions.isfinite(), bounded, actions)
        return self.decode_actions(actions)


def initialize_hive_policy(cfg: dict[str, Any], dataset: DemoDataset) -> HivePolicy:
    """Resolve DINO for offline restore and bound predictions in training coordinates."""
    encoder = cfg["policy"]["encoder"]
    sensors = set(dataset.sensor_modalities)
    if sensors == {"rgb"}:
        del encoder["state_key"]
    elif sensors not in ({"rgb", "joint_state"}, {"rgb", "proprio"}):
        raise ValueError("HivePolicy accepts RGB alone or with joint_state or proprio")

    del cfg["vision_architectures"]
    rgb_weights = cfg["initialization"]["rgb"]
    resolve_rgb_architecture(encoder["rgb"], rgb_weights)

    policy_cfg = deepcopy(cfg["policy"])
    policy_cfg["encoder"]["rgb"]["weights"] = rgb_weights
    model = cast(HivePolicy, initialize_policy(dict(cfg, policy=policy_cfg), dataset))

    # Nearly constant joints occupy a much narrower interval than [-1, 1].
    values = dataset.cache.get(dataset.action_key)
    if values is None:
        values = dataset.episode_store.read_episodes(dataset.action_key, dataset.episode_mask)
    actions = torch.as_tensor(values, device=model.action_bounds.device)
    bounds = torch.aminmax(model.encode_actions(actions), dim=0)
    model.action_bounds.copy_(torch.stack(bounds))
    return model
