import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from dexmani_policy.agents.policies.base import Policy
from dexmani_policy.common.config import InvalidObservationError, instantiate_policy
from dexmani_policy.deployment import PolicyRuntime
from dexmani_policy.env_runner.sim_runner import SimRunner
from dexmani_policy.training.config import load_config


class RTCPrefixTest(unittest.TestCase):
    def setUp(self):
        cfg = load_config("dp3", [
            "horizon=4", "n_obs_steps=2", "n_action_steps=2", "agent.action_dim=4", "agent.pc_out_dim=8",
            "agent.state_dim=3", "agent.state_key=proprio", "agent.num_points=8",
            "agent.diffusion_step_embed_dim=16", "agent.down_dims=[16,32]", "agent.n_groups=4",
            "agent.num_training_steps=8", "agent.num_inference_steps=2",
        ])
        self.policy = instantiate_policy(cfg).eval()
        self.policy.configure_normalizer(
            {"action": 4, "proprio": 3, "point_cloud": 3},
            {"action": "limits", "proprio": "identity", "point_cloud": "identity"},
        )
        self.observation = {"point_cloud": np.ones((2, 8, 3), np.float32), "proprio": np.zeros((2, 3), np.float32)}
        self.tensors = {key: torch.from_numpy(value)[None] for key, value in self.observation.items()}

    def test_runtime_and_tensor_policy_agree(self):
        runtime = PolicyRuntime(self.policy, SimpleNamespace(rgb_preprocessing={}), seed=17)
        prefix = np.arange(8, dtype=np.float32).reshape(2, 4)[::-1]
        actions = runtime.predict(self.observation, rtc_prefix=prefix, delay_steps=1, rtc_guidance_cap=2)
        result = self.policy.predict_action(
            self.tensors, generator=torch.Generator().manual_seed(17),
            rtc_prefix=torch.from_numpy(prefix.copy())[None], delay_steps=1, rtc_guidance_cap=2,
        )
        np.testing.assert_allclose(actions, result["future_actions"][0].numpy(), rtol=1e-5, atol=1e-6)

    def test_invalid_geometry_aborts_episode(self):
        self.observation["point_cloud"].fill(0)
        with self.assertRaisesRegex(InvalidObservationError, "point_cloud.*all XYZ are zero"):
            self.policy.predict_action(self.tensors)
        runner = SimRunner("test", agent=self.policy, action_steps=None, rgb_preprocessing={}, control_dt_s=0.05)
        with self.assertRaisesRegex(InvalidObservationError, "point_cloud.*all XYZ are zero"):
            runner._episode_result(
                SimpleNamespace(action_cnt=0), {key: value[0] for key, value in self.observation.items()},
                eval_dir=Path("."), eval_seed=0, index=0, video=False, replay_state=None,
            )

    def test_tensor_state_width_cannot_broadcast_through_normalizer(self):
        self.policy.configure_normalizer(
            {"action": 4, "proprio": 3, "point_cloud": 3},
            {"action": "limits", "proprio": "limits", "point_cloud": "identity"},
        )
        with self.assertRaisesRegex(InvalidObservationError, "proprio"):
            self.policy.predict_action({**self.tensors, "proprio": torch.ones(1, 2, 1)})

    def test_inactive_prefix_matches_unguided_sampling(self):
        expected = self.policy.predict_action(self.tensors, generator=torch.Generator().manual_seed(17))
        for prefix, cap in ((torch.ones(1, 1, 4), 0.0), (torch.empty(1, 0, 4), 2.0)):
            with self.subTest(length=prefix.shape[1], cap=cap):
                result = self.policy.predict_action(
                    self.tensors, generator=torch.Generator().manual_seed(17), rtc_prefix=prefix,
                    rtc_guidance_cap=cap,
                )
                torch.testing.assert_close(result["future_actions"], expected["future_actions"], rtol=0, atol=0)

    @patch.object(Policy, "_encode_obs", side_effect=AssertionError("Invalid RTC request reached the encoder"))
    def test_rejects_invalid_physical_prefix_even_with_guidance_off(self, condition):
        for prefix in (
            torch.ones(1, 1, 1), torch.ones(1, 4), torch.ones(2, 1, 4), torch.ones(1, 4, 4),
            torch.zeros(1, 1, 4, dtype=torch.bool), torch.zeros(1, 1, 4, dtype=torch.complex64),
            torch.full((1, 1, 4), float("nan")),
        ):
            with self.subTest(shape=prefix.shape, dtype=prefix.dtype), self.assertRaises(ValueError):
                self.policy.predict_action(self.tensors, rtc_prefix=prefix)
        for delayed_prefix, delay in ((None, 1), (None, False), (torch.ones(1, 1, 4), 2)):
            with self.subTest(delay=delay), self.assertRaisesRegex(ValueError, "delay_steps"):
                self.policy.predict_action(self.tensors, rtc_prefix=delayed_prefix, delay_steps=delay)
