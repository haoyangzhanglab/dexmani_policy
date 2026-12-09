from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from dexmani_policy.agents.policies.dp3 import DP3
from dexmani_policy.agents.policies.r3d import R3D
from dexmani_policy.common.pytorch_util import rebase_eef_rotvec
from dexmani_policy.datasets.demonstration import DemonstrationDataset
from dexmani_policy.datasets.variants.r3d import R3DDataset
from dexmani_policy.env_runner.dexjoco_runner import DexJoCoRunner
from dexmani_policy.env_runner.sim_runner import SimRunner
from dexmani_policy.training.initialization import initialize_policy


def rotation_matrix(rotvec):
    # Independent SO(3) reference: exponentiate the skew matrix of the rotation vector.
    x, y, z = rotvec.double().unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    return torch.linalg.matrix_exp(skew.unflatten(-1, (3, 3)))


def assert_physical_actions(actual, expected, action_key):
    assert actual.shape == expected.shape
    if action_key == "action_rotvec":
        actual = actual.unflatten(-1, (-1, 22))
        expected = expected.unflatten(-1, (-1, 22))
        torch.testing.assert_close(rotation_matrix(actual[..., 3:6]), rotation_matrix(expected[..., 3:6]),
                                   rtol=0, atol=2e-6)
        torch.testing.assert_close(actual[..., :3], expected[..., :3])
        torch.testing.assert_close(actual[..., 6:], expected[..., 6:])
    else:
        torch.testing.assert_close(actual, expected)


@pytest.fixture(params=[
    pytest.param(("action", 19, False), id="joint"),
    pytest.param(("action_rotvec", 22, False), id="rotvec-single-arm"),
    pytest.param(("action_rotvec", 44, False), id="rotvec-dual-arm"),
    pytest.param(("action", 19, True), id="r3d-aux-ee"),
])
def action_case(request, make_store):
    key, control_dim, auxiliary = request.param
    rng = np.random.default_rng(7)
    steps = 6
    controls = rng.uniform(-0.5, 1.5, (steps, control_dim)).astype("f4")
    fields = {
        key: controls,
        "joint_state": rng.normal(size=(steps, 19)).astype("f4"),
        "point_cloud": rng.normal(size=(steps, 4, 3)).astype("f4"),
    }
    rotations = torch.tensor([[0, 0, 0], [0.2, -0.4, 0.6], [np.pi, 0, 0], [-0.7, 0.5, -0.3],
                              [0, np.pi - 1e-5, 0], [0, 0, np.pi + 0.2]])
    if key == "action_rotvec":
        for arm in range(control_dim // 22):
            controls[:, 22 * arm + 3:22 * arm + 6] = rotations.roll(2 * arm, dims=0).numpy()

    targets = controls
    if auxiliary:
        ee = rng.uniform(-1, 1, (steps, 21)).astype("f4")
        ee[:, 3:9] = rotation_matrix(rotations)[..., :2].transpose(-1, -2).flatten(1).numpy()
        fields["action_ee"] = ee
        targets = np.concatenate((controls, ee[:, :9]), axis=-1)

    path = make_store([steps], **fields)
    options = {"sensor_modalities": ["joint_state", "point_cloud"], "action_key": key, "horizon": steps, "obs_horizon": 2}
    dataset: DemonstrationDataset
    policy: DP3 | R3D
    if auxiliary:
        dataset = R3DDataset(path, **options, use_aux_ee=True)
        policy = R3D(
            steps, 2, steps - 1, dataset.action_dim, state_dim=19, state_out_dim=4, use_aux_ee=True,
            pc_encoder_config={"embed_dim": 8, "num_group": 2, "group_size": 2}, embedding_dim=8,
            timestep_embed_dim=8, depth=1, num_heads=2, mlp_dim=16,
        )
    else:
        dataset = DemonstrationDataset(path, **options)
        policy = DP3(
            steps, 2, steps - 1, dataset.action_dim, encoder_type="dp3", state_dim=19, state_key="joint_state",
            pc_dim=3, pc_out_dim=8, num_points=4, state_out_dim=4, diffusion_step_embed_dim=8,
            down_dims=(8,), n_groups=2, center_rotvec=(key == "action_rotvec"),
        )
    dims = {"action": dataset.action_dim, "point_cloud": 3, "joint_state": 19}
    initialize_policy(policy, SimpleNamespace(normalization=dict.fromkeys(dims, "limits")), dataset, dims)
    return dataset, policy.eval(), torch.from_numpy(targets), torch.from_numpy(controls)


def test_dataset_action_roundtrip(action_case):
    dataset, policy, targets, _ = action_case
    raw = dataset[0]["action"].unsqueeze(0)
    torch.testing.assert_close(raw[0], targets)
    encoded = policy._encode_actions(raw)
    # This window spans the whole fitting split and every channel varies.
    torch.testing.assert_close(encoded.amin(dim=1), -torch.ones_like(encoded[:, 0]))
    torch.testing.assert_close(encoded.amax(dim=1), torch.ones_like(encoded[:, 0]))
    if dataset.action_key == "action_rotvec":
        centered = policy.normalizer["action"].unnormalize(encoded).unflatten(-1, (-1, 22))
        physical = raw.unflatten(-1, (-1, 22))
        rx_pi = torch.diag(torch.tensor([1., -1., -1.], dtype=torch.float64))
        expected_rotation = rx_pi @ rotation_matrix(physical[..., 3:6])
        torch.testing.assert_close(rotation_matrix(centered[..., 3:6]), expected_rotation, atol=2e-6, rtol=0)
    assert_physical_actions(policy._decode_actions(encoded), targets.unsqueeze(0), dataset.action_key)


def test_deployed_action_chunk_reaches_environment(action_case):
    dataset, policy, _, controls = action_case
    sample = dataset[0]
    observation = {key: value[0].numpy() for key, value in sample["obs"].items()}
    # Replay a known decoder output to exercise deployment unnormalization and slicing.
    decoder_target = sample["action"].unsqueeze(0)
    if dataset.action_key == "action_rotvec":
        decoder_target = rebase_eef_rotvec(decoder_target)
    prediction = policy.normalizer["action"].normalize(decoder_target)
    received = []

    class FakeEnv:
        def step(self, action):
            received.append(action.copy())
            self.action_cnt = len(received)
            done = self.action_cnt == len(controls) - 1
            return observation, 0.0, done, False, {"success": done, "success_condition": done, "executed_joint_action": action}

    options = {"agent": policy, "inference_steps": 2, "action_steps": None, "rgb_preprocessing": {}, "control_dt_s": 0.1}
    runner = (DexJoCoRunner("test", data_processing={}, **options) if dataset.action_key == "action_rotvec"
              else SimRunner("test", **options))
    recorded: list[np.ndarray] = []
    with (
        patch.object(policy.obs_encoder, "forward", return_value=torch.zeros(1, 1, 8)),
        patch.object(policy.action_decoder, "predict_action", return_value=prediction) as decoder,
    ):
        runner._run_episode(FakeEnv(), observation, episode_seed=None if dataset.action_key == "action_rotvec" else 7, actions=recorded)
    decoder.assert_called_once()
    assert decoder.call_args.args[1] == prediction.shape
    assert all(isinstance(action, np.ndarray) and action.dtype == np.float32 for action in received)
    # Two observations leave row 0 in history. The environment consumes only primary control channels.
    np.testing.assert_array_equal(recorded, received)
    assert_physical_actions(torch.from_numpy(np.stack(received)), controls[1:], dataset.action_key)
