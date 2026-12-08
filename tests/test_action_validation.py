from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import zarr
from omegaconf import OmegaConf

from dexmani_policy.common.config import InvalidObservationError
from dexmani_policy.common.normalizer import LinearNormalizer
from dexmani_policy.datasets.demonstration import DemonstrationDataset
from dexmani_policy.datasets.variants.r3d import R3DDataset
from dexmani_policy.training.data import fit_action_normalizer
from dexmani_policy.training.initialization import build_policy


@pytest.mark.parametrize("fit", [True, False], ids=["fresh_fit", "checkpoint_validation"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("field", ["action", "action_rotvec", "action_ee", "r3d_aux"])
def test_rejects_invalid_training_target(make_store, field, bad, fit):
    aux = field == "r3d_aux"
    key = "action" if aux else field
    physical = "action_ee" if aux else key
    width = 22 if key == "action_rotvec" else 19
    path = make_store([3, 7], **{physical: np.ones((7, width), dtype="f4")})
    options = {"sensor_modalities": [], "obs_horizon": 1, "action_key": key}
    dataset = R3DDataset(path, use_aux_ee=True, **options) if aux else DemonstrationDataset(path, **options)
    zarr.open_group(str(path), mode="a")["data/" + physical][4, 2] = bad
    with pytest.raises(InvalidObservationError) as error:
        if fit:
            normalizer = LinearNormalizer({"action": (dataset.action_dim,)})
            fit_action_normalizer(dataset, normalizer, center_rotvec=key == "action_rotvec")
        else:
            dataset.validate_training_data()
    for detail in (str(path), "field=" + physical, "episode=1", "row=4", "channel=(2,)"):
        assert detail in str(error.value)


def test_latent_and_arm_fit_share_one_pass(make_store):
    from dexmani_policy.agents.hand_prior.dexlatent import DexLatentHandPrior

    raw = np.random.default_rng(7).normal(size=(8, 19)).astype("f4")
    dataset = DemonstrationDataset(make_store([8], action=raw), sensor_modalities=[], obs_horizon=1)
    affine = {"scale": torch.arange(1, 13), "offset": torch.linspace(-1, 1, 12)}
    encode = DexLatentHandPrior().encode
    reference = LinearNormalizer({"action": (19,)})
    fit_action_normalizer(dataset, reference, hand_affine=affine)
    reference.fit_field("hand_latent", (
        encode(reference["action"].normalize(chunk)[:, 7:]) for chunk in dataset.iter_normalization_data("action")
    ))
    actual = LinearNormalizer({"action": (19,)})
    with patch.object(dataset.episode_store, "read_chunk", wraps=dataset.episode_store.read_chunk) as reads:
        fit_action_normalizer(dataset, actual, hand_affine=affine, encode_hand=encode)
    assert [c.args for c in reads.call_args_list] == [("action", 0, 3), ("action", 3, 6), ("action", 6, 8)]
    torch.testing.assert_close(actual.state_dict(), reference.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["fresh", "warm", "resume"])
def test_r3d_reads_each_training_field_once(make_store, mode):
    rng = np.random.default_rng(4)
    actions = rng.normal(size=(7, 19)).astype("f4")
    ee = rng.normal(size=(7, 21)).astype("f4")
    ee[:, 9:] = np.nan
    path = make_store([3, 7], action=actions, proprio=actions)
    group = zarr.open_group(str(path), mode="a")
    group.create_dataset("data/action_ee", data=ee, chunks=(2, 21))
    dataset = R3DDataset(path, sensor_modalities=["proprio"], obs_horizon=1, use_aux_ee=True)
    dims = {"action": 28, "proprio": 19}
    cfg = OmegaConf.create({"normalization_dims": dims, "normalization": dict.fromkeys(dims, "limits"),
                            "agent": {"_target_": "dexmani_policy.agents.policies.base.Policy"},
                            "training": {"device": "cpu"}})
    checkpoint = None if mode == "fresh" else SimpleNamespace(model_state={})
    with patch("dexmani_policy.training.initialization.create_policy") as create, patch.object(
        dataset.episode_store, "read_chunk", wraps=dataset.episode_store.read_chunk,
    ) as reads:
        model = create.return_value
        model.required_identity_fields = model.required_limits_fields = ()
        model.center_rotvec = False
        model.normalizer = LinearNormalizer({key: (width,) for key, width in dims.items()})
        build_policy(cfg, dataset, dims, checkpoint=checkpoint, resuming=mode == "resume")
        if mode == "fresh":
            expected = LinearNormalizer()
            expected.fit_field("action", [np.concatenate((actions, ee[:, :9]), axis=1)])
            torch.testing.assert_close(model.normalizer["action"].state_dict(), expected["action"].state_dict(),
                                       rtol=0, atol=0)
        else:
            model.load_weights.assert_called_once_with(checkpoint.model_state, "cpu")
    for key, chunk in (("proprio", 3), ("action", 3), ("action_ee", 2)):
        assert [c.args[1:] for c in reads.call_args_list if c.args[0] == key] == [
            (start, min(start + chunk, 7)) for start in range(0, 7, chunk)
        ]
