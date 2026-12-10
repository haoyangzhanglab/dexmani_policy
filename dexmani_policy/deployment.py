"""仿真与真机共用的策略恢复、观测准备及物理动作输出。"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dexmani_policy.common.checkpoint import load_checkpoint
from dexmani_policy.common.config import (
    POINT_CLOUD_FIELDS,
    InvalidObservationError,
    instantiate_policy,
    validate_observation_shape,
    validate_point_cloud,
)
from dexmani_policy.common.image_util import preprocess_rgb

__all__ = ["PolicyInfo", "PolicyRuntime", "load_policy"]


@dataclass(frozen=True)
class PolicyInfo:
    checkpoint_path: str
    weights: str
    inference_steps: int
    task_name: str
    observation_fields: tuple[str, ...]
    n_obs_steps: int
    n_action_steps: int
    future_steps: int
    control_action_dim: int
    action_mode: str
    rgb_preprocessing: dict
    supports_rtc: bool
    control_dt_s: float
    data_processing: dict | None


def observation_settings(cfg):
    dataset = cfg["dataset"]
    dims = {key: cfg["normalization_dims"][key] for key in dataset["sensor_modalities"]}
    rgb = {
        "resize_hw": dataset.get("rgb_preprocess_size"),
        "crop_hw": dataset.get("rgb_random_crop_size"),
    } if "rgb" in dims else {}
    return dims, rgb


def load_policy(path, *, weights=None, inference_steps=None, device="cuda:0", seed=0):
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = (path / "checkpoints/latest.pt").resolve()
    agent, cfg, weights, _ = restore_policy(path, weights=weights, inference_steps=inference_steps, device=device)
    dims, rgb = observation_settings(cfg)
    info = PolicyInfo(
        checkpoint_path=str(path),
        weights=weights,
        inference_steps=cfg["agent"]["decoder"]["num_inference_steps"],
        task_name=cfg["task_name"],
        observation_fields=tuple(dims),
        n_obs_steps=cfg["n_obs_steps"],
        n_action_steps=cfg["n_action_steps"],
        future_steps=agent.future_steps,
        control_action_dim=cfg["agent"]["action_dim"],
        action_mode={"action": "joint", "action_ee": "eef", "action_rotvec": "eef_rotvec"}[cfg["action_key"]],
        rgb_preprocessing=rgb,
        supports_rtc=agent.supports_rtc,
        control_dt_s=cfg["control_dt_s"],
        data_processing=cfg["data_processing"],
    )
    return PolicyRuntime(agent, info, observation_dims=dims, seed=seed)


class PolicyRuntime:
    def __init__(self, agent, info, *, observation_dims, seed):
        import torch

        self.agent = agent
        self.info = info
        self.observation_dims = observation_dims
        self.generator = torch.Generator(device=next(agent.parameters()).device).manual_seed(seed)

    def reset_episode(self):
        self.generator.manual_seed(self.generator.initial_seed())

    def predict(self, observation, *, rtc_prefix=None, delay_steps=0, rtc_guidance_cap=0.0):
        import torch

        info = self.info
        if rtc_prefix is not None or type(delay_steps) is not int or delay_steps or rtc_guidance_cap:
            if not info.supports_rtc:
                raise NotImplementedError(f"{type(self.agent).__name__} does not support RTC")
            if type(delay_steps) is not int or delay_steps < 0:
                raise ValueError("delay_steps must be a nonnegative integer")
            if not math.isfinite(rtc_guidance_cap) or rtc_guidance_cap < 0:
                raise ValueError("RTC guidance cap must be finite and nonnegative")
            if rtc_prefix is None and delay_steps:
                raise ValueError("delay_steps must be zero without an RTC prefix")
        if rtc_prefix is not None:
            prefix = np.asarray(rtc_prefix)
            if prefix.ndim != 2 or prefix.shape[1] != info.control_action_dim or prefix.dtype.kind not in "fiu":
                raise ValueError(f"Physical RTC prefix requires real actions of shape [L, {info.control_action_dim}]")
            if not delay_steps <= len(prefix) <= info.future_steps:
                raise ValueError("Require delay_steps <= RTC prefix length <= future_steps")
            prefix = contiguous_numpy(prefix, dtype=np.float32)
            if not np.isfinite(prefix).all():
                raise ValueError("Nonfinite physical RTC prefix")
            rtc_prefix = None
            if len(prefix) and rtc_guidance_cap > 0:
                rtc_prefix = torch.from_numpy(prefix).unsqueeze(0).to(self.generator.device)
        return predict_actions(
            self.agent, observation, observation_dims=self.observation_dims, rgb_preprocessing=info.rgb_preprocessing,
            generator=self.generator, rtc_prefix=rtc_prefix,
            delay_steps=delay_steps, rtc_guidance_cap=rtc_guidance_cap,
        )

    def warmup(self, observation, *, rtc_delay=0, rtc_guidance_cap=None):
        generator_state = self.generator.get_state()
        try:
            prefix = self.predict(observation)
            if rtc_guidance_cap is not None:
                self.predict(observation, rtc_prefix=prefix, delay_steps=rtc_delay,
                             rtc_guidance_cap=rtc_guidance_cap)
        finally:
            self.generator.set_state(generator_state)

    def close(self):
        self.agent = None


def contiguous_numpy(value, dtype=None):
    with np.errstate(over="ignore"):
        value = np.asarray(value, dtype=dtype, order="C")
    # Singleton 轴的负 stride 也可能被 NumPy 视为连续，Torch 不接受它。
    if any(stride < 0 for stride in value.strides):
        value = value.copy(order="C")
    return value


def prepare_observations(observation, *, observation_dims, n_obs_steps, rgb_preprocessing, device):
    import torch

    tensors = {}
    for name, width in observation_dims.items():
        value = np.asarray(observation[name])
        if value.ndim < 2 or value.dtype.kind not in "uif":
            raise InvalidObservationError(
                f"Policy history {name} requires real numeric (T, ...) input, got {value.shape}, {value.dtype}"
            )
        if len(value) < n_obs_steps:
            raise InvalidObservationError(f"Policy history {name} requires at least {n_obs_steps} frames")
        value = value[-n_obs_steps:]
        validate_observation_shape(name, value.shape[1:], width=width)
        if name in POINT_CLOUD_FIELDS:
            value = contiguous_numpy(value[..., :width], dtype=np.float32)
            validate_point_cloud(name, value)
        elif name == "rgb":
            if value.dtype != np.uint8:
                raise InvalidObservationError("RGB input requires dtype uint8")
            value = contiguous_numpy(value)
        else:
            value = contiguous_numpy(value, dtype=np.float32)
            if not np.isfinite(value).all():
                raise InvalidObservationError(f"Nonfinite policy observation: {name}")
        tensors[name] = torch.from_numpy(value)
    if "rgb" in tensors:
        preprocess_rgb(tensors, **rgb_preprocessing)
    return {name: tensor.unsqueeze(0).to(device) for name, tensor in tensors.items()}


def predict_actions(agent, observation, *, observation_dims, rgb_preprocessing, generator=None, **kwargs):
    """返回由策略解码并反归一化的完整未来动作窗口。"""
    import torch

    device = next(agent.parameters()).device
    observations = prepare_observations(
        observation, observation_dims=observation_dims, device=device,
        n_obs_steps=agent.n_obs_steps, rgb_preprocessing=rgb_preprocessing,
    )
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        result = agent.predict_action(observations, generator=generator, **kwargs)
    prediction = result["future_actions"]
    expected = (1, agent.future_steps, agent.action_dim)
    if tuple(prediction.shape) != expected:
        raise ValueError(f"Physical policy prediction requires shape {expected}, got {tuple(prediction.shape)}")
    actions = prediction[0].to(device="cpu", dtype=torch.float32).contiguous().numpy()
    if not np.isfinite(actions).all():
        raise ValueError("Nonfinite physical policy prediction")
    return actions


def restore_policy(path, *, weights, inference_steps, device):
    from dexmani_policy.common.pytorch_util import get_rng_state, set_rng_state

    checkpoint = load_checkpoint(path)
    cfg = checkpoint.effective_config
    step = checkpoint.global_step
    if weights is None:
        weights = "ema" if cfg["training"]["use_ema"] else "raw"
    if weights not in {"ema", "raw"}:
        raise ValueError("weights must be ema or raw")
    state = checkpoint.ema_model_state if weights == "ema" else checkpoint.model_state
    if state is None:
        raise ValueError("Requested EMA weights are absent; select raw explicitly")
    del checkpoint
    if inference_steps is not None:
        cfg["agent"]["decoder"]["num_inference_steps"] = inference_steps
    rng_state = get_rng_state()
    try:
        agent = instantiate_policy(cfg)
    finally:
        set_rng_state(rng_state)

    agent.configure_normalizer(cfg["normalization_dims"], cfg["normalization"])
    agent.load_for_inference(state, device)
    return agent, cfg, weights, step
