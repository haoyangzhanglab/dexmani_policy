"""仿真与真机共用的策略恢复、观测准备及物理动作输出。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dexmani_policy.common.camera import preprocess_rgb
from dexmani_policy.common.io import load_checkpoint
from dexmani_policy.common.observations import POINT_CLOUD_FIELDS, frame_dtype, validate_frame_array, validate_frames
from dexmani_policy.common.validation import nonnegative_float
from dexmani_policy.models.build import build_policy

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
    sampler: str | None = None


def load_policy(path, *, weights=None, inference_steps=None, sampler=None, device="cuda:0", seed=0):
    """Restore the policy and its effective settings for inference or evaluation."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = (path / "checkpoints/latest.pt").resolve()
    checkpoint = load_checkpoint(path)
    cfg = checkpoint["effective_config"]
    step = checkpoint["global_step"]
    if weights is None:
        weights = "ema" if cfg["training"]["use_ema"] else "raw"
    state_key = {"ema": "ema_model_state", "raw": "model_state"}[weights]
    state = checkpoint[state_key]
    if state is None:
        raise ValueError("Requested EMA weights are absent; select raw explicitly")
    del checkpoint

    # Keep the checkpoint's training recipe intact when overriding the sampling protocol.
    decoder = cfg["policy"]["decoder"].copy()
    if inference_steps is not None:
        decoder["num_inference_steps"] = inference_steps
    if sampler is not None:
        if "sampler" not in decoder:
            raise ValueError("DDIM and DDPM samplers require a diffusion policy")
        decoder["sampler"] = sampler

    inference_cfg = dict(cfg, policy=dict(cfg["policy"], decoder=decoder))
    # Construct on CPU without advancing the caller's Torch RNG.
    with torch.random.fork_rng(devices=[]):
        model = build_policy(inference_cfg, state_dict=state)
    model.to(device=device, dtype=torch.float32).eval()
    if "rgb" in cfg["policy"]["encoder"] and model.obs_encoder.rgb_encoder.tune_mode == "lora":
        rgb_encoder = model.obs_encoder.rgb_encoder
        rgb_encoder.backbone = rgb_encoder.backbone.merge_and_unload(safe_merge=True)
    info = build_policy_info(inference_cfg, model, path, weights)
    return PolicyRuntime(model, info, config=cfg, global_step=step, seed=seed)


def build_policy_info(cfg, model, path, weights) -> PolicyInfo:
    dataset = cfg["dataset"]
    decoder = cfg["policy"]["decoder"]
    fields = tuple(dataset["sensor_modalities"])
    rgb = {
        "resize_hw": dataset.get("rgb_preprocess_size"),
        "crop_hw": dataset.get("rgb_random_crop_size"),
    } if "rgb" in fields else {}
    return PolicyInfo(
        checkpoint_path=str(path),
        weights=weights,
        inference_steps=decoder["num_inference_steps"],
        sampler=decoder.get("sampler"),
        task_name=cfg["task_name"],
        observation_fields=fields,
        n_obs_steps=cfg["n_obs_steps"],
        n_action_steps=cfg["n_action_steps"],
        future_steps=model.future_steps,
        control_action_dim=cfg["shape_meta"]["action"][-1],
        action_mode={"action": "joint", "action_ee": "eef", "action_rotvec": "eef_rotvec"}[cfg["action_key"]],
        rgb_preprocessing=rgb,
        supports_rtc=model.supports_rtc,
        control_dt_s=cfg["control_dt_s"],
        data_processing=cfg["data_processing"],
    )


class PolicyRuntime:
    def __init__(self, model, info, *, config, global_step, seed):
        self.model = model
        self.info = info
        self.config = config
        self.global_step = global_step
        self.observation_dims = {key: config["shape_meta"][key][-1] for key in info.observation_fields}
        self.generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)

    def reset_episode(self, *, seed=None):
        self.generator.manual_seed(self.generator.initial_seed() if seed is None else seed)

    def prepare_observations(self, observation):
        n_obs_steps = self.info.n_obs_steps
        tensors = {}
        for name, width in self.observation_dims.items():
            value = np.asarray(observation[name])
            validate_frame_array(name, value, width=width)
            if len(value) < n_obs_steps:
                raise ValueError(f"Policy history {name} requires at least {n_obs_steps} frames")
            value = value[-n_obs_steps:]
            if name in POINT_CLOUD_FIELDS:
                value = value[..., :width]
            value = np.ascontiguousarray(value, dtype=frame_dtype(name))
            validate_frames(name, value)
            tensors[name] = torch.from_numpy(value).unsqueeze(0)
        if "rgb" in tensors:
            preprocess_rgb(tensors, **self.info.rgb_preprocessing)
        return {name: tensor.to(self.generator.device, non_blocking=True) for name, tensor in tensors.items()}

    def prepare_rtc_prefix(self, rtc_prefix, delay_steps, rtc_guidance_cap):
        info = self.info
        if type(delay_steps) is not int or delay_steps < 0:
            raise ValueError("delay_steps must be a nonnegative integer")
        nonnegative_float(rtc_guidance_cap, "rtc_guidance_cap")
        if not info.supports_rtc and (rtc_prefix is not None or delay_steps or rtc_guidance_cap):
            raise NotImplementedError(f"{type(self.model).__name__} does not support RTC")
        if rtc_prefix is None:
            if delay_steps:
                raise ValueError("delay_steps must be zero without an RTC prefix")
            return None

        prefix = np.asarray(rtc_prefix)
        if prefix.ndim != 2 or prefix.shape[1] != info.control_action_dim or prefix.dtype.kind not in "fiu":
            raise ValueError(f"Physical RTC prefix requires real actions of shape [L, {info.control_action_dim}]")
        if not delay_steps <= len(prefix) <= info.future_steps:
            raise ValueError("Require delay_steps <= RTC prefix length <= future_steps")
        prefix = np.ascontiguousarray(prefix, dtype=np.float32)
        if not np.isfinite(prefix).all():
            raise ValueError("Nonfinite physical RTC prefix")
        if not len(prefix) or rtc_guidance_cap == 0:
            return None
        return torch.from_numpy(prefix).unsqueeze(0).to(self.generator.device, non_blocking=True)

    def predict(self, observation, *, rtc_prefix=None, delay_steps=0, rtc_guidance_cap=0.0):
        """返回由策略解码并反归一化的完整未来动作窗口。"""
        info = self.info
        device = self.generator.device
        prefix = self.prepare_rtc_prefix(rtc_prefix, delay_steps, rtc_guidance_cap)
        observations = self.prepare_observations(observation)
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            prediction = self.model.predict_action(
                observations, generator=self.generator, rtc_prefix=prefix,
                delay_steps=delay_steps, rtc_guidance_cap=rtc_guidance_cap,
            )
        expected = (1, info.future_steps, info.control_action_dim)
        if prediction.shape != expected:
            raise ValueError(f"Physical policy prediction requires shape {expected}, got {tuple(prediction.shape)}")
        actions = prediction[0].to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite physical policy prediction")
        return actions

    def warmup(self, observation, *, rtc_delay=0, rtc_guidance_cap=None):
        generator_state = self.generator.get_state()
        try:
            prefix = self.predict(observation)
            if rtc_guidance_cap is not None:
                self.predict(observation, rtc_prefix=prefix, delay_steps=rtc_delay,
                             rtc_guidance_cap=rtc_guidance_cap)
        finally:
            self.generator.set_state(generator_state)
