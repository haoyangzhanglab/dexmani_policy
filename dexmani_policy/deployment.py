"""Policy restoration and physical action prediction for simulation and real robots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from dexmani_policy.common.actions import validate_action_steps
from dexmani_policy.common.io import load_checkpoint
from dexmani_policy.common.observations import (
    POINT_CLOUD_FIELDS,
    frame_dtype,
    observation_tensors,
    validate_frame_array,
    validate_frames,
)
from dexmani_policy.models.build import build_policy

if TYPE_CHECKING:
    from dexmani_policy.policies.base import BasePolicy

__all__ = ["PolicyInfo", "PolicyRuntime", "load_policy"]


@dataclass(frozen=True)
class PolicyInfo:
    """Effective sampling settings, sensor history and physical control layout."""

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
    supports_rtc: bool
    control_dt_s: float
    data_processing: dict[str, Any] | None
    sampler: str | None = None
    timestep_spacing: str | None = None
    inference_init: str | None = None
    noise_shape: tuple[int, int] | None = None
    compile_mode: str | None = None


@torch.inference_mode(False)  # RTC needs ordinary weights even when the caller is in inference mode.
def load_policy(
    path: str | Path,
    *,
    weights: str | None = None,
    inference_steps: int | None = None,
    sampler: str | None = None,
    timestep_spacing: str | None = None,
    inference_init: str | None = None,
    action_steps: int | None = None,
    device: str | torch.device = "cuda:0",
    seed: int = 0,
    compile_mode: str | None = None,
) -> PolicyRuntime:
    """Restore the policy and its effective settings for inference or evaluation."""
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "checkpoints/latest.pt"
    path = path.resolve()
    checkpoint = load_checkpoint(path)
    cfg = checkpoint["effective_config"]
    step = checkpoint["global_step"]
    if weights is None:
        weights = "ema" if cfg["ema"] is not None else "raw"
    state_key = {"ema": "ema_model_state", "raw": "model_state"}[weights]
    state = checkpoint[state_key]
    if state is None:
        raise ValueError("Requested EMA weights are absent; select raw explicitly")
    del checkpoint

    # Override only the decoder. The recorded training recipe stays unchanged.
    policy_cfg = cfg["policy"].copy()
    decoder = policy_cfg.get("decoder", {}).copy()
    for key, value in (
        ("num_inference_steps", inference_steps),
        ("sampler", sampler),
        ("timestep_spacing", timestep_spacing),
        ("inference_init", inference_init),
    ):
        if value is not None:
            if key not in decoder:
                raise ValueError(f"{cfg['policy_name']} does not support overriding {key}")
            decoder[key] = value
    if decoder:
        policy_cfg["decoder"] = decoder

    with torch.random.fork_rng(devices=[]):
        model = build_policy(dict(cfg, policy=policy_cfg), state_dict=state)
    model.to(device=device, dtype=torch.float32).eval()
    if policy_cfg["encoder"].get("rgb", {}).get("tune_mode") == "lora":
        rgb_encoder = model.obs_encoder.rgb_encoder
        rgb_encoder.backbone = rgb_encoder.backbone.merge_and_unload(safe_merge=True)
    # RTC only differentiates the noisy action, never the deployed weights.
    model.requires_grad_(False)
    if compile_mode is not None:
        model.compile_backbone(mode=compile_mode)
    steps = cfg["n_action_steps"] if action_steps is None else action_steps
    info = PolicyInfo(
        checkpoint_path=str(path),
        weights=weights,
        inference_steps=decoder.get("num_inference_steps", 1),
        sampler=decoder.get("sampler"),
        timestep_spacing=decoder.get("timestep_spacing"),
        inference_init=decoder.get("inference_init"),
        compile_mode=compile_mode,
        noise_shape=model.noise_shape,
        task_name=cfg["task_name"],
        observation_fields=tuple(cfg["dataset"]["sensor_modalities"]),
        n_obs_steps=cfg["n_obs_steps"],
        n_action_steps=validate_action_steps(steps, model.future_steps),
        future_steps=model.future_steps,
        control_action_dim=cfg["shape_meta"]["action"][-1],
        action_mode={"action": "joint", "action_ee": "eef", "action_rotvec": "eef_rotvec"}[cfg["action_key"]],
        supports_rtc=model.supports_rtc,
        control_dt_s=cfg["control_dt_s"],
        data_processing=cfg["data_processing"],
    )
    return PolicyRuntime(model, info, config=cfg, global_step=step, seed=seed)


class PolicyRuntime:
    """Hold one deployed policy and its independent per-episode sampling generator."""

    def __init__(
        self, model: BasePolicy, info: PolicyInfo, *, config: dict[str, Any], global_step: int, seed: int
    ) -> None:
        self.model = model
        self.info = info
        self.config = config
        self.global_step = global_step
        self.policy_name = config["policy_name"]
        self.action_key = config["action_key"]
        self.training_action_steps = config["n_action_steps"]
        self.observation_shapes = {key: tuple(config["shape_meta"][key]) for key in info.observation_fields}
        self.calibrated_rgb_hw = (
            self.observation_shapes["rgb"][:2] if "camera_intrinsic" in self.observation_shapes else None
        )
        self.generator = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)

    def check_point_count(self, available: int) -> None:
        patch = self.config["policy"]["encoder"].get("patch")
        if patch is not None:
            required = max(patch["num_patches"], patch["group_size"])
            if min(available, patch["num_points"]) < required:
                raise ValueError(f"point_cloud: encoder requires at least {required} points")

    def reset_episode(self, *, seed: int | None = None) -> None:
        self.generator.manual_seed(self.generator.initial_seed() if seed is None else seed)

    def prepare_observations(self, observation: Mapping[str, NDArray[Any]]) -> dict[str, torch.Tensor]:
        n_obs_steps = self.info.n_obs_steps
        batch = {}
        for name, shape in self.observation_shapes.items():
            width = shape[-1]
            value = np.asarray(observation[name])
            validate_frame_array(name, value, width=width)
            if len(value) < n_obs_steps:
                raise ValueError(f"Policy history {name} requires at least {n_obs_steps} frames")
            value = value[-n_obs_steps:]
            if name in POINT_CLOUD_FIELDS:
                value = value[..., :width]
            elif name == "rgb" and self.calibrated_rgb_hw is not None and value.shape[1:3] != self.calibrated_rgb_hw:
                raise ValueError(f"Calibrated RGB requires resolution {self.calibrated_rgb_hw}")
            value = np.ascontiguousarray(value, dtype=frame_dtype(name))
            validate_frames(name, value)
            batch[name] = value[None]
        tensors = observation_tensors(batch, self.config["policy"]["encoder"].get("rgb"))
        return {name: tensor.to(self.generator.device, non_blocking=True) for name, tensor in tensors.items()}

    def predict(
        self,
        observation: Mapping[str, NDArray[Any]],
        *,
        noise: NDArray[np.float32] | torch.Tensor | None = None,
        rtc_prefix: NDArray[np.float32] | None = None,
        delay_steps: int = 0,
        rtc_guidance_cap: float = 0.0,
    ) -> NDArray[np.float32]:
        """Predict a full physical action chunk starting at the last observed frame.

        Args:
            observation: Unbatched sensor histories, oldest frame first.
            noise: Optional initial sample of shape `info.noise_shape` for paired trials.
            rtc_prefix: Remaining physical commands from the previous plan, shaped [L, A].
            delay_steps: Number of prefix steps already committed to the controller.
            rtc_guidance_cap: Maximum RTC correction gain. Zero disables guidance.

        Returns:
            Float32 actions of shape [future_steps, control_action_dim]. The caller
            chooses how many steps to execute before replanning.
        """
        initial_noise = None if noise is None else torch.as_tensor(noise).unsqueeze(0)
        prefix = None if rtc_prefix is None else torch.from_numpy(np.ascontiguousarray(rtc_prefix)).unsqueeze(0)
        observations = self.prepare_observations(observation)
        with torch.inference_mode(), torch.autocast(device_type=self.generator.device.type, enabled=False):
            prediction = self.model.predict_action(
                observations,
                generator=self.generator,
                noise=initial_noise,
                rtc_prefix=prefix,
                delay_steps=delay_steps,
                rtc_guidance_cap=rtc_guidance_cap,
            )
        expected = (1, self.info.future_steps, self.info.control_action_dim)
        if prediction.shape != expected:
            raise ValueError(f"Physical policy prediction requires shape {expected}, got {tuple(prediction.shape)}")
        actions = prediction[0].to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite physical policy prediction")
        return actions

    def warmup(
        self, observation: Mapping[str, NDArray[Any]], *, rtc_delay: int = 0, rtc_guidance_cap: float | None = None
    ) -> None:
        generator_state = self.generator.get_state()
        try:
            prefix = self.predict(observation)
            if rtc_guidance_cap is not None:
                self.predict(observation, rtc_prefix=prefix, delay_steps=rtc_delay, rtc_guidance_cap=rtc_guidance_cap)
        finally:
            self.generator.set_state(generator_state)
