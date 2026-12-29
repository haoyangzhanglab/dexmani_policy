"""Policy restoration and physical action prediction for simulation and real robots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from dexmani_policy.common.actions import validate_action_steps
from dexmani_policy.common.io import load_checkpoint
from dexmani_policy.common.observations import (
    POINT_CLOUD_FIELDS,
    frame_dtype,
    observation_tensors,
    resolve_pc_dim,
    validate_frame_array,
    validate_frames,
)
from dexmani_policy.policies.build import build_policy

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
    data_processing: dict[str, Any]

    sampler: str | None
    timestep_spacing: str | None
    inference_init: str | None
    noise_shape: tuple[int, int] | None
    compile_mode: str | None
    refresh_interval: int | None


def select_weights(checkpoint: dict[str, Any], weights: str | None) -> tuple[str, Mapping[str, Tensor]]:
    """Default to the EMA teacher when the training recipe includes one."""
    if weights is None:
        weights = "ema" if checkpoint["effective_config"]["ema"] is not None else "raw"
    state_key = {"ema": "ema_model_state", "raw": "model_state"}[weights]
    state = checkpoint[state_key]
    if state is None:
        raise ValueError("Requested EMA weights are absent; select raw explicitly")
    return weights, state


def inference_config(cfg: dict[str, Any], **options: str | int | None) -> dict[str, Any]:
    """Apply inference overrides while preserving the checkpoint recipe for the runtime."""
    overrides = {key: value for key, value in options.items() if value is not None}
    if not overrides:
        return cfg

    policy_cfg = cfg["policy"].copy()
    if "refresh_interval" in overrides:
        encoder = policy_cfg.get("encoder", {})
        if "refresh_interval" not in encoder:
            raise ValueError(f"{cfg['policy_name']} does not support overriding refresh_interval")
        policy_cfg["encoder"] = dict(encoder, refresh_interval=overrides.pop("refresh_interval"))

    if overrides:
        decoder = policy_cfg.get("decoder", {})
        for key in overrides:
            if key not in decoder:
                raise ValueError(f"{cfg['policy_name']} does not support overriding {key}")
        policy_cfg["decoder"] = decoder | overrides
    return dict(cfg, policy=policy_cfg)


def build_policy_info(
    cfg: dict[str, Any],
    model: BasePolicy,
    path: Path,
    *,
    weights: str,
    action_steps: int | None,
    compile_mode: str | None,
) -> PolicyInfo:
    decoder = cfg["policy"].get("decoder", {})
    execution_steps = cfg["n_action_steps"] if action_steps is None else action_steps
    action_modes = {"action": "joint", "action_ee": "eef", "action_rotvec": "eef_rotvec"}

    return PolicyInfo(
        checkpoint_path=str(path),
        weights=weights,
        # Direct predictors generate the full sequence in one pass.
        inference_steps=decoder["num_inference_steps"] if model.noise_shape is not None else 1,
        sampler=decoder.get("sampler"),
        timestep_spacing=decoder.get("timestep_spacing"),
        inference_init=decoder.get("inference_init"),
        refresh_interval=cfg["policy"].get("encoder", {}).get("refresh_interval"),
        compile_mode=compile_mode,
        noise_shape=model.noise_shape,
        task_name=cfg["task_name"],
        observation_fields=tuple(cfg["dataset"]["sensor_modalities"]),
        n_obs_steps=cfg["n_obs_steps"],
        # Replanning can leave a tail of predicted actions unexecuted.
        n_action_steps=validate_action_steps(execution_steps, model.future_steps),
        future_steps=model.future_steps,
        control_action_dim=cfg["shape_meta"]["action"][-1],
        action_mode=action_modes[cfg["action_key"]],
        supports_rtc=model.supports_rtc,
        control_dt_s=cfg["control_dt_s"],
        data_processing=cfg["data_processing"],
    )


@torch.inference_mode(False)  # RTC needs ordinary weights even when the caller is in inference mode.
def load_policy(
    path: str | Path,
    *,
    weights: str | None = None,
    inference_steps: int | None = None,
    sampler: str | None = None,
    timestep_spacing: str | None = None,
    inference_init: str | None = None,
    refresh_interval: int | None = None,
    action_steps: int | None = None,
    device: str | torch.device = "cuda:0",
    seed: int = 0,
    compile_mode: str | None = None,
) -> PolicyRuntime:
    """Restore a run directory or checkpoint file, preferring EMA weights when configured.

    The runtime exposes effective sampling settings in `info` and the training recipe
    in `config`. Overriding `action_steps` changes only when to replan.
    """
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "checkpoints/latest.pt"
    path = path.resolve()

    checkpoint = load_checkpoint(path)
    train_cfg = checkpoint["effective_config"]
    global_step = checkpoint["global_step"]
    weights, state_dict = select_weights(checkpoint, weights)
    del checkpoint  # Release the optimizer state and unused weights before building the model.

    inference_cfg = inference_config(
        train_cfg,
        num_inference_steps=inference_steps,
        sampler=sampler,
        timestep_spacing=timestep_spacing,
        inference_init=inference_init,
        refresh_interval=refresh_interval,
    )

    # Model initialization must leave the caller's CPU random stream unchanged.
    with torch.random.fork_rng(devices=[]):
        model = cast("BasePolicy", build_policy(inference_cfg, state_dict=state_dict))

    model.to(device=device, dtype=torch.float32).eval()
    model.prepare_for_inference()

    # RTC needs gradients only with respect to the noisy action.
    model.requires_grad_(False)
    if compile_mode is not None:
        model.compile_backbone(mode=compile_mode)

    info = build_policy_info(
        inference_cfg, model, path, weights=weights, action_steps=action_steps, compile_mode=compile_mode
    )
    return PolicyRuntime(model, info, config=train_cfg, global_step=global_step, seed=seed)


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
        self.rgb_config = config["policy"]["encoder"]["rgb"] if "rgb" in self.observation_shapes else None
        # The stored intrinsics refer to the original sensor resolution.
        self.calibrated_rgb_hw = (
            self.observation_shapes["rgb"][:2] if "camera_intrinsic" in self.observation_shapes else None
        )

        device = next(model.parameters()).device
        self.generator = torch.Generator(device=device).manual_seed(seed)

    def check_point_count(self, available: int) -> None:
        self.model.check_point_count(available)

    def reset_episode(self, *, seed: int | None = None) -> None:
        self.model.episode_state = None
        if seed is None:
            seed = self.generator.initial_seed()
        self.generator.manual_seed(seed)

    def prepare_observations(self, observation: Mapping[str, NDArray[Any]]) -> dict[str, Tensor]:
        """Select the latest history and apply the same sensor layout as the training batches."""
        batch = {}
        for name, shape in self.observation_shapes.items():
            width = shape[-1]
            frames = np.asarray(observation[name])[-self.info.n_obs_steps :]
            validate_frame_array(name, frames, width=width)

            if name == "point_cloud" and self.model.adaptive_pc_dim:
                resolve_pc_dim(frames.shape[-1], pc_dim=width)
            elif name in POINT_CLOUD_FIELDS:
                frames = frames[..., :width]
            elif name == "rgb" and self.calibrated_rgb_hw is not None and frames.shape[1:3] != self.calibrated_rgb_hw:
                raise ValueError(f"Calibrated RGB requires resolution {self.calibrated_rgb_hw}")

            frames = np.ascontiguousarray(frames, dtype=frame_dtype(name))
            validate_frames(name, frames)
            batch[name] = frames[None]

        tensors = observation_tensors(batch, self.rgb_config)
        return {name: tensor.to(self.generator.device, non_blocking=True) for name, tensor in tensors.items()}

    def predict(
        self,
        observation: Mapping[str, NDArray[Any]],
        *,
        noise: NDArray[np.float32] | Tensor | None = None,
        rtc_prefix: NDArray[np.float32] | None = None,
        delay_steps: int = 0,
        rtc_guidance_cap: float = 0.0,
    ) -> NDArray[np.float32]:
        """Return float32 physical actions [future_steps, control_action_dim] from the last observation.

        Supply unbatched histories oldest first and optional noise of shape `info.noise_shape`.
        For RTC, pass the previous plan's remaining commands [L, A] in physical units.
        The first `delay_steps` are committed. A zero guidance cap disables correction.
        """
        observations = self.prepare_observations(observation)

        sampling: dict[str, Any] = {}
        if self.info.noise_shape is not None:
            sampling["generator"] = self.generator
        if noise is not None:
            sampling["noise"] = torch.as_tensor(noise).unsqueeze(0)

        if rtc_prefix is not None:
            sampling["rtc_prefix"] = torch.from_numpy(np.ascontiguousarray(rtc_prefix)).unsqueeze(0)
        if delay_steps or rtc_guidance_cap:
            sampling.update(delay_steps=delay_steps, rtc_guidance_cap=rtc_guidance_cap)

        with torch.inference_mode(), torch.autocast(device_type=self.generator.device.type, enabled=False):
            prediction, next_state = self.model.predict_step(observations, **sampling)

        expected_shape = (1, self.info.future_steps, self.info.control_action_dim)
        if prediction.shape != expected_shape:
            raise ValueError(
                f"Physical policy prediction requires shape {expected_shape}, got {tuple(prediction.shape)}"
            )

        actions = prediction[0].to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite physical policy prediction")
        if next_state is not None:
            self.model.episode_state = next_state
        return actions

    def warmup(
        self, observation: Mapping[str, NDArray[Any]], *, rtc_delay: int = 0, rtc_guidance_cap: float | None = None
    ) -> None:
        # Warmup must not advance the sampling generator or recurrent observations.
        generator_state = self.generator.get_state()
        episode_state = self.model.episode_state
        try:
            prefix = self.predict(observation)
            if rtc_guidance_cap is not None:
                self.predict(observation, rtc_prefix=prefix, delay_steps=rtc_delay, rtc_guidance_cap=rtc_guidance_cap)
        finally:
            self.model.episode_state = episode_state
            self.generator.set_state(generator_state)
