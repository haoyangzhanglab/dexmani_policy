import json
from types import SimpleNamespace

import imageio.v3 as iio
import numpy as np
import pytest

from dexmani_policy import replay_eval
from dexmani_policy.evaluation.artifact import save_artifact


def test_sim_camera_and_reset_configuration(monkeypatch):
    pytest.importorskip("dexmani_sim")
    from dexmani_sim.envs import base_env
    from dexmani_sim.envs.base_env import BaseEnv
    from dexmani_sim.envs.config import (
        ClutterConfig,
        ControlConfig,
        PhysXConfig,
        PointCloudConfig,
        RandomizationConfig,
        RenderConfig,
        StabilityConfig,
        reset_replay_env_kwargs,
        resolve_env_kwargs,
    )

    cameras = []

    def add_camera(**kwargs):
        cameras.append(kwargs)
        return SimpleNamespace(entity=SimpleNamespace(set_pose=lambda pose: None))

    env = BaseEnv.__new__(BaseEnv)
    env.scene = SimpleNamespace(add_camera=add_camera)
    env.robot = SimpleNamespace(links_by_name={k: SimpleNamespace(entity=None) for k in base_env.LINK_NAMES})
    monkeypatch.setattr(base_env, "XHandTactileSensor", lambda **kwargs: None)
    env.render_config = RenderConfig()
    env.load_sensors()
    assert (cameras[-1]["width"], cameras[-1]["height"]) == (320, 240)
    env.render_config = RenderConfig(camera_width=720, camera_height=405, shader_type="ibl",
                                     use_skybox=False, use_background_textures=False)
    env.load_sensors()
    assert (cameras[-1]["width"], cameras[-1]["height"]) == (720, 405)
    env.randomization = RandomizationConfig(randomize_table_height=True, randomize_light=True)
    env.physx = PhysXConfig(contact_offset=0.004)
    env.clutter_config = ClutterConfig(min_distance_between=0.12)
    env.stability = StabilityConfig(max_stability_retries=2)
    env.control = ControlConfig(control_mode="ee", arm_pd_gains={"stiffness": 2000})
    env.point_cloud_config = PointCloudConfig(hand_points=512, object_points=80)
    env.frame_skip, env.action_cnt_limit, env.success_hold_steps = 12, 180, 3
    scene = {"reset_replay": {"config": env.reset_configuration()}}
    kwargs = reset_replay_env_kwargs(json.loads(json.dumps(scene)))
    assert kwargs["camera_width"] == 720 and kwargs["camera_height"] == 405
    kwargs.update(control_mode="joint", camera_width=640, camera_height=480)
    resolved = resolve_env_kwargs("pour", **kwargs)
    assert resolved["render"] == RenderConfig(camera_width=640, camera_height=480, shader_type="ibl",
                                              use_skybox=False, use_background_textures=False)
    assert resolved["control"] == ControlConfig(arm_pd_gains={"stiffness": 2000})
    assert resolved["point_cloud"] == env.point_cloud_config
    assert resolved["physx"] == env.physx
    assert resolved["randomization"].randomize_table_height and resolved["randomization"].randomize_light
    assert resolved["stability"] == env.stability
    assert resolved["clutter"].min_distance_between == 0.12
    assert [resolved[k] for k in ("frame_skip", "action_cnt_limit", "success_hold_steps")] == [12, 180, 3]


@pytest.mark.parametrize(("steps", "early_stop"), [(0, False), (3, False), (3, True)])
def test_dexjoco_cli_replays_selected_episode(tmp_path, monkeypatch, steps, early_stop):
    pytest.importorskip("dexjoco")
    from dexjoco.policy_env import CONTROL_TIMESTEP

    width, height = 97, 63
    task = "bimanual_hanoi"
    actions = np.arange(steps * 44, dtype=np.float32).reshape(steps, 44)
    rngs = {k: np.random.RandomState(i) for i, k in enumerate(("reset_rng", "dynamics_rng", "visual_rng"))}
    for rng in rngs.values():
        rng.normal()  # Include cached Gaussian state at an episode boundary.
    metadata = {
        "simulator": "dexjoco", "task_name": task, "eval_seed": 5, "episode_index": 2, "episode_seed": None,
        "simulator_revision": "test", "action_space": "rotvec", "steps": steps, "dt": CONTROL_TIMESTEP,
        "terminated": False, "truncated": bool(steps), "success": False, "env_kwargs": {"render_width": 224, "num_points": 32},
        "rng_before_reset": {k: r.get_state() for k, r in rngs.items()}, "initial_state": {"pos": np.arange(3)},
    }
    path = save_artifact(tmp_path, actions, metadata)
    ep = {k: metadata[k] for k in ("episode_index", "success", "terminated", "truncated", "task_name")}
    ep.update(total_steps=steps, replay_artifact=path)
    if steps == 0:
        ep["failure_reason"] = "Invalid initial observation"
    (tmp_path / "result_details.json").write_text(json.dumps({
        "schema_version": 3, "seed_results": [{"eval_seed": 1, "episodes": []}, {
            "eval_seed": 5, "episodes": [{"episode_index": 0}, ep],
        }],
    }))

    class Env:
        def __init__(self, selected_task, *, render_width, render_height, seed, offsamples, action_format, render_mode):
            self.metadata = {"render_fps": 23.976}
            assert (selected_task, seed, action_format, render_mode) == (task, 5, "rotvec", "rgb_array")
            assert (render_width, render_height, offsamples) == (width, height, 0)
            for k in rngs:
                setattr(self, k, np.random.RandomState(99))
            self.state_machine = SimpleNamespace(step_count=0)
            self.data = SimpleNamespace(cam_xpos=np.zeros((1, 3)), cam_xmat=np.eye(3).reshape(1, 9))
            self.model = SimpleNamespace(camera=lambda name: SimpleNamespace(id=0), cam_fovy=[60],
                                         vis=SimpleNamespace(map=SimpleNamespace(zfar=10)), stat=SimpleNamespace(extent=1))
            self.renderer = SimpleNamespace(enable_depth_rendering=lambda: None, disable_depth_rendering=lambda: None)

        def obs(self):
            index = self.state_machine.step_count
            self.data.cam_xpos[0, 0] = index
            return {"pixels": {key: np.full((height, width, 3), index * 40, np.uint8)
                               for key in ("ego", "wrist_left", "wrist_right")}}

        def reset(self, *, options):
            assert options == {"initial_state": {"pos": [0, 1, 2]}}
            for k, r in rngs.items():
                np.testing.assert_array_equal(getattr(self, k).normal(size=3), r.normal(size=3))
            return self.obs(), {"is_success": False}

        def step(self, action):
            np.testing.assert_array_equal(action, actions[self.state_machine.step_count])
            self.state_machine.step_count += 1
            return self.obs(), 0., False, self.state_machine.step_count == (2 if early_stop else steps), {"is_success": False}

        def render_camera(self, camera):
            depth = np.full((height, width), 1 + self.state_machine.step_count, dtype=np.float32)
            depth[0, 0] = 10  # Far plane is background.
            return depth

        def close(self):
            pass

    monkeypatch.setattr("dexjoco.env_factory.make_env", Env)
    out = tmp_path / "exports/seed_5/episode_002_97x63"
    args = ["--eval-dir", str(tmp_path), "--eval-seed", "5", "--episode-index", "2",
            "--width", str(width), "--height", str(height), "--frame-stride", "2"]
    if early_stop:
        with pytest.raises(ValueError, match="Replay Mismatch"):
            replay_eval.main(args)
        assert not out.exists()
        return

    replay_eval.main(args)
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["fps"] == 23.976 and meta["dt"] == CONTROL_TIMESTEP
    keyframes = [0, 2, 3] if steps else [0]
    assert meta["frame_count"] == steps + 1 and meta["keyframe_indices"] == keyframes
    if steps == 0:
        assert meta["failure_reason"] == ep["failure_reason"]
    assert meta["cameras"] == ["back", "handcam_rgb_left", "handcam_rgb_right"]
    np.testing.assert_allclose(meta["timestamps"], np.arange(steps + 1) * CONTROL_TIMESTEP)
    for name in meta["cameras"]:
        video = out / "videos" / f"{name}.mp4"
        assert iio.improps(video, plugin="pyav").shape == (steps + 1, height, width, 3)
        assert iio.immeta(video, plugin="pyav")["fps"] == pytest.approx(meta["fps"])
        pngs = sorted((out / "rgb" / name).glob("*.png"))
        assert [p.name for p in pngs] == [f"{i:06d}.png" for i in keyframes]
        assert not iio.imread(pngs[0]).any()
        assert (iio.imread(pngs[-1]) == steps * 40).all()
        with np.load(out / "depth" / f"{name}.npz", allow_pickle=False) as depth:
            assert depth["depth"].shape == (len(keyframes), height, width) and depth["depth"].dtype == np.float32
            np.testing.assert_array_equal(depth["frame_indices"], keyframes)
            np.testing.assert_array_equal(depth["extrinsics"][:, 0, 3], -np.array(keyframes))
            assert depth["intrinsics"].shape == (len(keyframes), 3, 3)
        full_extrinsics = np.asarray(meta["calibration"][name]["extrinsics"])
        np.testing.assert_array_equal(full_extrinsics[:, 0, 3], -np.arange(steps + 1))
        with np.load(out / "point_cloud" / name / f"{steps:06d}.npz", allow_pickle=False) as cloud:
            assert cloud["points"].shape == (width * height - 1, 6)
            np.testing.assert_allclose(cloud["points"][:, 3:], steps * 40 / 255)
            assert cloud["frame_index"] == steps and cloud["timestamp"] == steps * CONTROL_TIMESTEP


def test_reject_old_result_schema(tmp_path):
    (tmp_path / "result_details.json").write_text('{"schema_version": 2}')
    with pytest.raises(ValueError, match="schema 3"):
        replay_eval.select_episode(tmp_path, 0, 0)


def test_reject_last_step_outcome_mismatch():
    env = SimpleNamespace(action_cnt=1, step_physics=lambda action, *, collect_tactile: (
        None, 0, True, False, {"success": False, "failed": True},
    ))
    expected = {"total_steps": 1, "success": False, "terminated": True, "truncated": False, "failed": False}
    with pytest.raises(ValueError, match="Replay Mismatch: failed"):
        list(replay_eval.replay_observations(env, {}, {}, [np.zeros(19)], expected, sim=True))
