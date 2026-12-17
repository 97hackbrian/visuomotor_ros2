"""Pruebas del muestreador de poses de respawn y de la lógica de recompensa/terminación del
entorno Gym (sin ROS en ejecución: el entorno se arma con un nodo falso)."""

import json
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "visuomotor_ros2"))

from visuomotor_ros2.spawn_sampler import SpawnSampler  # noqa: E402

BOX = {"x": [-0.42, -0.38], "y": [-1.08, -0.56], "yaw": [-3.1415, 3.1415]}


def _seq(sampler, n):
    return [sampler.sample() for _ in range(n)]


def test_same_seed_same_sequence_different_seed_differs():
    regs = [dict(name="a", weight=1.0, **BOX), dict(name="b", weight=2.0, **BOX)]
    a = _seq(SpawnSampler(regs, 0.44, seed=7), 50)
    b = _seq(SpawnSampler(regs, 0.44, seed=7), 50)
    c = _seq(SpawnSampler(regs, 0.44, seed=8), 50)
    assert a == b
    assert a != c


def test_region_weights():
    regs = [dict(name="a", weight=1.0, x=[0, 1], y=[0, 1], yaw=[-1, 1]),
            dict(name="b", weight=3.0, x=[2, 3], y=[0, 1], yaw=[-1, 1])]
    s = SpawnSampler(regs, 0.44, seed=1)
    names = [p[4] for p in _seq(s, 2000)]
    frac_b = names.count("b") / 2000
    assert abs(frac_b - 0.75) < 0.04


def test_exclude_box_polygon_and_points(tmp_path):
    reg = dict(name="a", weight=1.0, x=[0, 1], y=[0, 1], yaw=[-1, 1],
               exclude_boxes=[{"x": [0.0, 0.5], "y": [0.0, 1.0]}])
    s = SpawnSampler([reg], 0.44, seed=3)
    assert all(p[0] > 0.5 for p in _seq(s, 300))

    poly = [[0, 0], [1, 0], [1, 0.5], [0, 0.5]]
    s = SpawnSampler([dict(name="a", x=[0, 1], y=[0, 1], yaw=[-1, 1])], 0.44, seed=3,
                     feasible_polygon=poly)
    assert all(p[1] <= 0.5 for p in _seq(s, 300))

    pts = tmp_path / "held.json"
    pts.write_text(json.dumps({"poses": [{"x": 0.5, "y": 0.5, "yaw": 0.0}]}))
    from visuomotor_ros2.spawn_sampler import load_excluded_points
    ex = load_excluded_points(str(pts))
    s = SpawnSampler([dict(name="a", x=[0, 1], y=[0, 1], yaw=[-1, 1])], 0.44, seed=3,
                     excluded_points=ex, min_dist_m=0.2)
    assert all(np.hypot(p[0] - 0.5, p[1] - 0.5) >= 0.2 for p in _seq(s, 300))


def test_rejections_exhausted_raises():
    reg = dict(name="a", x=[0, 1], y=[0, 1], yaw=[-1, 1],
               exclude_boxes=[{"x": [-1, 2], "y": [-1, 2]}])
    with pytest.raises(RuntimeError):
        SpawnSampler([reg], 0.44, seed=1, max_rejections=20).sample()


def test_state_roundtrip():
    regs = [dict(name="a", weight=1.0, **BOX), dict(name="b", weight=1.0, x=[0, 1], y=[0, 1], yaw=[-1, 1])]
    s = SpawnSampler(regs, 0.44, seed=11)
    _seq(s, 17)
    state = json.loads(json.dumps(s.get_state()))   # debe sobrevivir a JSON
    expected = _seq(s, 30)
    s2 = SpawnSampler(regs, 0.44, seed=11)
    s2.set_state(state)
    assert _seq(s2, 30) == expected


def test_legacy_margin_rule():
    cfg = dict(spawn_x_min=0.0, spawn_x_max=1.0, spawn_y_min=0.0, spawn_y_max=1.0,
               spawn_yaw_min=-3.0, spawn_yaw_max=3.0, spawn_safe_margin_x=0.2,
               spawn_safe_margin_y=0.2, spawn_z=0.44, spawn_seed=5)
    pts = _seq(SpawnSampler.legacy(cfg), 500)
    assert all(p[4] == "legacy_box" and p[2] == 0.44 for p in pts)
    for x, y, _, yaw, _ in pts:
        near = min(x, 1 - x) < 0.2 or min(y, 1 - y) < 0.2
        if near:
            assert yaw == 0.0
    assert any(p[3] != 0.0 for p in pts)


def test_from_yaml_default_file():
    path = os.path.join(os.path.dirname(__file__), "..", "visuomotor_ros2", "config", "rl_spawn_regions.yaml")
    s = SpawnSampler.from_yaml(os.path.abspath(path), seed=1)
    x, y, z, yaw, name = s.sample()
    assert name == "id" and -0.42 <= x <= -0.38 and -1.08 <= y <= -0.56 and z == 0.44


# ── Lógica del entorno (recompensa / terminación) ────────────────────────────
env_mod = pytest.importorskip("visuomotor_ros2.gym_ros2_env", reason="ROS 2 no disponible")


class _Log:
    def info(self, *a, **k): pass
    def warn(self, *a, **k): pass


def _make_env(**over):
    env = object.__new__(env_mod.GymROS2Env)
    env.node = types.SimpleNamespace(get_logger=lambda: _Log())
    env.cfg = {}
    env.tcp_offset_z = 0.079
    env.hover_z_offset = 0.15
    env.lift_required_z = 0.08
    env.target_pos = np.array([0.25, 0.0, 0.40], dtype=np.float32)
    env.last_cmd_gripper_pos = -0.01
    env.gripper_closed_thresh = -0.001
    env.gripper_velocity = 0.0
    env.pseudo_force = 0.002
    env.pseudo_force_thresh = 0.0007
    env.done_threshold = 0.5
    env.current_step = 10
    env.max_episode_steps = 100
    env.prev_action_real = None
    env.initial_obj_pos = np.array([-0.4, -0.8, 0.44], dtype=np.float32)
    env.reward_mode = "dense_legacy"
    env.reward_success = 1.0
    env.object_drop_z_threshold_m = 0.0
    env.workspace_max_radius_m = 0.0
    env._obj = (np.array([-0.4, -0.8, 0.44], dtype=np.float32), np.array([0, 0, 0, 1], dtype=np.float32))
    env._get_object_pose = lambda: env._obj
    for k, v in over.items():
        setattr(env, k, v)
    return env


STATE = np.array([0.25, 0.0, 0.40, 1.0, 0.0, 0.0, 0.0, -0.01], dtype=np.float32)
ACT = np.zeros(9, dtype=np.float32)


def _success_obj(env):
    # objeto sostenido en destino: TCP en Home, elevado >= 8 cm
    exp = env.target_pos - np.array([0, 0, env.tcp_offset_z], dtype=np.float32)
    env._obj = (exp.copy(), np.array([0, 0, 0, 1], dtype=np.float32))
    env.initial_obj_pos = exp - np.array([0, 0, 0.2], dtype=np.float32)


def test_dense_legacy_matches_manual_reference():
    env = _make_env()
    r, term, info = env._compute_reward_and_termination(ACT, STATE)
    assert not term and info["outcome"] is None
    assert r == pytest.approx(info["r_dense"])
    expect = info["r_approach"] + info["r_orient"] + info["r_grasp"] + info["r_transport"] + info["r_done"]
    assert r == pytest.approx(expect)


def test_dense_success_terminates_with_bonus():
    env = _make_env()
    _success_obj(env)
    r, term, info = env._compute_reward_and_termination(ACT, STATE)
    assert term and info["task_success"] and info["outcome"] == "success"
    assert r == pytest.approx(info["r_dense"]) and r > 20.0


def test_sparse_only_on_success_and_done_ignored():
    env = _make_env(reward_mode="sparse", reward_success=1.0)
    act_done = ACT.copy()
    act_done[8] = 1.0
    r, term, info = env._compute_reward_and_termination(act_done, STATE)
    assert r == 0.0 and not term and info["r_dense"] != 0.0
    _success_obj(env)
    r, term, info = env._compute_reward_and_termination(ACT, STATE)
    assert r == 1.0 and term


def test_drop_and_workspace_termination():
    env = _make_env(object_drop_z_threshold_m=0.10, workspace_max_radius_m=2.0)
    env._obj = (np.array([-0.4, -0.8, 0.20], dtype=np.float32), env._obj[1])
    r, term, info = env._compute_reward_and_termination(ACT, STATE)
    assert term and info["outcome"] == "dropped"
    env = _make_env(reward_mode="sparse", workspace_max_radius_m=0.5)
    r, term, info = env._compute_reward_and_termination(ACT, STATE)
    assert term and info["outcome"] == "out_of_workspace" and r == 0.0


def test_no_tf_decides_nothing_and_off_by_default():
    env = _make_env(object_drop_z_threshold_m=0.10, workspace_max_radius_m=0.5)
    env._get_object_pose = lambda: None
    r, term, info = env._compute_reward_and_termination(ACT, STATE)
    assert not term and info["outcome"] is None
    env = _make_env()
    env._obj = (np.array([-0.4, -0.8, -5.0], dtype=np.float32), env._obj[1])
    assert not env._compute_reward_and_termination(ACT, STATE)[1]


def test_confirm_initial_obj_pos_retries_then_raises():
    env = _make_env(object_pose_retry_s=0.35, object_frame="pick_target")
    calls = {"n": 0}

    def late():
        calls["n"] += 1
        return None if calls["n"] < 3 else (np.array([0.2, 0.1, 0.02], dtype=np.float32), np.array([0, 0, 0, 1.0]))
    env._get_object_pose = late
    p = env._confirm_initial_obj_pos()
    assert calls["n"] == 3 and np.allclose(p, [0.2, 0.1, 0.02])
    env._get_object_pose = lambda: None
    env.current_spawn_pose = (-0.4, -0.8, 0.44, 0.0)       # coordenadas del mundo: NO deben usarse de respaldo
    with pytest.raises(RuntimeError):
        env._confirm_initial_obj_pos()


def test_format_image_interpolation_matches_cv2_and_validates():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    for name, flag in (("linear", cv2.INTER_LINEAR), ("area", cv2.INTER_AREA)):
        env = _make_env(image_size=256, image_resize_interpolation=name)
        out = env._format_image(img)
        ref = cv2.resize(img, (256, 256), interpolation=flag).transpose(2, 0, 1).astype(np.float32) / 255.0
        assert out.shape == (3, 256, 256) and np.array_equal(out, ref)
    a = env_mod.GymROS2Env._format_image(_make_env(image_size=256, image_resize_interpolation="area"), img)
    b = env_mod.GymROS2Env._format_image(_make_env(image_size=256, image_resize_interpolation="linear"), img)
    assert not np.array_equal(a, b)
    assert env_mod.RESIZE_INTERPOLATIONS == ("linear", "area")
