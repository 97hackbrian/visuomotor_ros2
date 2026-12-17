"""Lógica pura de GymROS2Env (sin ROS): hemisferio del cuaternión, convergencia del reset, parámetros del controlador."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visuomotor_ros2"))

from visuomotor_ros2 import env_logic as L  # noqa: E402


def test_hemisphere():
    q = [0.1, -0.2, 0.3, -0.9]
    assert np.allclose(L.apply_quaternion_hemisphere(q, "none"), q)
    out = L.apply_quaternion_hemisphere(q, "qw_positive")
    assert np.allclose(out, [-0.1, 0.2, -0.3, 0.9]) and out[3] > 0
    assert np.allclose(L.apply_quaternion_hemisphere([0, 0, 0, 1], "qw_positive"), [0, 0, 0, 1])
    with pytest.raises(ValueError):
        L.apply_quaternion_hemisphere(q, "otro")


def test_quat_angle():
    assert L.quat_angle_deg([0, 0, 0, 1], [0, 0, 0, -1]) == pytest.approx(0.0, abs=1e-6)     # q y -q: misma orientación
    assert L.quat_angle_deg([0, 0, 0, 1], [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]) == pytest.approx(90.0, abs=1e-6)


def run_conv(errs, dt=0.05, **kw):
    c = L.HomeConvergence(0.005, 2.0, 0.3, 20.0)
    t, status = 100.0, "running"
    for pos, ang in errs:
        status = c.update(t, pos, ang)
        if status != "running":
            return status, t - 100.0
        t += dt
    return status, t - 100.0


def test_convergence_met_after_settle():
    errs = [(0.05, 10.0)] * 10 + [(0.002, 1.0)] * 20
    status, t = run_conv(errs)
    assert status == "converged" and t == pytest.approx(0.5 + 0.3, abs=0.06)      # 10 pasos fuera + 0,3 s sostenidos


def test_convergence_not_met_if_interrupted():
    errs = ([(0.002, 1.0)] * 4 + [(0.02, 1.0)]) * 10                   # nunca 0,3 s seguidos
    assert run_conv(errs)[0] == "running"
    assert run_conv([(0.002, 5.0)] * 100)[0] == "running"             # ángulo fuera de tolerancia


def test_convergence_timeout():
    status, t = run_conv([(0.05, 10.0)] * 1000)
    assert status == "timeout" and t == pytest.approx(20.0, abs=0.06)


def test_should_publish_and_wall_cap():
    assert L.should_publish(1.0, None, 0.05, 0.02)
    assert not L.should_publish(1.025, 1.0, 0.05, 0.02) and L.should_publish(1.04, 1.0, 0.05, 0.02)
    assert L.wall_cap_s(2.0) == 60.0 and L.wall_cap_s(20.0) == 200.0


def test_controller_params_validation():
    assert L.validate_controller_params([], []) == []
    assert L.validate_controller_params([""], [0.0]) == []                           # centinelas de ROS 2
    assert L.validate_controller_params(["a.p", "b.p"], [1, 2.5]) == [("a.p", 1.0), ("b.p", 2.5)]
    with pytest.raises(ValueError):
        L.validate_controller_params(["a", "b"], [1.0])
    with pytest.raises(ValueError):
        L.validate_controller_params(["a", ""], [1.0, 2.0])
    with pytest.raises(ValueError):
        L.validate_controller_params([], [1.0, 2.0])


def test_wrap_joint_targets():
    q = np.radians([-359.9, 356.0, 0.0])
    t, needed = L.wrap_joint_targets(q)
    assert needed and np.degrees(t) == pytest.approx([0.1, -4.0, 0.0], abs=1e-6)
    t, needed = L.wrap_joint_targets([0.5, -0.5])
    assert not needed and t == pytest.approx([0.5, -0.5])
    t, needed = L.wrap_joint_targets([math.pi, -math.pi])
    assert not needed and np.abs(t) == pytest.approx([math.pi, math.pi], abs=1e-9)
    assert L.joint_unwind_error_deg([2 * math.pi], [0.0]) == pytest.approx(360.0)


def test_home_unwind_needed():
    home = np.radians([-0.05, 2.07, 75.5, 0.75, 73.54, -0.36])
    flipped = np.radians([-0.05, 2.07, 75.5, -179.25, -73.54, 179.64])
    trig = math.radians(2.0)
    assert L.home_unwind_needed(flipped, home, trig)
    assert not L.home_unwind_needed(home, home, trig)
    wound = home.copy()
    wound[3] += 2 * math.pi
    assert L.home_unwind_needed(wound, home, trig)
