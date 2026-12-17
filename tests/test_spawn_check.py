"""Pruebas sin ROS de la comprobación de apoyo del objeto tras el respawn y de su integración en RL y análisis."""

import math
import os
import sys

import numpy as np
import pytest

from visuomotor_ros2.env_logic import SpawnInvalidError, check_spawn_rest
from visuomotor_ros2.multi_domain_envs import SimDownError, new_episode_dict, reset_with_retry

REST_Z = 0.013667
REST_Q = [0.99998, 0.000991, 0.001676, 0.006080]


def quat_axis(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    h = math.radians(deg) / 2
    return np.concatenate([a * math.sin(h), [math.cos(h)]])


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def test_rest_is_ok():
    ok, dz, tilt, reason = check_spawn_rest([0.3, 0.1, REST_Z], REST_Q, REST_Z, REST_Q, 0.01, 5.0)
    assert ok and reason == "ok" and dz == pytest.approx(0.0) and tilt == pytest.approx(0.0, abs=1e-6)


def test_fell_raised_tilted():
    assert check_spawn_rest([0, 0, REST_Z - 0.40], REST_Q, REST_Z, REST_Q, 0.01, 5.0)[3] == "fell"
    assert check_spawn_rest([0, 0, REST_Z + 0.05], REST_Q, REST_Z, REST_Q, 0.01, 5.0)[3] == "raised"
    q = qmul(quat_axis([1, 0, 0], 10.0), REST_Q)
    ok, dz, tilt, reason = check_spawn_rest([0, 0, REST_Z], q, REST_Z, REST_Q, 0.01, 5.0)
    assert not ok and reason == "tilted" and tilt == pytest.approx(10.0, abs=0.2)


def test_yaw_invariant():
    q = qmul(quat_axis([0, 0, 1], 170.0), REST_Q)       # giro alrededor de la vertical del marco base
    ok, dz, tilt, reason = check_spawn_rest([0, 0, REST_Z], q, REST_Z, REST_Q, 0.01, 5.0)
    assert ok and tilt == pytest.approx(0.0, abs=0.2)


def test_spawn_invalid_error_attrs():
    e = SpawnInvalidError((1, 2, 3, 0.5), -0.4, 90.0, "fell")
    assert isinstance(e, RuntimeError) and e.reason == "fell" and e.dz_m == -0.4 and e.pose == (1.0, 2.0, 3.0, 0.5)


def test_reset_with_retry_spawn_invalid_no_retry():
    calls = []

    class Env:
        def reset(self):
            calls.append(1)
            raise SpawnInvalidError(None, -0.4, 0.0, "fell")

    with pytest.raises(SimDownError):
        reset_with_retry(Env(), retry_s=0.0, sleep=lambda s: None)
    assert len(calls) == 1


def test_episode_dict_spawn_rejections():
    ep = new_episode_dict(1, 0, {"spawn_pose": (1, 2, 3, 4), "initial_obj_pos": [0.1, 0.2, 0.3], "spawn_rejections": 2})
    assert ep["spawn_rejections"] == 2
    assert new_episode_dict(1, 0, {})["spawn_rejections"] == 0


def test_episode_columns_end_with_spawn_rejections():
    pytest.importorskip("rclpy")
    from visuomotor_ros2 import rl_train_node as R
    assert R.EPISODE_COLUMNS[-1] == "spawn_rejections" and R.SCHEMA_VERSION == 3


def test_analyze_excludes_spawn_invalid(tmp_path):
    sys.path.insert(0, os.path.dirname(__file__))
    import test_analyze_rl_eval as T
    base = T.make_rows("base", {"id": 0.7}, n_per_tier=50, seed=1)
    rl = T.make_rows("rl", {"id": 0.7}, n_per_tier=50, seed=2)
    for r in rl[:3]:
        r["outcome"], r["success"], r["time_to_success_s"] = "spawn_invalid", 0, ""
    for r in base[3:5]:
        r["outcome"], r["success"], r["time_to_success_s"] = "spawn_invalid", 0, ""
    p = tmp_path / "e.csv"
    T.write_csv(p, base + rl)
    out, s = T.run_main(tmp_path, [p])
    assert s["meta"]["spawn_invalid_by_model"] == {"base": 2, "rl": 3}
    assert s["meta"]["sim_timeout_by_model"] == {"base": 0, "rl": 0}
    assert s["per_model"]["rl"]["id"]["success"]["n"] == 47
    pr = s["paired"]["rl"]["id"]
    assert pr["n_pairs"] == 45 and pr["poses_dropped_spawn_invalid"] == 5
    assert "spawn_invalid" in (out / "summary.md").read_text()
