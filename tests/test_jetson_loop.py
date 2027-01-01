"""The model of the Jetson's control loop (tools/sim/celda_xarm5/jetson_loop.py) does what the real one does."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "sim" / "celda_xarm5"))
import jetson_loop as J  # noqa: E402


def test_the_filter_is_the_one_of_the_node():
    pytest.importorskip("rclpy")
    spec = importlib.util.spec_from_file_location("pose_smoother", REPO / "visuomotor_bringup/scripts/pose_smoother.py")
    node = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(node)
    real, ours, r, t = node.OneEuroFilter(1.5, 0.007, 1.0), J.OneEuro(), np.random.default_rng(0), 0.0
    for _ in range(200):
        t += r.choice([0.018, 0.018, 0.114])
        x = r.normal(0, 0.1, 3)
        assert np.allclose(real.filter(x, t), ours(x, t), atol=1e-12)


def run(policy, seconds=6.0, **changes):
    times = J.timing(**changes)
    loop, t = J.JetsonLoop(J.Chunks(policy, times), times), 0.0
    while t < seconds:
        loop.see(t, t, np.full(5, t))
        loop.step(t)
        t += 1 / 120
    return loop


def test_the_commands_come_in_bursts_as_on_the_jetson():
    """75 real trials: 18 ms between commands (median) and 120 ms (95th percentile), twenty per second in all."""
    gaps = np.diff([w for w, _ in run(lambda images, poses: np.zeros((15, 7))).log])
    assert 0.016 < np.median(gaps) < 0.020 and 0.10 < np.percentile(gaps, 95) < 0.125 and abs(gaps.mean() - 0.05) < 0.001


def test_the_policy_sees_late():
    seen = []
    run(lambda images, poses: seen.append((images[1], poses[1][0])) or np.zeros((15, 7)))
    image, pose = np.array(seen[5:]).T
    ticks = 0.15 * np.arange(5, 5 + len(image))
    assert (ticks - image >= 0.049).all() and (ticks - image < 0.050 + 1 / 30 + 0.01).all()
    assert (ticks - pose >= 0.044).all() and (ticks - pose < 0.045 + 1 / 30 + 0.01).all()


def test_what_is_left_out_grows_little_by_little():
    """The first command cannot jump ahead: the control box stops the arm (C24)."""
    steps = np.repeat(np.arange(15.0)[:, None], 7, 1)
    first = [a[0] for _, a in run(lambda images, poses: steps, skip=7, skip_gripper=3).log]
    assert first[0] == 0.0 and max(np.diff(first[:12])) < 1.6
    arm, grip = run(lambda images, poses: steps, skip=7, skip_gripper=3).log[-1][1][[0, 5]]
    assert arm > grip


def test_the_field_policy_closes_only_when_it_has_arrived():
    goal, p = np.array([0.5, 0.0, 0.25, 0.0, 0.0]), np.array([0.5, 0.0, 0.09])
    far, policy = goal + [-0.2, 0.1, 0.3, -0.5, 0.4], J.FieldPolicy(sees_speed=False)
    assert (policy(((far, goal, p), (far, goal, p)), (far, far))[:, 5] == 0).all()
    there = policy(((goal, goal, p), (goal, goal, p)), (goal, goal))
    assert there[0, 5] == 0 and there[-1, 5] == -0.01 and np.abs(there[:, :5] - goal).max() < 1e-3
    a = policy(((far, goal, p), (far, goal, p)), (far, far))
    assert np.allclose(a[0, :5], far) and np.linalg.norm(a[-1, :3] - goal[:3]) < np.linalg.norm(far[:3] - goal[:3])


def test_a_served_network_is_asked_once_per_tick_with_the_last_image_that_had_arrived():
    """The simulator takes 20 images per second, at the same instants as the ticks: on time, the node has the one before."""
    asked = []
    loop = J.JetsonLoop(lambda k, image, pose: asked.append((k, image, pose)) or np.array([image, 0, 0, 0, 0, 0, -0.01, 0.5]), J.timing(camera_hz=None), 10.0, angles=3)
    for n in range(240):
        t = 10 + n / 120
        if n % 6 == 0:
            loop.see(t, image=t)
        loop.see(t, pose=t)
        x = loop.step(t)
    assert [k for k, *_ in asked] == list(range(40)) and x.shape == (8,) and x[6] == -0.01 and x[7] == 0.5
    on_time = [(10 + 0.05 * k - image) for k, image, _ in asked if k % 3 == 0][1:]
    assert np.allclose(on_time, 0.05, atol=1e-6)
