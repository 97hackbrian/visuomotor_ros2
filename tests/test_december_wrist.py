"""The poses of a model trained with the wrist of December 2026, on another wrist (tools/sim/celda_xarm5/december_wrist.py)."""
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tools/sim/celda_xarm5"), str(REPO / "visuomotor_bringup/visuomotor_bringup")]
import december_wrist as D  # noqa: E402
import experts as E  # noqa: E402
import xarm5_interface as I  # noqa: E402

s, c = math.sin(E.A), math.cos(E.A)
TODAY = np.array([[0, -c, -s, E.CAM[0]], [1, 0, 0, E.CAM[1]], [0, -s, c, E.CAM[2]], [0, 0, 0, 1]])
LIMITS = (-1.48, 1.48)


def flanges(n, yaw):
    r = np.random.default_rng(3)
    for _ in range(n):
        p = np.r_[r.uniform(0.2, 0.6), r.uniform(-0.3, 0.3), r.uniform(0.25, 0.7)]
        yield p, I.arm_plane_quat(I.arm_azimuth(p), r.uniform(-0.8, 0.3), r.uniform(-yaw, yaw))


def test_the_camera_is_a_rigid_transform():
    assert np.allclose(D.CAMERA[:3, :3] @ D.CAMERA[:3, :3].T, np.eye(3), atol=1e-6) and abs(np.linalg.det(D.CAMERA[:3, :3]) - 1) < 1e-6
    assert abs(D.CAMERA[1, 3] + 0.031) < 0.001                                 # the body of the camera was centred on the flange, and its colour sensor is 31 mm to one side


def test_with_its_own_wrist_nothing_changes():
    w = D.Wrist(None, LIMITS)
    for p, q in flanges(20, 3.0):
        assert np.allclose(w.seen(p, q)[0], p) and np.allclose(w.asked(p, q)[1], q)


def test_there_and_back():
    """What the arm can do comes back as it was: the model asks for the pose it sees, and the arm stays still."""
    w = D.Wrist(TODAY, LIMITS)
    for p, q in flanges(300, 1.5):
        xyz, quat, off = w.asked(*w.seen(p, q))
        assert np.linalg.norm(xyz - p) < 1e-6 and I.rotation_angle(quat, q) < 1e-5 and off < 1e-3


def test_the_camera_goes_where_the_model_wants():
    """Also when the arm cannot turn it that way: the place is exact, and what it says it is off is what it is off."""
    w = D.Wrist(TODAY, LIMITS)
    for p, q in flanges(300, 1.5):
        xyz, quat, off = w.asked(p, q)
        wanted, got = D.matrix(p, q) @ D.CAMERA, D.matrix(xyz, quat) @ TODAY
        assert np.linalg.norm(wanted[:3, 3] - got[:3, 3]) < 1e-3
        assert abs(math.degrees(I.rotation_angle(I.matrix_to_quat(wanted[:3, :3]), I.matrix_to_quat(got[:3, :3]))) - off) < 0.2
