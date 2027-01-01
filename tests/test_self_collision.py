"""The arm against itself (visuomotor_bringup/self_collision.py): kinematics, distances, and an inverse kinematics that keeps them. No ROS, no Isaac and no private meshes: the robot here is made of boxes.

    python3 -m pytest tests/test_self_collision.py -q
"""
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "visuomotor_bringup/visuomotor_bringup"), str(REPO / "tools/sim/celda_xarm5")]
import self_collision as S  # noqa: E402
import virtual_control_box as B  # noqa: E402

PARAMS = yaml.safe_load((REPO / "visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.yaml").read_text())
REAL = REPO / "visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.npz"
HOME3 = [0.0, -1.09808, -1.0042, 1.32313, 0.0]
H = -math.pi / 2


def frame(xyz, roll=0.0):
    c, s, T = math.cos(roll), math.sin(roll), np.eye(4)
    T[:3, :3], T[:3, 3] = [[1, 0, 0], [0, c, -s], [0, s, c]], xyz
    return T


ORIGINS = np.array([frame((0, 0, .267)), frame((0, 0, 0), H), frame((.0535, -.2845, 0)), frame((.0775, .3425, 0)), frame((.076, .097, 0), H)])
# The forearm as a box, and something like the camera mount on the flange: a plate that sticks out on one side
FOREARM, PLATE = ((.0385, .20, -.086), (.1165, .381, -.011)), ((.085, -.035, -.048), (.133, .068, -.010))


def box_distance(X, box):
    c, h = (np.array(box[0]) + box[1]) / 2, (np.array(box[1]) - box[0]) / 2
    d = np.abs(X - c) - h
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0)


def write_model(path, plate=PLATE, error=0.0005, safe=None):
    """A model with one pair, forearm against plate, in the format of build_collision_model.py."""
    lo, hi, step = np.array(FOREARM[0]) - .10, np.array(FOREARM[1]) + .10, 0.004
    n = np.ceil((hi - lo) / step).astype(int) + 1
    G = np.stack(np.meshgrid(*[lo[i] + step * np.arange(n[i]) for i in range(3)], indexing="ij"), -1)
    axes = [np.linspace(a, b, max(2, int((b - a) / .004) + 1)) for a, b in zip(*plate)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    P = P[np.any([np.isclose(P[:, k], plate[s][k]) for k in range(3) for s in range(2)], 0)]
    low, high, cell = PARAMS["build"]["joint_lower_rad"], PARAMS["build"]["joint_upper_rad"], 2 * math.pi / 72
    meta = {"name": "boxes", "created_utc": "", "grid_step_m": step, "field_unit_m": 1e-5, "fields": ["link3"], "parts": ["plate"], "link_of": {"link3": 3, "plate": 5}, "pairs": [["link3", "plate"]],
            "error_m": {"link3 - plate": error}, "joint_lower_rad": low, "joint_upper_rad": high, "turns": {"j4_from_rad": low[3], "step_rad": cell},
            "safe_range_rad": safe or [v for a, b in zip(low, high) for v in (a, b)]}
    d = {"origins": ORIGINS, "field/link3": np.round(np.clip(box_distance(G, FOREARM), -.3, .3) / 1e-5).astype(np.int16), "lo/link3": lo, "box/link3": np.array(FOREARM), "points/plate": P.astype(np.float32)}
    np.savez(path, meta=json.dumps(meta), **d)
    M = S.CollisionModel(path)
    d["turns"] = np.array([[1000 * M.distance([0, 0, 0, a, t], 0.06)[0] for t in np.arange(73) * cell - math.pi] for a in np.arange(low[3], high[3] + cell, cell)], np.float32)
    np.savez(path, meta=json.dumps(meta), **d)
    return path


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return S.CollisionModel(write_model(tmp_path_factory.mktemp("model") / "boxes.npz"))


def ik_for(model, **distance):
    p = json.loads(json.dumps(PARAMS))
    p["distance"].update(distance)
    return S.SafeIK(model, p)


def real_gap(q):
    """Distance between the plate and the box of the forearm by dense sampling, with no grid in between."""
    T = S.Arm(ORIGINS, [-9] * 5, [9] * 5).between(q)[3, 5]
    axes = [np.linspace(a, b, max(2, int((b - a) / .002) + 1)) for a, b in zip(*PLATE)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return float(box_distance(P @ T[:3, :3].T + T[:3, 3], FOREARM).min())


def test_the_kinematics_is_the_one_of_the_controller(model):
    rng, n = np.random.default_rng(0), 0
    for q in rng.uniform([-3, -1.2, -2.6, -1.5, -3], [3, 1.2, -.3, 2.8, 3], (800, 5)):
        f, T = model.arm.forward(q), model.arm.between(q)[0, 5]
        assert np.allclose(f[:3], B.forward(list(q))[:3], atol=1e-9) and np.allclose(T[:3, 3], f[:3], atol=1e-9)
        if abs(S.wrap(q[0] - math.atan2(f[1], f[0]))) < 1e-6 and math.hypot(f[0], f[1]) > 0.05:             # not with the arm folded over its own base
            assert np.allclose(model.arm.inverse(f, q), q, atol=1e-9)
            J = np.stack([(model.arm.forward(q + 1e-6 * v) - model.arm.forward(q - 1e-6 * v)) / 2e-6 for v in np.eye(5)], 1)
            assert np.allclose(model.arm.jacobian(q), J, atol=1e-6)
            n += 1
    assert n > 400


def test_the_distances_are_those_of_the_shapes(model):
    rng, seen = np.random.default_rng(1), 0
    for q in rng.uniform([0, 0, 0, -1.6, -3.1], [0, 0, 0, 3.1, 3.1], (300, 5)):
        d, a, b = model.distance(q, 0.08)
        true = real_gap(q)
        assert true >= d - 3e-4 if true > 0 else d <= 1e-3, "the model must never see more room than there is"
        if a and true > 0.002:
            seen += 1
            assert abs(d - true) < 2.5e-3
    assert seen > 60


def test_how_each_joint_changes_the_distance(model):
    rng, n, tried = np.random.default_rng(2), 0, 0
    for q in rng.uniform([0, -1, -2, 0.2, -3.1], [0, 1, 0, 3.0, 3.1], (400, 5)):
        for pair in model.near(q, 0.05):
            if pair[0] < 0.004:
                continue
            g, h = model.slope(q, pair), 1e-4
            num = [(model.distance(q + h * v, 0.08)[0] - model.distance(q - h * v, 0.08)[0]) / (2 * h) for v in np.eye(5)]
            n, tried = n + np.allclose(g, num, atol=2e-2), tried + 1
    assert tried > 40 and n > 0.85 * tried, f"{n} of {tried}: at an edge, where the closest point jumps, it has no single value"


def test_the_shortest_step_inside_half_spaces():
    """Against brute force: no feasible point of a fine grid is closer to the origin."""
    rng = np.random.default_rng(3)
    grid = np.stack(np.meshgrid(*[np.linspace(-3, 3, 41)] * 3, indexing="ij"), -1).reshape(-1, 3)
    solved = 0
    for _ in range(150):
        G, h = rng.normal(size=(rng.integers(1, 9), 3)), rng.uniform(-1.0, 1.0, 9)
        h = h[:len(G)]
        y, ok = S.closest(G, h), grid[(grid @ G.T >= h).all(1)]
        if y is None:
            assert len(ok) == 0
            continue
        solved += 1
        assert (G @ y >= h - 1e-7).all()
        if len(ok):
            assert np.linalg.norm(y) <= np.linalg.norm(ok, axis=1).min() + 1e-9
    assert solved > 100
    assert S.closest(np.array([[1.0, 0, 0], [-1.0, 0, 0]]), np.array([1.0, 1.0])) is None


def drive(ik, q, goal, seconds=14.0, hz=30.0, v=0.10, w=0.67):
    """Goes to a pose of the flange as the bridge does; returns every set of joints and the notes."""
    pose, Q, notes = ik.arm.forward(q), [list(q)], set()
    ik.rest()
    for _ in range(int(seconds * hz)):
        d = goal - pose
        move = np.r_[d[:3] * min(1.0, v / hz / max(np.linalg.norm(d[:3]), 1e-12)), np.clip(d[3:], -w / hz, w / hz)]
        pose, q, note = ik.step(q, pose, pose + move, 1.0 / hz, w, goal[3])
        notes.add(note.split(":")[0])
        Q.append(list(q))
    return pose, np.array(Q), notes


def test_it_never_gets_closer_than_the_minimum_wherever_it_is_sent(model):
    ik, rng, made = ik_for(model), np.random.default_rng(4), 0
    assert ik.min_distance == pytest.approx(0.015)
    for _ in range(12):
        goal = np.array([rng.uniform(.35, .6), rng.uniform(-.2, .2), rng.uniform(.22, .45), 0.0, rng.uniform(-math.pi, math.pi)])
        pose, Q, notes = drive(ik, HOME3, goal, 9.0)
        gaps = np.array([model.distance(q)[0] for q in Q[::3]])
        assert gaps.min() >= 0.015 - 3e-5
        assert np.abs(np.diff(Q, axis=0)).max() * 30 <= ik.joint_speed * 1.03
        assert np.linalg.norm(pose[:3] - goal[:3]) < 0.01 or "hold" in notes, "the position goes on even if the wrist cannot turn"
        made += "making room" in notes or "hold" in notes
    assert made >= 3, "some of these goals take the plate into the forearm"


def test_it_does_not_touch_what_is_not_in_the_way(model):
    ik = ik_for(model)
    goal = np.array([.5, .1, .3, 0.0, .1 / .5 + 0.6])
    q, pose = list(HOME3), model.arm.forward(HOME3)
    for k in range(200):
        want = pose + (goal - pose) * 0.02 * min(1.0, k / 20)                  # a soft start: how fast a joint may speed up is another test
        new, joints, note = ik.step(q, pose, want, 1 / 30, 1.0)
        assert note == "" and new is want
        pose, q = new, joints


def test_what_is_already_too_close_only_gets_farther(model):
    ik = ik_for(model)
    bad = next(q for q in ([0.0, 0.3, -1.6, a, t] for a in np.arange(.6, 2.2, .1) for t in np.arange(1.0, 3.0, .05)) if 0.004 < model.distance(q)[0] < 0.012)
    last, pose, q = model.distance(bad)[0], model.arm.forward(bad), bad
    for _ in range(60):
        pose, q, _ = ik.step(q, pose, pose + [0.001, 0, 0, 0, -0.01], 1 / 30, 1.0)
        d = model.distance(q)[0]
        assert d >= min(last, 0.015) - 3e-5
        last = d
    assert last > model.distance(bad)[0]


def test_the_range_of_the_joints(tmp_path):
    low, high = list(PARAMS["build"]["joint_lower_rad"]), list(PARAMS["build"]["joint_upper_rad"])
    low[4], high[4] = -1.0, 0.5
    ik = ik_for(S.CollisionModel(write_model(tmp_path / "range.npz", safe=[v for a, b in zip(low, high) for v in (a, b)])))
    r, more = ik.controller_range(), math.radians(PARAMS["controller"]["margin_deg"])
    assert r[8] == pytest.approx(-1.0 - more) and r[9] == pytest.approx(0.5 + more) and r[0] == pytest.approx(low[0])
    _, Q, notes = drive(ik, HOME3, np.array([.5, 0, .3, 0.0, 1.8]), 6.0)
    assert Q[:, 4].min() >= -1.0 - 6e-4 and "making room" in notes
    assert ik.joint_path(HOME3, [*HOME3[:4], 0.9]) is None and ik.joint_path([*HOME3[:4], 0.9], HOME3), "out of its range it may only come back"


def test_moves_between_joint_angles(model):
    ik = ik_for(model)
    assert ik.joint_path(HOME3, [0.3, -0.8, -1.2, 1.6, 0.4]) == [[0.3, -0.8, -1.2, 1.6, 0.4]]
    tight = next([0.0, 0.3, -1.6, a, t] for a in np.arange(.6, 2.2, .1) for t in np.arange(1.0, 3.0, .05) if model.distance([0.0, 0.3, -1.6, a, t])[0] < 0.01)
    assert ik.joint_path(HOME3, tight) is None


def test_another_mount_is_another_file_and_nothing_else(tmp_path):
    """The same order with a plate that reaches 2 cm farther toward the arm: the wrist turns less, with no change in the code."""
    turned = []
    for name, extra in (("first", 0.0), ("bigger", 0.020)):
        plate = ((PLATE[0][0], PLATE[0][1], PLATE[0][2] - extra), PLATE[1])
        ik = ik_for(S.CollisionModel(write_model(tmp_path / f"{name}.npz", plate)))
        _, Q, _ = drive(ik, HOME3, np.array([.45, 0, .30, 0.0, -2.2]), 9.0)
        assert min(ik.model.distance(q)[0] for q in Q[::3]) >= 0.015 - 3e-5
        turned.append(Q[-1, 4])
    assert turned[1] < turned[0] - 0.05


def test_this_arm_is_not_exactly_the_drawing(model):
    ik = ik_for(model)
    pose, off = model.arm.forward(HOME3), np.radians([0.4, -0.3, 0.5, -0.2, 0.6])
    assert ik.calibrate(pose, np.array(HOME3) + off) and np.allclose(ik.bias, off, atol=1e-9)
    assert not ik.calibrate(pose, np.array(HOME3) + 0.2), "another arm, or another tool offset"


@pytest.mark.skipif(subprocess.run(["which", "gcc"], capture_output=True).returncode != 0, reason="no C compiler here")
def test_the_c_loops_give_the_same_numbers(model, tmp_path):
    so = tmp_path / "libself_collision.so"
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so, REPO / "visuomotor_bringup/src/self_collision.c", "-lm"], check=True)
    Q = np.random.default_rng(5).uniform([0, -2, -3.7, -1.6, -3.1], [0, 2, .1, 3.1, 3.1], (300, 5))
    run = lambda: [[(d, a, b, x, model.slope(q, (d, a, b, x))) for d, a, b, x in model.near(q, 0.05)] for q in Q]
    plain = run()
    try:
        assert S.use_library(str(so))
        fast = run()
    finally:
        S.use_library(None)
    assert sum(map(len, plain)) > 30 and [len(p) for p in plain] == [len(p) for p in fast]
    for p, f in zip(plain, fast):
        for u, v in zip(p, f):
            assert u[1:3] == v[1:3] and u[0] == pytest.approx(v[0], abs=1e-9) and np.allclose(u[4], v[4], atol=1e-6)


@pytest.mark.skipif(subprocess.run(["which", "gcc"], capture_output=True).returncode != 0, reason="no C compiler here")
def test_several_threads_at_once(model, tmp_path):
    """In the bridge, the control cycle, the status and the services ask for distances at the same time."""
    from concurrent.futures import ThreadPoolExecutor
    so = tmp_path / "libself_collision.so"
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so, REPO / "visuomotor_bringup/src/self_collision.c", "-lm"], check=True)
    Q = [list(q) for q in np.random.default_rng(6).uniform([0, 0, 0, -1.6, -3.1], [0, 0, 0, 3.1, 3.1], (400, 5))]
    keep = sys.getswitchinterval()
    try:
        assert S.use_library(str(so))
        alone = [model.distance(q) for q in Q]
        sys.setswitchinterval(1e-6)
        with ThreadPoolExecutor(8) as pool:
            assert list(pool.map(model.distance, Q * 6)) == alone * 6
    finally:
        sys.setswitchinterval(keep)
        S.use_library(None)


def test_the_control_box_obeys_the_joint_range():
    import struct
    box = B.VirtualControlBox(serve=False)
    box.reset(HOME3, 0.0)
    box.mt_able = box.mt_brake = 0x1F
    limits = [-6.2, 6.2, -2.0, 2.0, -3.8, 0.1, -1.1, 2.0, -2.4, 1.6, 0, 0, 0, 0]
    assert box._command(B.SET_REDUCED_JOINT_RANGE, struct.pack("<14f", *limits)) == (0, b"")
    move = lambda j5: box._command(B.MOVE_JOINT, struct.pack("<10f", *HOME3[:4], j5, 0, 0, 0.5, 10.0, 0.0))
    box.state = 0
    move(2.2)
    assert not box.err, "the range only counts in reduced mode"
    box.reset(HOME3, 0.0)
    box.mt_able = box.mt_brake = 0x1F
    box._command(B.SET_REDUCED_MODE, b"\x01")
    box.state = 0
    move(1.5)
    assert not box.err and box.queue
    move(2.2)
    assert box.err == B.ERR_JOINT_LIMIT and not box.queue
    state = box._command(B.GET_REDUCED_STATE, b"")[1]
    assert len(state) == 79 and state[0] == 1 and np.allclose(struct.unpack("<14f", state[21:77])[6:10], limits[6:10], atol=1e-6)


@pytest.mark.skipif(importlib.util.find_spec("open3d") is None, reason="only where the meshes are built (visuomotor_scan_refine)")
def test_a_shell_that_is_not_closed_has_an_inside_too():
    """The meshes of the links are open shells: counting how many times a ray crosses them said that the camera was inside the forearm when it was 1 cm away (2027-01-01)."""
    sys.path.insert(0, str(REPO / "tools/xarm5/collision"))
    import build_collision_model as BM
    import open3d as o3d
    m = o3d.geometry.TriangleMesh.create_box(0.08, 0.20, 0.08)
    sheet = np.array([[.01, .01, .04], [.07, .01, .04], [.07, .19, .04], [.01, .19, .04]])                      # a loose sheet inside: a ray that crosses the box meets three walls
    shapes = [("box", np.asarray(m.vertices), np.asarray(m.triangles).astype(np.int32)), ("sheet", sheet, np.array([[0, 1, 2], [0, 2, 3]], np.int32))]
    step, lo = 0.004, np.array([-0.05, -0.05, -0.05])
    G = np.stack(np.meshgrid(*[lo[i] + step * np.arange(n) for i, n in enumerate((46, 76, 46))], indexing="ij"), -1).astype(np.float32)
    d, true = BM.signed_grid(BM.scene(shapes), G, step), box_distance(G, ((0, 0, 0), (0.08, 0.20, 0.08)))
    away = true > 0.006
    assert (d[away] > 0).all() and np.abs(d[away] - true[away]).max() < 1e-3 and (d[true < -0.006] < 0).all()


@pytest.mark.skipif(not REAL.exists(), reason="the shapes of the real wrist are private: build_collision_model.sh")
def test_the_real_wrist():
    ik = S.load(str(REAL.with_suffix(".yaml")))
    assert ik.min_distance >= 0.015, "the user's minimum (2027-01-01)"
    assert ik.clear(HOME3) and ik.joint_path(HOME3, [0, 0, 0, -math.pi / 2, 0]) is None, "HOME2 takes the camera mount to 4 mm from the forearm"
    lo, hi = ik.lower, ik.upper
    for j4 in np.linspace(lo[3], hi[3], 25):
        for j5 in np.linspace(lo[4], hi[4], 30):
            assert ik.model.distance([0, -0.6, -1.2, j4, j5])[0] >= 0.0148, "inside the range of the control box nothing gets close"
