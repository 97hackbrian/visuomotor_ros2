"""A demonstration seen from a little off its way, and the way back to it (geometry/view_shift.py). Made-up scenes whose right answer is known."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
zarr = pytest.importorskip("zarr")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visuomotor_core"))
from visuomotor_core.dataset.zarr_dataset import ZarrDataset  # noqa: E402
from visuomotor_core.geometry import view_shift as V  # noqa: E402
from visuomotor_core.utils.rotations import compose_pose, quat_multiply, quat_rotate  # noqa: E402

S, K = 256, (240.0, 240.0, 127.5, 127.5)
DOWN = np.array([1.0, 0.0, 0.0, 0.0])                       # gripper straight down


def look(cam, table=0.02, box=True):
    """What a camera at ``cam`` (4 x 4) sees: a painted table and a painted block 5 cm high on it. Returns the picture and its depth."""
    v, u = np.mgrid[:S, :S]
    ray = np.stack([(u - K[2]) / K[0], (v - K[3]) / K[1], np.ones((S, S))], -1) @ cam[:3, :3].T
    depth, color = np.zeros((S, S)), np.zeros((S, S, 3))
    for top, inside in ((table, lambda x, y: np.ones_like(x, bool)), (table + 0.05, lambda x, y: (abs(x - 0.5) < 0.06) & (abs(y) < 0.03))):
        z = (top - cam[2, 3]) / ray[..., 2]
        x, y = cam[0, 3] + ray[..., 0] * z, cam[1, 3] + ray[..., 1] * z
        hit = inside(x, y) & (z > 0)
        paint = np.stack([128 + 90 * np.sin(60 * x + k) * np.cos(50 * y - k) for k in (0, 1, 2)], -1) * (0.55 if top > table else 1.0)
        depth[hit], color[hit] = z[hit], paint[hit]
    return np.clip(color, 0, 255).astype(np.uint8), depth


def pose(p, q):
    t = np.eye(4)
    t[:3, :3] = np.stack([quat_rotate(np.asarray(q, float), e) for e in np.eye(3)], 1)
    t[:3, 3] = p
    return t


def test_the_moved_picture_is_the_one_from_there():
    cam = pose([0.5, 0.0, 0.35], DOWN)
    image, depth = look(cam)
    nothing = np.zeros((S, S), bool)
    for offset, turn in (((0.012, 0, 0), 0), ((0, -0.015, 0), 0), ((0, 0, 0.01), 0), ((0, 0, -0.015), 0), ((0.01, 0.008, -0.006), math.radians(7))):
        move = V.rigid(offset, turn)
        real, _ = look(cam @ move)
        for way in (V.shift_view, V.shift_view_careful):
            mine, z = way(image, depth, K, move, nothing)
            edge = np.s_[20:-20, 20:-20]                     # what was out of the picture cannot be known
            off = lambda a: np.abs(a[edge].astype(int) - real[edge]).mean(-1)  # noqa: E731
            assert np.median(off(mine)) < 2 and off(mine).mean() < 0.25 * off(image).mean(), (offset, turn, off(mine).mean(), off(image).mean())
            assert abs(np.median(z[edge]) - np.median(look(cam @ move)[1][edge])) < 1e-3


def test_the_gripper_stays_and_the_decoy_changes_nothing():
    image, depth = look(pose([0.5, 0.0, 0.35], DOWN))
    image[200:, 40:80], depth[200:, 40:80] = (10, 20, 30), 0.0              # a finger, too near to have a depth
    image[200:, 170:200], depth[200:, 170:200] = (200, 20, 30), 0.18         # and another one that has it
    seen = np.repeat((depth * 1000).astype(np.uint16)[None], 4, 0)
    seen[1:, :200] += np.array([10, 30, 60], np.uint16)[:, None, None]       # the rest changes as the arm moves
    seen[1:, 200:, :40] += 25
    seen[1:, 200:, 80:170] += 25
    seen[1:, 200:, 200:] += 25
    grip = V.travels_with_camera(seen)
    assert grip[210:, 45:75].all() and grip[210:, 175:195].all() and grip.mean() < 0.15
    move = V.rigid((0.012, 0.005, 0.0), 0.1)
    moved, _ = V.shift_view(image, depth, K, move, grip)
    assert np.array_equal(moved[210:, 45:75], image[210:, 45:75]) and np.array_equal(moved[210:, 175:195], image[210:, 175:195])
    assert not (np.abs(moved.astype(int) - (200, 20, 30)).sum(-1) < 30)[:190].any()                                         # no ghost of it elsewhere
    same = V.decoy(image, depth, K, move, grip)
    away = lambda a: np.abs(a[20:190, 20:-20].astype(int) - image[20:190, 20:-20]).mean()  # noqa: E731
    assert 0 < away(same) < 0.2 * away(moved)


def demo(n=120, close=95):
    """A demonstration that goes down in a straight line, waits 10 frames, closes the gripper and ends."""
    st = np.zeros((n, 8), np.float32)
    way = np.clip(np.arange(n) / (close - 10), 0, 1)[:, None]
    st[:, :3] = (1 - way) * np.array([0.0, 0.0, 0.0]) + way * np.array([0.30, 0.05, -0.30])
    st[:, 3:7] = DOWN
    st[close + 6:, 7] = -0.006
    act = np.c_[st[:, :7], np.where(np.arange(n) >= close, -0.01, 0.0), np.arange(n) >= close + 20].astype(np.float32)
    return st, act


def test_the_way_back():
    st, act = demo()
    cfg, off, turn = V.Recovery(), np.array([0.01, -0.006, 0.004]), math.radians(6)
    run = lambda t: V.way_back(st, act, t, 2, 16, 95, off, turn, cfg, "home", DOWN)  # noqa: E731
    for t in (1, 40, 84, 90, 94):
        obs, a = run(t)
        assert np.allclose(obs[-1, :7], a[0, :7], atol=1e-6)                        # it starts where the arm is
        assert np.allclose(obs[:, :3] - st[t - 1:t + 1, :3], quat_rotate(DOWN, off), atol=1e-6) and np.allclose(np.linalg.norm(a[:, 3:7], axis=1), 1, atol=1e-6)
        n = math.ceil(max(np.linalg.norm(off) / cfg.back_m_s, turn / cfg.back_rad_s) * 20)
        want = act[np.minimum(t + np.arange(16), 119)]
        assert np.allclose(a[n:, :7], want[n:, :7], atol=1e-6) and not np.allclose(a[1, :3], want[1, :3], atol=1e-3)      # and is on the way again after n frames
        extra = np.linalg.norm(np.diff(a[:, :3] - want[:, :3], axis=0), axis=1) * 20
        assert extra.max() < 1.6 * cfg.back_m_s                                     # without jerks
        shut = np.flatnonzero(a[:, 7] < -0.005)
        assert not len(shut) or shut[0] >= max(n + cfg.settle, 95 - t)              # it closes once it is back and at rest, and not before the demonstration does
    assert np.array_equal(run(40)[1][:, 7:], act[40:56, 7:]) and run(94)[1][:, 7].min() < -0.005                         # far from the end nothing is late, and in the end it closes


def test_the_way_back_from_a_wrong_tilt():
    """The point between the fingers never leaves the way of the demonstration: only the tilt comes back, and then the gripper closes."""
    st, act = demo()
    cfg, tilt, across = V.Recovery(tilt_deg=10), math.radians(9), V.across_the_arm([0.4, 0.1, 0.5])
    fingers = lambda a: a[:, :3] + quat_rotate(a[:, 3:7], np.broadcast_to([0.0, 0.0, cfg.fingers_m], (len(a), 3)))  # noqa: E731
    lean = lambda a, b: np.degrees(2 * np.arccos(np.clip(np.abs((a[:, 3:7] * b[:, 3:7]).sum(1)), 0, 1)))  # noqa: E731
    for t in (1, 40, 90):
        obs, a = V.way_back(st, act, t, 2, 16, 95, np.zeros(3), 0.0, cfg, "home", DOWN, tilt=tilt, across=across)
        want = act[np.minimum(t + np.arange(16), 119)]
        assert np.allclose(fingers(a), fingers(want), atol=1e-6) and np.allclose(fingers(obs), fingers(st[t - 1:t + 1]), atol=1e-6)
        assert np.allclose(lean(obs, st[t - 1:t + 1]), 9, atol=0.05) and np.allclose(obs[-1, :7], a[0, :7], atol=1e-6)
        n = math.ceil(tilt / cfg.back_rad_s * 20)
        assert np.allclose(a[n:, :7], want[n:, :7], atol=1e-6) and (np.diff(lean(a, want)) < 0.05).all()
        ahead = quat_rotate(obs[-1, 3:7], [0.0, 0.0, 1.0])                     # it tilts in the vertical plane of the arm and in no other
        assert abs(ahead @ across) < 1e-6 and abs(abs(math.degrees(math.asin(ahead[:2] @ np.array([0.4, 0.1]) / math.hypot(0.4, 0.1)))) - 9) < 0.05
        shut = np.flatnonzero(a[:, 7] < -0.005)
        assert not len(shut) or shut[0] >= n + cfg.settle
    assert V.Recovery().draw(np.random.default_rng(3), 0.1)[2] == 0.0          # off unless it is asked for


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Two demonstrations over the painted table, with the camera 10 cm ahead of the flange, as in the real ones."""
    path = tmp_path_factory.mktemp("w") / "w.zarr"
    root = zarr.open_group(str(path), mode="w")
    home = np.array([0.15, 0.0, 0.70])
    root.attrs["xarm5_conversion"] = {"relative_coordinates": True, "quaternion_hemisphere": "home", "quaternion_reference_xyzw": DOWN.tolist(), "home_xyz_m": home.tolist()}
    fixed = pose([0.10, 0.0, -0.02], [0, 0, 0, 1])
    for e in range(2):
        st, act = demo()
        cams = np.stack([pose(s[:3] + home, s[3:7]) @ fixed for s in st])
        seen = [look(c) for c in cams]
        for im, d in seen:
            im[235:, 100:150], d[235:, 100:150] = (10, 20, 30), 0.0
        g = root.create_group(f"episode_{e}")
        for k, v in (("image", np.stack([s[0] for s in seen])), ("depth", np.stack([(s[1] * 1000).round() for s in seen]).astype(np.uint16)), ("state", st), ("action", act), ("cam_pose_base", cams.astype(np.float32))):
            g.create_dataset(k, data=v, chunks=(1, *v.shape[1:]))
        g.attrs["camera_K_256"] = [K[0], 0, K[2], 0, K[1], K[3], 0, 0, 1]
    return path, home, fixed


@pytest.mark.parametrize("tilt, before", [(0.0, 0.0), (10.0, 0.0), (10.0, 0.004)])
def test_samples_off_the_way(world, tilt, before):
    path, home, fixed = world
    kw = dict(proprio_dropout_prob=0.0, action_representation="relative_ee")
    plain, always = ZarrDataset(str(path), **kw), ZarrDataset(str(path), recovery=dict(p=1.0, tilt_deg=tilt, tilt_p=1.0, before_m=before, before_deg=500 * before), **kw)
    assert np.allclose(always._flange_cam, fixed, atol=1e-5) and always._gripper_pixels[240:, 105:145].all() and always._gripper_pixels.mean() < 0.06
    for i in (3, 60, 88, 100, 118):
        a, b = plain[i], always[i]
        t = plain.frames[i][1]
        if t >= 95:                                                                  # closing or closed: nothing is moved
            assert all(torch.equal(a[k], b[k]) for k in a)
            continue
        s, x = b["observation.state"].numpy().astype(float), b["action"].numpy().astype(float)
        off = np.linalg.norm(s[-1, :3] - a["observation.state"][-1, :3].numpy())
        assert 0 < off < 0.053 + 0.162 * math.radians(tilt) and np.allclose(x[0, :3], 0, atol=1e-6)               # the orders are seen from where the arm is
        p, q = compose_pose(s[-1, :3], s[-1, 3:7], x[:, :3], x[:, 3:7])
        assert np.allclose(p[-1], plain.low_dim["episode_0"][1][min(t + 15, 119), :3], atol=2e-3)                           # and end on the way of the demonstration
        for k in (-2, -1):                                                           # the pictures are the ones from there, each one from its own place
            real, got, was = (look(pose(s[k, :3] + home, s[k, 3:7]) @ fixed)[0], *((x["observation.image"][k].permute(1, 2, 0) * 255).numpy() for x in (b, a)))
            mid = np.s_[30:-40, 30:-30]
            assert np.abs(got[mid] - real[mid]).mean() < 0.35 * np.abs(was[mid] - real[mid]).mean(), (i, k)
        step = s[-1, :3] - s[-2, :3] - (a["observation.state"][-1, :3] - a["observation.state"][-2, :3]).numpy()
        assert (np.linalg.norm(step) < 2e-3) == (before == 0), (i, step)                                                      # and the speed is another one only if it is asked for
    if tilt:
        return
    some = ZarrDataset(str(path), recovery=dict(p=0.5, decoy_p=0.5), **kw)
    kinds = [(not torch.equal(y["observation.state"], plain[i]["observation.state"]), not torch.equal(y["observation.image"], plain[i]["observation.image"])) for i in range(0, 90, 2) for y in (some[i],)]
    moved, touched = np.array(kinds).T
    assert 0.3 < moved.mean() < 0.7 and (touched & ~moved).sum() >= 3 and (~touched).sum() >= 3
    assert all(torch.equal(plain[i][k], ZarrDataset(str(path), recovery=dict(p=0.0, decoy_p=0.0), **kw)[i][k]) for i in (5, 70) for k in plain[i])


def test_tools_whose_tilt_has_to_be_seen(world, tmp_path):
    """One that is always taken straight down and one whose tilt changes: only the second one gets the larger shares."""
    path, home, _ = world
    import shutil
    shutil.copytree(path, tmp_path / "w.zarr")
    root = zarr.open_group(str(tmp_path / "w.zarr"), mode="r+")
    for name, tool, lean in (("episode_0", "flat", 0.0), ("episode_1", "rolled", -12.0), ("episode_2", "rolled", 9.0), ("episode_3", "flat", 0.0)):
        if name not in root:
            shutil.copytree(tmp_path / "w.zarr" / "episode_0", tmp_path / "w.zarr" / name)
        g = root[name]
        g.attrs["tool"] = tool
        st = g["state"][:]
        for s in st:
            s[3:7] = quat_multiply(V._around(V.across_the_arm(s[:3] + home), math.radians(lean)), s[3:7].astype(float))
        g["state"][:] = st
        assert abs(abs(math.degrees(V.tilt_of(st[95, :3] + home, st[95, 3:7]))) - abs(lean)) < 0.01
    d = ZarrDataset(str(tmp_path / "w.zarr"), proprio_dropout_prob=0.0, recovery=dict(p=0.0, decoy_p=0.0, tilt_deg=5, seen_p=1.0, seen_tilt_p=1.0, seen_tilt_deg=15))
    assert d.seen_tools == {"rolled"}
    still = ZarrDataset(str(tmp_path / "w.zarr"), proprio_dropout_prob=0.0)
    for i in (20, 140, 260, 380):
        name, t = d.frames[i]
        same = torch.equal(d[i]["observation.state"], still[i]["observation.state"])
        assert same == (root[name].attrs["tool"] == "flat"), (name, t)
    r, rng = d.recovery, np.random.default_rng(0)
    lean = np.degrees(np.abs([[r.draw(rng, 0.1, seen)[2] for _ in range(400)] for seen in (False, True)]))
    assert 0.4 < (lean[0] == 0).mean() < 0.6 and 4 < lean[0].max() <= 5 and (lean[1] > 0).all() and 14 < lean[1].max() <= 15


def test_every_kind_of_arrival_counts_the_same(tmp_path):
    """Three demonstrations that arrive tilted to one side and one to the other: as often one as the other; a tool that always arrives the same way is not touched."""
    root, home = zarr.open_group(str(tmp_path / "a.zarr"), mode="w"), np.array([0.15, 0.0, 0.70])
    root.attrs["xarm5_conversion"] = {"relative_coordinates": True, "quaternion_hemisphere": "home", "quaternion_reference_xyzw": DOWN.tolist(), "home_xyz_m": home.tolist()}
    for e, (tool, lean, n) in enumerate((("rolled", 26, 120), ("rolled", 28, 120), ("rolled", 25, 120), ("rolled", -27, 130), ("flat", 0, 140), ("flat", 0, 120))):
        st, act = demo(n)
        for s in st:
            s[3:7] = quat_multiply(V._around(V.across_the_arm(s[:3] + home), math.radians(lean)), s[3:7].astype(float))
        g = root.create_group(f"episode_{e}")
        for k, v in (("image", np.zeros((n, 8, 8, 3), np.uint8)), ("state", st), ("action", act)):
            g.create_dataset(k, data=v)
        g.attrs["tool"] = tool
    d = ZarrDataset(str(tmp_path / "a.zarr"))
    w, kinds = d.arrival_weights()
    names = np.array([n for n, _ in d.frames])
    share = lambda *e: sum(w[names == f"episode_{k}"].sum() for k in e)  # noqa: E731
    assert sorted(kinds["rolled"].values()) == [1, 3] and list(kinds["flat"].values()) == [2]
    assert abs(share(0, 1, 2) / share(3) - 1) < 0.03 and np.allclose(w[(names == "episode_4") | (names == "episode_5")], 1.0)
    assert abs(w.sum() / len(w) - 1) < 0.03                                   # each tool keeps its share


def test_far_from_the_tool_it_may_be_more_tilted():
    r, rng = V.Recovery(tilt_deg=10, seen_tilt_p=1.0, seen_tilt_deg=15, seen_tilt_far_deg=30), np.random.default_rng(0)
    most = lambda left, seen: max(abs(math.degrees(r.draw(rng, left, seen)[2])) for _ in range(600))  # noqa: E731
    assert 14 < most(0.0, True) <= 15 and 21 < most(0.075, True) <= 22.5 and 29 < most(0.4, True) <= 30 and most(0.4, False) <= 10
