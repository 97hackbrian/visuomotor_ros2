"""Pruebas de tools/xarm5/build_geometry_targets.py con datos sintéticos (sin datos reales)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
PARAMS = Path(__file__).resolve().parents[1] / "visuomotor_bringup/config/xarm5/geometry_targets_params.yaml"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "xarm5"))
import build_geometry_targets as G  # noqa: E402


def test_backproject_roundtrip():
    k = [606.76, 0, 321.99, 0, 606.48, 254.72, 0, 0, 1]
    intr = G.scaled_intrinsics(k, 640, 480, 256)
    fx, fy, cx, cy = intr
    assert fx == pytest.approx(606.76 * 0.4)
    assert cx == pytest.approx((321.99 + 0.5) * 0.4 - 0.5)
    depth = torch.full((1, 256, 256), 0.5)
    pts, valid = G.backproject(depth, intr)
    assert valid.all()
    p = pts[0].numpy()
    u = p[:, 0] / p[:, 2] * fx + cx
    v = p[:, 1] / p[:, 2] * fy + cy
    idx = np.arange(256 * 256)
    assert np.allclose(u, idx % 256, atol=1e-3) and np.allclose(v, idx // 256, atol=1e-3)


def test_fps_distinct_coverage_and_greedy_prefix():
    g = torch.Generator().manual_seed(0)
    pts = torch.rand(2, 4000, 3, generator=g)
    valid = torch.ones(2, 4000, dtype=torch.bool)
    idx, ok = G.farthest_point_sampling(pts, valid, 256)
    assert ok.all() and len(set(idx[0].tolist())) == 256
    sel = pts[0, idx[0]]
    rnd = pts[0, torch.randperm(4000, generator=g)[:256]]

    def mind(a):
        d = torch.cdist(a, a) + torch.eye(len(a)) * 9
        return d.min().item()
    assert mind(sel) > 2 * mind(rnd)
    # orden greedy: los primeros K del FPS de N son el FPS de K (mismo punto inicial)
    idx64, _ = G.farthest_point_sampling(pts, valid, 64)
    assert torch.equal(idx[:, :64], idx64)
    # menos puntos válidos que k: relleno inválido al final
    v2 = valid.clone()
    v2[:, 10:] = False
    _, o2 = G.farthest_point_sampling(pts, v2, 16)
    assert o2[0].sum() == 10 and o2[0, :10].all() and not o2[0, 10:].any()


def test_ransac_plane_and_object():
    rng = np.random.default_rng(0)
    n = 6000
    xy = rng.uniform(-0.2, 0.2, (n, 2))
    z = 0.4 + 0.1 * xy[:, 0] + rng.normal(0, 0.001, n)       # plano inclinado frente a la cámara
    obj = np.stack([rng.uniform(-0.02, 0.02, 300), rng.uniform(-0.02, 0.02, 300)], 1)
    zo = 0.4 + 0.1 * obj[:, 0] - 0.02 + rng.normal(0, 0.001, 300)   # 2 cm hacia la cámara
    pts = np.concatenate([np.c_[xy, z], np.c_[obj, zo]]).astype(np.float32)
    p = torch.as_tensor(pts)[None]
    valid = torch.ones(1, len(pts), dtype=torch.bool)
    tri = torch.as_tensor(rng.integers(0, len(pts), (1, 200, 3)))
    r = G.ransac_plane(p, valid, tri, 0.004)
    assert r["found"][0]
    nrm = r["n"][0].numpy()
    expect = np.array([-0.1, 0, 1.0])
    expect /= np.linalg.norm(expect)
    assert abs(nrm @ expect) > 0.999 and r["h"][0] > 0
    height = (r["h"][0] - p[0] @ r["n"][0]).numpy()
    fg = height > 0.006
    assert fg[-300:].mean() > 0.95 and fg[:n].mean() < 0.02


def test_pose_chain_camera_looks_at_plane():
    t_link_opt = np.eye(4)
    t_link_opt[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    # camera_link con X hacia -z de la base: giro de +90 grados en torno a y
    q = np.array([0.0, np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)])
    state = np.r_[[0.35, 0.0, 0.0], q, 0.0]               # relativo a home (0.15, 0, 0.7)
    t = G.camera_pose_base(state, [0.15, 0.0, 0.7], np.eye(4), t_link_opt)
    assert np.allclose(t[:3, 3], [0.5, 0, 0.7])
    assert np.allclose(t[:3, 2], [0, 0, -1], atol=1e-9)    # eje óptico hacia abajo
    depth = torch.full((1, 256, 256), 0.68)                # plano a z = 0.02
    intr = G.scaled_intrinsics([600, 0, 320, 0, 600, 240, 0, 0, 1], 640, 480, 256)
    g = {"camera_range_m": [0.12, 1.0], "max_points_before_fps": 8000, "seed": 0, "ransac_iterations": 100,
         "ransac_inlier_threshold_m": 0.004, "n_points": 256, "n_fg_points": 64, "fg_min_height_m": 0.006,
         "fg_sigma_k": 4.0, "sigma_ref_m": 0.0021, "z_ref_m": 0.8, "fg_radius_m": 0.015, "fg_min_neighbors": 8}
    box = ((0.0, 1.0), (-0.5, 0.5), (0.0, 1.0))
    r = G.compute_targets(depth, t[None], intr, g, box, 0, 0, "cpu")
    assert r["plane_found"][0] and r["n_valid"][0] == 256
    assert r["plane_centroid_base"][0, 2] == pytest.approx(0.02, abs=1e-4)
    assert G.plane_angle_deg(r["plane_normal_base"], [0, 0, 1])[0] < 0.1
    assert r["fg_n"][0] == 0


def test_foreground_depth_dependent_threshold_and_outliers():
    # plano a 0.8 m con ruido de 2 mm (> 6 mm no, pero 4 sigma = 8.4 mm): el ruido no debe salir como primer plano
    rng = np.random.default_rng(0)
    n = 5000
    xy = rng.uniform(-0.3, 0.3, (n, 2))
    z = 0.8 + rng.normal(0, 0.0021, n)
    obj = np.c_[rng.uniform(-0.02, 0.02, (400, 2)), 0.8 - 0.03 + rng.normal(0, 0.001, 400)]   # objeto de 3 cm
    pts = torch.as_tensor(np.concatenate([np.c_[xy, z], obj]).astype(np.float32))[None]
    valid = torch.ones(1, len(pts[0]), dtype=torch.bool)
    tri = torch.as_tensor(rng.integers(0, len(pts[0]), (1, 200, 3)))
    r = G.ransac_plane(pts, valid, tri, 0.004)
    h_fg = torch.clamp(4.0 * 0.0021 * (pts[..., 2] / 0.8) ** 2, min=0.006)
    mask = valid & ((r["h"][:, None] - torch.einsum("bn,bpn->bp", r["n"], pts)) > h_fg)
    mask = G._radius_outlier_filter(pts, mask, 0.015, 8)
    assert mask[0, :n].sum() < 0.01 * n and mask[0, n:].float().mean() > 0.9


def _scene_with_boxes(boxes, table_z=0.02, size=64):
    """Depth of a camera 0.6 m above a level table, looking straight down, with boxes ((x0, x1), (y0, y1), height)."""
    t = np.eye(4)
    t[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1.0]])                 # x right of the picture = -y; y down = -x
    t[:3, 3] = [0.65, 0.0, table_z + 0.6]
    f = size * 0.9
    intr = (f, f, (size - 1) / 2, (size - 1) / 2)
    v, u = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    depth = np.full((size, size), 0.6)
    for (x0, x1), (y0, y1), h in boxes:
        z = 0.6 - h
        x, y = 0.65 - (v - intr[3]) / f * z, -(u - intr[2]) / f * z
        depth[(x > x0) & (x < x1) & (y > y0) & (y < y1)] = z
    return torch.tensor(depth[None], dtype=torch.float32), t[None], intr


def _outline(x, y):
    """The outline of a rectangle as tool_places.py writes it: its centre and its reach towards 72 sides."""
    c = np.array([np.mean(x), np.mean(y)])
    corners = np.array([[i, j] for i in x for j in y]) - c
    a = np.radians(np.arange(0, 360, 5))
    return {"at": c.tolist(), "rim": (corners @ np.stack([np.cos(a), np.sin(a)])).max(0).tolist()}


def test_only_the_tool_that_is_asked_for_is_rebuilt():
    """Two tools on the table: the foreground is the one asked for, and the other one is in neither of the two clouds."""
    a, b = ((0.60, 0.70), (-0.15, -0.05), 0.03), ((0.60, 0.70), (0.05, 0.15), 0.05)
    depth, t, intr = _scene_with_boxes([a, b])
    g = {**yaml.safe_load(PARAMS.read_text())["geometry_targets"], "n_points": 256, "n_fg_points": 64, "max_points_before_fps": 4096}
    g.update(g["source_policies"]["sim_joints"]["foreground"])
    box = ((0.3, 1.0), (-0.45, 0.45), (0.0, 0.5))
    valid = {"points": "points_valid", "fg_points": "fg_valid"}
    seen = lambda r, k: r[k][0][r[valid[k]][0]] @ t[0][:3, :3].T + t[0][:3, 3]  # noqa: E731
    for asked, other in ((a, b), (b, a)):
        r = G.compute_targets(depth, t, intr, g, box, 0, 50, "cpu", known_table_z=0.02, asked=_outline(*asked[:2]), others=[_outline(*other[:2])], find_plane=False)
        fg, full = seen(r, "fg_points"), seen(r, "points")
        assert len(fg) >= 32 and np.allclose(fg[:, 2], 0.02 + asked[2], atol=1e-3)
        assert (fg[:, 1] * asked[1][0] > 0).all()                                # all of them on its side of the table
        assert len(full) > 200 and not np.isclose(full[:, 2], 0.02 + other[2], atol=1e-3).any() and np.isclose(full[:, 2], 0.02 + asked[2], atol=1e-3).any()
    both = G.compute_targets(depth, t, intr, g, box, 0, 50, "cpu", known_table_z=0.02, find_plane=False)
    assert {round(float(z), 2) for z in seen(both, "fg_points")[:, 2]} == {0.05, 0.07}                              # without outlines, everything that stands out


def test_near_surface_is_the_same_as_asking_for_every_point():
    """The box around the gripper is only a short cut: the same points are left out."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(0)
    surf, pts = rng.uniform(-0.1, 0.1, (400, 3)), torch.tensor(rng.uniform(-0.3, 0.3, (2, 3000, 3)), dtype=torch.float32)
    valid = torch.tensor(rng.uniform(size=(2, 3000)) > 0.2)
    v, n = G.exclude_near(pts, valid, [surf, G.NearSurface(surf)], 0.02)
    near = np.stack([np.isfinite(cKDTree(surf).query(p, distance_upper_bound=0.02)[0]) for p in pts.numpy()])
    assert np.array_equal(v.numpy(), valid.numpy() & ~near) and n.tolist() == (valid.numpy() & near).sum(1).tolist() and n.min() > 50
