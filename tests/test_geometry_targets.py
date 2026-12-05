"""Pruebas de tools/xarm5/build_geometry_targets.py con datos sintéticos (sin datos reales)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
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
