"""Pruebas sin ROS de las herramientas de factibilidad de aparición (ajuste 2D, bisección, polígono, zarr de v7)."""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "sim"))

import probe_spawn_feasibility as P  # noqa: E402
import v7_coverage as V  # noqa: E402


def test_fit_rigid_2d_recovers_known_transform():
    rng = np.random.default_rng(0)
    w = rng.uniform(-1, 1, size=(9, 2))
    th, t = 0.7, np.array([0.3, -0.5])
    c, s = math.cos(th), math.sin(th)
    d = w @ np.array([[c, -s], [s, c]]).T + t + rng.normal(0, 0.001, w.shape)
    m = P.fit_rigid_2d(w, d)
    assert m["theta_rad"] == pytest.approx(th, abs=2e-3)
    assert m["tx"] == pytest.approx(t[0], abs=2e-3) and m["ty"] == pytest.approx(t[1], abs=2e-3)
    assert m["rms_m"] < 0.003 and not m["reflection"]
    assert np.allclose(P.apply_rigid_2d(m, w), d, atol=0.005)


def test_bisect_boundary_synthetic():
    f = lambda r: r <= 0.237
    b = P.bisect_boundary(f, 0.02, 0.45, 0.01)
    assert b["status"] == "ok" and 0.227 <= b["limit"] <= 0.237
    assert P.bisect_boundary(lambda r: True, 0.02, 0.45, 0.01)["status"] == "censored"
    assert P.bisect_boundary(lambda r: False, 0.02, 0.45, 0.01) == {"limit": 0.0, "status": "inner_fail", "n_probes": 1}


def test_polygon_min_over_yaws_and_margin():
    lims = [{0.0: 0.2, 1.5: 0.3}, {0.0: 0.01, 1.5: 0.4}]
    poly = P.feasible_polygon(lims, [0.0, math.pi / 2], [1.0, 2.0], 0.02)
    assert np.allclose(poly[0], [1.18, 2.0]) and np.allclose(poly[1], [1.0, 2.0])
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert P.point_in_polygon((0.5, 0.5), sq) and not P.point_in_polygon((1.5, 0.5), sq)
    g = P.interior_grid(sq, 0.25)
    assert len(g) >= 9 and all(P.point_in_polygon(p, sq) for p in g)


def test_tilt_independent_of_yaw_and_detects_roll():
    def qz(a):
        return [0, 0, math.sin(a / 2), math.cos(a / 2)]
    ref = [0.2, 0.1, *qz(0.3)[2:]]
    ref = list(np.array(ref) / np.linalg.norm(ref))
    assert P.tilt_deg(ref, ref) == pytest.approx(0, abs=1e-6)
    # giro adicional alrededor de la vertical (premultiplicar por Rz): sin inclinación
    z = np.array(qz(1.0))
    x1, y1, z1, w1 = z[0], z[1], z[2], z[3]
    x2, y2, z2, w2 = ref
    rot = [w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
           w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2]
    assert P.tilt_deg(ref, rot) == pytest.approx(0, abs=1e-6)
    r90 = [math.sin(math.pi / 4), 0, 0, math.cos(math.pi / 4)]
    assert P.tilt_deg([0, 0, 0, 1], r90) == pytest.approx(90, abs=1e-6)


def test_classify_precedence():
    c = lambda **k: P.classify(**{**dict(tf_ok=True, dz_rest=0, tilt=0, disp=0, fall_dz=0.1, max_tilt=25,
                                         max_disp=0.03), **k})
    assert c() == "stable" and c(tf_ok=False) == "tf_missing" and c(dz_rest=-0.2, tilt=60) == "fell"
    assert c(tilt=30, disp=0.1) == "tilted" and c(disp=0.05) == "displaced"


def test_euler_matches_home_orientation():
    q = P.euler_quat_xyzw(3.14159, 0.0, 0.0)
    assert abs(q[0]) > 0.999
    R = P.quat_to_rot(P.euler_quat_xyzw(math.pi, 0, 0.5))
    assert R[2, 2] == pytest.approx(-1, abs=1e-6)  # garra hacia abajo
    assert V.gripper_yaw_from_quat(P.euler_quat_xyzw(math.pi, 0, 0.5)) == pytest.approx(0.5, abs=1e-5)


def test_v7_coverage_reads_synthetic_zarr(tmp_path):
    zarr = pytest.importorskip("zarr")
    root = zarr.open(str(tmp_path / "s.zarr"), mode="w")
    T = 25
    for i in range(3):
        g = root.create_group(f"episode_{i}")
        st = g.create_dataset("state", shape=(T, 8), chunks=(1, 8), dtype="f4")
        ac = g.create_dataset("action", shape=(T, 9), chunks=(1, 9), dtype="f4")
        for k in sorted(set(range(0, T, 10)) | {T - 1}):
            st[k] = [0.2 + 0.01 * i, 0.01 * k, 0.4 - 0.01 * k, 1, 0, 0, 0, 0]
            ac[k] = [0, 0, 0, 1, 0, 0, 0, -0.01 if k >= 10 else 0.0, 0]
    ep = V.read_episode(root["episode_1"], 10)
    assert list(ep["idx"]) == [0, 10, 20, 24]
    row = V.episode_grasp_row("episode_1", ep, -0.005, 0.079)
    assert row["grasp_found"] and row["grasp_index"] == 10
    assert row["flange_x"] == pytest.approx(0.21, abs=1e-6) and row["tcp_z"] == pytest.approx(0.4 - 0.1 - 0.079, abs=1e-5)
    cov = V.summarize([V.episode_grasp_row(f"episode_{i}", V.read_episode(root[f"episode_{i}"], 10), -0.005, 0.079)
                       for i in range(3)], "src.zarr", 10, -0.005, 0.079)
    assert cov["n_with_grasp"] == 3 and cov["source_dataset"] == "src.zarr" and "hull_xy_link_base" in cov


def test_invert_rigid_2d_roundtrip():
    m = {"theta_rad": 0.4, "tx": 0.3, "ty": -0.2}
    p = np.array([[0.1, 0.2], [-0.5, 0.7]])
    assert np.allclose(P.invert_rigid_2d(m, P.apply_rigid_2d(m, p)), p)


def test_calibrate_threshold_and_blob_stats():
    rng = np.random.default_rng(1)
    a1 = rng.integers(100, 104, (64, 64, 3)).astype(np.uint8)
    a2 = rng.integers(100, 104, (64, 64, 3)).astype(np.uint8)
    cal = P.calibrate_threshold(a1, a2, 3.0)
    assert 0 < cal["p_value"] <= 3 and cal["threshold"] == pytest.approx(cal["p_value"] + 3.0)
    m = np.zeros((64, 64), bool)
    m[10:20, 5:15] = True
    st = P.blob_stats(m)
    assert st["area_px"] == 100 and st["bbox"] == [5, 10, 14, 19] and not st["touches_border"]
    assert P.visibility_class(st, 40, 10) == "visible"
    m2 = np.zeros((64, 64), bool)
    m2[0:10, 0:10] = True  # esquina: 2 de 4 lados sobre el borde -> recorte 0.5
    st2 = P.blob_stats(m2)
    assert st2["touches_border"] and st2["crop_frac"] == pytest.approx(0.5)
    m3 = np.zeros((64, 64), bool)
    m3[0:10, :] = True  # tres lados sobre el borde
    assert P.visibility_class(P.blob_stats(m3), 40, 10) == "partial"
    assert P.visibility_class(P.blob_stats(np.zeros((8, 8), bool)), 40, 10) == "none"
    assert P.blob_stats(np.zeros((8, 8), bool))["bbox"] is None


def test_visibility_mask_opening_removes_speckle():
    ref = np.zeros((40, 40, 3), np.uint8)
    img = ref.copy()
    img[10:20, 10:20] = 50
    img[30, 30] = 200  # píxel suelto
    m = P.visibility_mask(img, ref, 10.0, 3)
    assert m[15, 15] and not m[30, 30] and m.sum() == 100


def test_pose_stable_and_validate_defaults():
    assert P.pose_stable(0.001, 1.0, 0.005, 0.005, 5.0, 0.01)
    assert not P.pose_stable(0.006, 1.0, 0.005, 0.005, 5.0, 0.01)
    assert not P.pose_stable(0.0, 6.0, 0.005, 0.005, 5.0, 0.01)
    assert not P.pose_stable(0.0, 1.0, 0.02, 0.005, 5.0, 0.01)
    assert not P.pose_stable(None, None, None, 0.005, 5.0, 0.01)
    a = P.build_parser().parse_args(["validate-poses", "--poses", "p.json", "--out-csv", "o.csv"])
    assert a.max_tilt_deg is None and a.recalibrate is False and a.max_dz == 0.005


def test_policy_view_u8_converts_float_chw_to_uint8_hwc():
    raw = np.zeros((720, 1280, 3), np.uint8)
    seen = {}

    def fake_format(img):  # como GymROS2Env._format_image: float32 [3,S,S] en [0,1]
        seen["shape"] = img.shape
        t = np.zeros((3, 256, 256), np.float32)
        t[0], t[1], t[2] = 10 / 255.0, 128 / 255.0, 255 / 255.0
        return t

    out = P.policy_view_u8(fake_format, raw)
    assert seen["shape"] == (720, 1280, 3)
    assert out.dtype == np.uint8 and out.shape == (256, 256, 3)
    assert tuple(out[0, 0]) == (10, 128, 255)
    with pytest.raises(ValueError):
        P.policy_view_u8(lambda im: np.zeros((256, 256, 3), np.float32), raw)


def test_image_source_tag_and_calibration_rejection(tmp_path):
    tag = P.image_source_tag(256, "AREA")
    assert tag == "policy_view_256_area"
    P.check_calib_source({"image_source": tag}, tag, "c.json")
    with pytest.raises(RuntimeError, match="--recalibrate"):
        P.check_calib_source({"image_source": "policy_view_256_linear"}, tag, "c.json")
    with pytest.raises(RuntimeError, match="--recalibrate"):
        P.check_calib_source({"threshold": 5.0}, tag, "c.json")


def test_old_csv_header_rejected(tmp_path):
    p = tmp_path / "v.csv"
    P.check_csv_header(p, P.VIS_COLS)  # no existe: ok
    old = [c for c in P.VIS_COLS if c != "image_source"]
    p.write_text(",".join(old) + "\n")
    with pytest.raises(RuntimeError, match="CSV nuevo"):
        P.check_csv_header(p, P.VIS_COLS)
    p2 = tmp_path / "ok.csv"
    P.append_row(p2, P.VAL_COLS, {"pose_id": 1, "image_source": "x"})
    P.check_csv_header(p2, P.VAL_COLS)
