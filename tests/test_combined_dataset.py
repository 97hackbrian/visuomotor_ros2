"""Pruebas del dataset único v8 + v9 + Free-Drive (tools/xarm5/combined_dataset_lib.py y build_combined_training_set.py).

Todo sintético: altura de la herramienta con profundidad simulada, particiones de validación, K escalada, pose de la cámara
con los encoders, límites de alcance vectorizados contra los escalares del puente, y el armado completo con fuentes
sintéticas (atributos, convenciones, tabla de episodios).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "xarm5"))
sys.path.insert(0, str(ROOT / "visuomotor_bringup"))

import build_combined_training_set as B  # noqa: E402
import build_geometry_targets as G  # noqa: E402
import combined_dataset_lib as L  # noqa: E402

PARAMS = yaml.safe_load(L.DEFAULT_PARAMS.read_text())["geometry_targets"]


def render_depth(k256, box_h, plane_dist=0.30, half=0.02, size=256):
    """Profundidad (mm) de una caja de ``box_h`` m sobre un plano a ``plane_dist`` m de la cámara (mirando hacia abajo)."""
    fx, fy, cx, cy = L.intr_from_k9(k256)
    v, u = np.mgrid[0:size, 0:size]
    x, y = (u - cx) / fx * (plane_dist - box_h), (v - cy) / fy * (plane_dist - box_h)
    on_box = (np.abs(x) < half) & (np.abs(y) < half)
    return (np.where(on_box, plane_dist - box_h, plane_dist) * 1000).round().astype(np.uint16)


def test_k256_scaling():
    k = [606.76, 0, 321.99, 0, 606.48, 254.72, 0, 0, 1]
    k256 = L.k256_from_k640(k, 640, 480, 256)
    assert k256[0] == pytest.approx(606.76 * 0.4) and k256[4] == pytest.approx(606.48 * 256 / 480)
    assert k256[2] == pytest.approx((321.99 + 0.5) * 0.4 - 0.5) and k256[8] == 1.0
    assert L.intr_from_k9(k256) == (k256[0], k256[4], k256[2], k256[5])
    assert np.allclose(L.intr_from_k9(k256), G.scaled_intrinsics(k, 640, 480, 256))


def test_tool_height_synthetic_box():
    k256 = L.k256_from_k640([606.76, 0, 321.99, 0, 606.48, 254.72, 0, 0, 1], 640, 480)
    d = render_depth(k256, 0.15)
    r = L.tool_height_frame(d, L.intr_from_k9(k256), PARAMS, 1.0, 0.001, np.random.default_rng(0))
    assert r is not None and r["height_m"] == pytest.approx(0.15, abs=0.003)
    assert r["cam_to_tool_m"] == pytest.approx(0.15, abs=0.003)
    ep = np.stack([d] * 20)
    out = L.tool_height_from_depth(ep, L.intr_from_k9(k256), PARAMS, 1.0, 0.001)
    assert out["method"] == "depth_plane_ransac" and out["tool_height_m"] == pytest.approx(0.15, abs=0.003)
    assert out["tool_height_iqr_m"] < 0.002 and len(out["frames_used"]) == 10
    # sin caja: no hay primer plano -> sin medida
    flat = np.stack([render_depth(k256, 0.0)] * 20)
    assert L.tool_height_from_depth(flat, L.intr_from_k9(k256), PARAMS, 1.0, 0.001)["method"] == "none"
    # cuadros sin profundidad al final se saltan (usa los últimos válidos)
    gap = ep.copy()
    gap[-5:] = 0
    assert L.tool_height_from_depth(gap, L.intr_from_k9(k256), PARAMS, 1.0, 0.001)["frames_used"][-1] == 14


def test_stratified_validation_reproducible():
    strata = {f"s{i}": [f"episode_{10 * i + j}" for j in range(10)] for i in range(4)}
    a = L.pick_validation(strata, 0.10, 42, mode="total")
    assert a == L.pick_validation(strata, 0.10, 42, mode="total") and len(a) == 4
    assert a != L.pick_validation(strata, 0.10, 7, mode="total")
    assert len(set(x.split("_")[1][0] for x in a)) >= 2                    # reparte entre estratos
    fd = {"C_baja": [f"e{i}" for i in range(5)], "A_x": ["a1", "a2", "a3"]}
    v = L.pick_validation(fd, 0.15, 42, mode="per_stratum", min_one_if_ge=4)
    assert sum(x.startswith("e") for x in v) == 1 and not any(x.startswith("a") for x in v)
    lab = L.terciles([0.1, 0.2, 0.3, None, 0.4, 0.5, 0.6])
    assert list(lab[[0, 6]]) == [0, 2] and lab[3] == -1


def fake_source(path, n, kind, rng, with_depth):
    import zarr
    from numcodecs import Blosc
    root = zarr.open_group(str(path), mode="w")
    conv = {"home_xyz_m": [0.15, 0.0, 0.75], "home_rpy_rad": [3.1, -0.4, 0.0], "quaternion_hemisphere": "home",
            "quaternion_reference_xyzw": [0.97, 0.0, 0.21, 0.02], "relative_coordinates": True, "orientation_mode": "arm_plane",
            "timestamp": 1.0}
    root.attrs["xarm5_conversion"] = conv
    k = [606.76, 0, 321.99, 0, 606.48, 254.72, 0, 0, 1]
    k256 = L.k256_from_k640(k, 640, 480)
    comp = Blosc("lz4", 5)
    for i in range(n):
        t = 40
        e = root.create_group(f"episode_{i}")
        st = np.zeros((t, 8), np.float32)
        st[:, 0] = np.linspace(0, 0.1, t)
        st[:, 3:7] = [0.97, 0.0, 0.21, 0.02]
        st[:, 3:7] /= np.linalg.norm(st[0, 3:7])
        act = np.zeros((t, 9), np.float32)
        act[:, :8] = st
        act[-20:, 8] = 1.0
        for nm, a in (("state", st), ("action", act), ("timestamp", np.arange(t) / 20.0), ("image_stamp", 100.0 + np.arange(t) / 20.0),
                      ("pose_stamp", 100.0 + np.arange(t) / 20.0)):
            e.create_dataset(nm, data=a, chunks=(1,) + a.shape[1:] if a.ndim > 1 else (t,), compressor=comp)
        e.create_dataset("image", data=rng.integers(0, 255, (t, 256, 256, 3), dtype=np.uint8), chunks=(1, 256, 256, 3), compressor=comp)
        at = {"home_xyz_m": conv["home_xyz_m"], "relative_coordinates": True, "quaternion_hemisphere": "home",
              "sampling_rate_hz": 20.0, "audit_flags": [], "pose_source": "xarm5_encoders" if kind == "fd" else "droid_rgbd"}
        if kind == "fd":
            at.update({"episode_kind": ["C", "D1"][i % 2], "height_class": "baja", "source_dataset": "raw", "source_episode": f"episode_{i:04d}",
                       "camera": {"K": k, "width": 640, "height": 480, "depth_unit_m": 0.001, "record_depth": True}})
            e.create_dataset("depth", data=np.stack([render_depth(k256, 0.10)] * t), chunks=(1, 256, 256), compressor=comp)
        root[f"episode_{i}"].attrs.update(at)
    return root


def test_build_from_synthetic_sources(tmp_path):
    """Armado con Free-Drive sintético (la rama de v8/v9 usa cachés reales; se prueba con los datos reales en la corrida de prueba)."""
    rng = np.random.default_rng(0)
    fd = tmp_path / "fd.zarr"
    fake_source(fd, 5, "fd", rng, True)
    # el Context de la fuente fd solo necesita el home y la extrínseca; T_link_opt de una calibración
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps({"T_link_opt": np.eye(4).tolist()}))
    cache = tmp_path / "cache"
    cache.mkdir()
    dst = tmp_path / "out.zarr"
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"val_episodes": []}))
    rc = B.main(["--dst", str(dst), "--sources", "fd", "--fd-dataset", str(fd), "--fd-link-opt-calib", str(calib), "--workers", "1",
                 "--fd-val-fraction", "0.2"])
    assert rc == 0
    import zarr
    g = zarr.open_group(str(dst), mode="r")
    assert sorted(g.group_keys(), key=B.nat_key) == [f"episode_{i}" for i in range(5)]
    e = g["episode_0"]
    assert e["depth"].shape == (40, 256, 256) and e["depth"].dtype == np.uint16 and e["depth"].chunks == (1, 256, 256)
    assert "zstd" in repr(e["depth"].compressor)
    assert e["cam_pose_base"].shape == (40, 4, 4) and np.isfinite(np.asarray(e["cam_pose_base"])).all()
    a = dict(e.attrs)
    assert a["source"] == "fd" and a["pose_source"] == "xarm5_encoders" and a["episode_kind"] == "C" and a["height_class"] == "baja"
    assert a["tool_height_plane_m"] == pytest.approx(0.10, abs=0.004) and a["tool_height_plane_method"] == "depth_plane_ransac"
    assert a["tool_height_method"] in ("differential", "differential_source_table", "none")   # la geometría sintética no es coherente con la pose
    assert a["camera_K_256"][0] == pytest.approx(606.76 * 0.4) and a["camera_K_640"][0] == pytest.approx(606.76)
    assert a["source_episode"] == "episode_0" and a["depth_scale_correction"] == pytest.approx(0.986)
    conv = g.attrs["xarm5_conversion"]
    assert conv["home_xyz_m"] == [0.15, 0.0, 0.75] and conv["combined"] is True
    assert "combined_dataset" in dict(g.attrs) and g.attrs["combined_dataset"]["sources"][0]["label"] == "fd"
    # cam_pose de encoders: la posición de la cámara = TCP + extrínseca (aquí solo comprueba la cadena)
    ctx = G.Context(__import__("argparse").Namespace(**dict(
        dataset=str(fd), frames_cache=str(cache), out=str(dst), params=str(L.DEFAULT_PARAMS), alignment=str(G.DEFAULT_ALIGNMENT),
        table_markers=str(G.DEFAULT_MARKERS), home_params=str(G.DEFAULT_HOME), bridge_params=str(L.DEFAULT_BRIDGE),
        raw_dataset="", droid_dir="", start_poses="", device="cpu")))
    st = np.asarray(g["episode_0"]["state"][5], dtype=np.float64)
    expect = G.camera_pose_base(st, ctx.home, ctx.t_tcp_link, np.eye(4))
    assert np.allclose(np.asarray(e["cam_pose_base"][5]), expect, atol=1e-5)
    # tabla de episodios y partición
    rows = list(csv.DictReader(open(tmp_path / "out_episodes.csv")))
    assert [r["name"] for r in rows] == [f"episode_{i}" for i in range(5)] and set(rows[0]) == set(B.CSV_COLUMNS)
    val = json.loads((tmp_path / "out_val_episodes.json").read_text())["val_episodes"]
    assert sum(int(r["val"]) for r in rows) == len(val)
    rep = B.check_dataset(str(dst))
    assert rep["issues"] == [] and rep["pose_sources"] == {"xarm5_encoders": 5}
    # conservar los arreglos de la fuente byte a byte
    src = zarr.open_group(str(fd), mode="r")["episode_2"]
    assert np.array_equal(np.asarray(src["image"]), np.asarray(g["episode_2"]["image"]))
    assert g["episode_2"]["image"].chunks == src["image"].chunks


def test_conventions_must_match():
    a = {"home_xyz_m": [0.15, 0, 0.75], "quaternion_hemisphere": "home", "relative_coordinates": True,
         "orientation_mode": "arm_plane", "home_rpy_rad": [1, 2, 3], "quaternion_reference_xyzw": [0, 0, 0, 1]}
    b = dict(a)
    assert B.check_conventions({"v8": a, "fd": b}) == a
    b["home_xyz_m"] = [0.16, 0, 0.75]
    with pytest.raises(ValueError):
        B.check_conventions({"v8": a, "fd": b})


def test_split_validation_keeps_v8_set():
    rows = [{"new": f"episode_{i}", "source": "v8", "source_episode": f"episode_{i}", "episode_kind": "v8_mesa",
             "height_class": "mesa", "tool_height_m": 0.02, "final_xyz": [0.5, 0, 0.3]} for i in range(10)]
    rows += [{"new": f"episode_{10 + i}", "source": "v9", "source_episode": f"episode_{i}", "episode_kind": "v9_libre",
              "height_class": "desconocida", "tool_height_m": 0.02 + 0.01 * i, "final_xyz": [0.4 + 0.02 * (i % 7), 0.05 * (i % 5) - 0.1, 0.3]}
             for i in range(60)]
    v8_val = ["episode_7", "episode_3"]
    a, info = B.split_validation(rows, v8_val, 42, 0.10, 0.15)
    assert {"episode_7", "episode_3"} <= set(a) and a == B.split_validation(rows, v8_val, 42, 0.10, 0.15)[0]
    assert sum(1 for x in a if int(x.split("_")[1]) >= 10) == 6 and info["v9"]["n"] == 6
    with pytest.raises(ValueError):
        B.split_validation(rows, ["episode_99"], 42, 0.10, 0.15)


def test_vectorised_reach_matches_bridge_classes():
    from visuomotor_bringup.xarm5_interface import ReachLimit, WorkspaceLimits, arm_azimuth, arm_plane_params, quat_to_matrix  # noqa
    lim = L.load_limits(L.DEFAULT_BRIDGE, "bridge")
    box = WorkspaceLimits(lim.x[0], lim.x[1], lim.y[0], lim.y[1], lim.z[0], lim.z[1], lim.min_radius_xy, lim.max_radius_xy)
    reach = ReachLimit(lim.shoulder, lim.wrist_offset, lim.max_reach, lim.min_reach)
    rng = np.random.default_rng(1)
    xyz = np.c_[rng.uniform(0.05, 0.85, 200), rng.uniform(-0.5, 0.5, 200), rng.uniform(0.2, 0.9, 200)]
    q = rng.normal(size=(200, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    res = L.out_of_reach(xyz, q, lim, tol=0.03)
    for i in range(200):
        pitch = arm_plane_params(q[i], arm_azimuth(xyz[i]))[0]
        assert res["reach_m"][i] == pytest.approx(reach.reach(xyz[i], pitch), abs=1e-9)
        assert res["box"][i] == (np.linalg.norm(box.clamp(xyz[i])[0] - xyz[i]) > 0.03)
    rel = L.load_limits(L.DEFAULT_RELAXED, "relaxed")
    assert rel.max_reach == pytest.approx(0.6406) and rel.max_radius_xy == pytest.approx(0.80) and rel.x == (0.10, 0.80)
    assert lim.max_reach == pytest.approx(0.6214)


def cam_down(h):
    """Pose de una cámara óptica mirando hacia abajo (z óptica = -z base) a altura ``h`` sobre la mesa (z base = 0)."""
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[2, 3] = h
    return T


def diff_episode(k256, tool_h, big=False, n0=20, n1=25, h_start=0.7, h_end=0.4):
    half = 0.05 if big else 0.02
    d = np.stack([render_depth(k256, 0.0, plane_dist=h_start)] * n0 + [render_depth(k256, tool_h, plane_dist=h_end, half=half)] * n1)
    cam = np.stack([cam_down(h_start)] * n0 + [cam_down(h_end)] * n1)
    return d, cam


def test_differential_tool_height_and_big_flat_tool():
    k256 = L.k256_from_k640([606.76, 0, 321.99, 0, 606.48, 254.72, 0, 0, 1], 640, 480)
    intr = L.intr_from_k9(k256)
    for big in (False, True):                 # herramienta que ocupa ~35 % de la imagen: el plano relativo falla
        d, cam = diff_episode(k256, 0.15, big)
        zt = L.table_z_start(d, cam, intr, PARAMS, 1.0, 0.001)
        assert zt["z_table_m"] == pytest.approx(0.0, abs=0.003)
        r = L.tool_height_differential(d, cam, intr, PARAMS, 1.0, 0.001, zt["z_table_m"])
        assert r["tool_height_m"] == pytest.approx(0.15, abs=0.004) and r["cam_to_tool_m"] == pytest.approx(0.25, abs=0.004)
    # sesgo constante de pose (+22 mm en z de TODO el episodio) se cancela con z_mesa del mismo episodio
    d, cam = diff_episode(k256, 0.15)
    cam = cam.copy()
    cam[:, 2, 3] += 0.022
    zt = L.table_z_start(d, cam, intr, PARAMS, 1.0, 0.001)
    r = L.tool_height_differential(d, cam, intr, PARAMS, 1.0, 0.001, zt["z_table_m"])
    assert zt["z_table_m"] == pytest.approx(0.022, abs=0.003) and r["tool_height_m"] == pytest.approx(0.15, abs=0.004)
    # z_mesa de la fuente (D1): se usa la que se da
    r2 = L.tool_height_differential(d, cam, intr, PARAMS, 1.0, 0.001, 0.022)
    assert r2["tool_height_m"] == pytest.approx(0.15, abs=0.004)
    # herramienta apoyada en la mesa (1,7 cm, menos que el umbral de 2 cm): usa el umbral de ruido
    d, cam = diff_episode(k256, 0.017, h_end=0.30)
    zt = L.table_z_start(d, cam, intr, PARAMS, 1.0, 0.001)
    r = L.tool_height_differential(d, cam, intr, PARAMS, 1.0, 0.001, zt["z_table_m"])
    assert r["tool_height_m"] == pytest.approx(0.017, abs=0.004) and r["threshold_m"] < 0.02
    # sin mesa visible al inicio: sin z_mesa
    flat = np.zeros_like(d[:25])
    assert L.table_z_start(np.concatenate([flat, d[25:]]), cam, intr, PARAMS, 1.0, 0.001)["z_table_m"] is None
    assert L.tool_height_differential(d, cam, intr, PARAMS, 1.0, 0.001, None)["tool_height_m"] is None


def test_freeze_copies_companions(tmp_path):
    """freeze_training_set.sh congela el dataset único con sus acompañantes (en una carpeta temporal, con datos sintéticos)."""
    import shutil
    import subprocess
    import zarr
    sys.path.insert(0, str(ROOT / "tests"))
    from test_state_conditioning_aux import make_source_and_sidecar
    from visuomotor_core.dataset.zarr_dataset import ZarrDataset
    d = tmp_path / "d"
    d.mkdir()
    src, aux, _ = make_source_and_sidecar(str(tmp_path / "mk"))
    shutil.copytree(src, d / "ds_x.zarr")
    shutil.copytree(aux, d / "ds_x_geom.zarr")
    zarr.open_group(str(d / "ds_x_geom.zarr"), mode="r+").attrs["source_dataset"] = "datasets/ds_x.zarr"
    (d / "ds_x_episodes.csv").write_text("name\nepisode_0\n")
    (d / "ds_x_val_episodes.json").write_text(json.dumps({"val_episodes": ["episode_1"], "dataset": "ds_x.zarr"}))
    (d / "ds_x_conversion_report.json").write_text("{}")
    r = subprocess.run([str(ROOT / "tools/xarm5/freeze_training_set.sh"), "ds_x", "2026-12-06"], env={**__import__("os").environ, "DATASETS_DIR": str(d)},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr + r.stdout
    for f in ("ds_x_2026-12-06.zarr", "ds_x_2026-12-06_geom.zarr", "ds_x_2026-12-06_episodes.csv",
              "ds_x_2026-12-06_val_episodes.json", "ds_x_2026-12-06_conversion_report.json"):
        assert (d / f).exists(), f
    assert not (d / "ds_x_2026-12-06_geom.zarr" / ".zattrs").stat().st_mode & 0o222          # solo lectura
    g = zarr.open_group(str(d / "ds_x_2026-12-06_geom.zarr"), mode="r")
    assert g.attrs["source_dataset"].endswith("ds_x_2026-12-06.zarr") and g.attrs["frozen_from_source_dataset"] == "datasets/ds_x.zarr"
    assert json.loads((d / "ds_x_2026-12-06_val_episodes.json").read_text())["dataset"] == "ds_x_2026-12-06.zarr"
    ds = ZarrDataset(str(d / "ds_x_2026-12-06.zarr"), n_obs_steps=2, h_act=4, aux_root=str(d / "ds_x_2026-12-06_geom.zarr"))
    assert "aux.points" in ds[0]                                                              # la huella sigue valiendo
    for p in (d / "ds_x_2026-12-06.zarr", d / "ds_x_2026-12-06_geom.zarr"):
        subprocess.run(["chmod", "-R", "u+w", str(p)])


def yellow_scene(table_d, panel_below=0.03, size=256):
    """Mesa fronto-paralela a ``table_d`` m y, abajo (25 % inferior), un panel AMARILLO ``panel_below`` m más lejos."""
    d = np.full((size, size), int(table_d * 1000), np.uint16)
    rgb = np.full((size, size, 3), 235, np.uint8)
    r0 = int(0.75 * size)
    d[r0:] = int((table_d + panel_below) * 1000)
    rgb[r0:] = (255, 215, 0)
    return rgb, d


def test_support_edge_detector_and_correction_logic():
    k256 = L.k256_from_k640([606.76, 0, 321.99, 0, 606.48, 254.72, 0, 0, 1], 640, 480)
    intr = L.intr_from_k9(k256)
    cfg = PARAMS["support_raise"]
    for table_d, expect_raised in ((0.70, False), (0.60, False)):
        rgb, d = yellow_scene(table_d, 0.05)
        e = L.support_edge_episode([rgb] * 5, [d] * 5, intr, PARAMS, 1.0, 0.001)
        assert e["edge_height_m"] == pytest.approx(-0.05, abs=0.004) and L.classify_edge(e["edge_height_m"], cfg) is expect_raised
    # mesa elevada 10 cm: el panel (fijo) queda 13 cm bajo la mesa visible
    rgb, d = yellow_scene(0.60, 0.14)
    e = L.support_edge_episode([rgb] * 5, [d] * 5, intr, PARAMS, 1.0, 0.001)
    assert e["edge_height_m"] == pytest.approx(-0.14, abs=0.004) and L.classify_edge(e["edge_height_m"], cfg) is True
    # z del borde en la base: cámara a 0,73 m mirando abajo, panel a 0,74 m de ella (z = -0,01)
    e = L.support_edge_episode([rgb] * 5, [d] * 5, intr, PARAMS, 1.0, 0.001, [cam_down(0.73)] * 5)
    assert e["edge_z_base_m"] == pytest.approx(-0.01, abs=0.004)
    assert L.classify_edge(-0.115, cfg) is None and L.classify_edge(-0.002, cfg) is None and L.classify_edge(None, cfg) is None   # banda y rango
    # sin amarillo: sin detección
    assert L.support_edge_episode([np.full((256, 256, 3), 200, np.uint8)] * 5, [d] * 5, intr, PARAMS, 1.0, 0.001)["edge_height_m"] is None
    # vecinos en el tiempo y bloques
    order = [f"e{i}" for i in range(8)]
    flags = {"e0": False, "e1": None, "e2": False, "e3": True, "e4": None, "e5": True, "e6": None, "e7": None}
    out, how = L.resolve_with_neighbors(order, flags)
    assert [out[k] for k in order] == [False, False, False, True, True, True, True, True]
    assert how["e1"] == "temporal_neighbors" and how["e0"] == "detector"
    assert L.raised_blocks(order, out) == [(3, 7)]
    assert L.raised_blocks(order, {k: False for k in order}) == []


def test_apply_support_correction_shifts_only_raised_v9(tmp_path):
    import zarr
    sys.path.insert(0, str(ROOT / "tools" / "xarm5"))
    root = zarr.open_group(str(tmp_path / "t.zarr"), mode="w")
    rows = []
    for i, (src, raised) in enumerate((("v9", True), ("v9", False), ("v8", True), ("fd", True))):
        e = root.create_group(f"episode_{i}")
        e.create_dataset("state", data=np.zeros((5, 8), np.float32), chunks=(1, 8))
        e.create_dataset("action", data=np.zeros((5, 9), np.float32), chunks=(1, 9))
        e.create_dataset("cam_pose_base", data=np.tile(np.eye(4, dtype=np.float32), (5, 1, 1)), chunks=(5, 4, 4))
        rows.append({"new": f"episode_{i}", "source": src, "support_raised": raised, "support_raise_m": 0.104 if raised else 0.0,
                     "support_raise_method": "yellow_panel_edge", "support_raise_measured_m": None, "tool_height_m": 0.2,
                     "edge_z_base_m": -0.05})
    chk = B.apply_support_correction(str(tmp_path / "t.zarr"), rows, 0.104, ["v9"])
    g = zarr.open_group(str(tmp_path / "t.zarr"), mode="r")
    assert np.allclose(g["episode_0"]["state"][:, 2], 0.104) and np.allclose(g["episode_0"]["action"][:, 2], 0.104)
    assert np.allclose(np.asarray(g["episode_0"]["cam_pose_base"])[:, 2, 3], 0.104) and g["episode_0"].attrs["pose_z_correction_m"] == 0.104
    for i in (1, 2, 3):                                   # no elevada, v8 y fd no se tocan
        assert np.allclose(g[f"episode_{i}"]["state"][:, 2], 0.0) and g[f"episode_{i}"].attrs["pose_z_correction_m"] == 0.0
    assert g["episode_0"].attrs["tool_height_above_base_table_m"] == pytest.approx(0.304)
    assert chk["v9/raised"]["edge_z_base_after_m_median"] == pytest.approx(-0.05 + 0.104)


def test_support_labels_file_overrides_detector(tmp_path):
    """--support-raise-labels: las etiquetas del archivo (por raw_episode) anulan al detector solo en la fuente indicada."""
    def row(i, src, raw, det, t):
        return {"new": f"episode_{i}", "source": src, "source_episode": f"episode_{i}", "raw_episode": raw, "raised_detector": det,
                "time_key": float(t), "z_table_start_m": None, "deferred": False, "raw_bag": f"bag{i}"}
    rows = [row(0, "v9", "episode_10", True, 0), row(1, "v9", "episode_11", False, 1), row(2, "v9", "episode_12", True, 2),
            row(3, "v9", "episode_99", None, 3), row(4, "v8", "episode_10", False, 4)]
    labels = {"method": "detector + majority w9", "episodes": {
        "episode_10": {"raised": True, "raised_detector": True, "changed_by_smoothing": False},
        "episode_11": {"raised": True, "raised_detector": False, "changed_by_smoothing": True},
        "episode_12": {"raised": False, "raised_detector": True, "changed_by_smoothing": True}}}
    info = B.resolve_support_raise(rows, PARAMS, ["v9", "v8"], labels, "v9")
    by = {r["new"]: r for r in rows}
    assert [by[f"episode_{i}"]["support_raised"] for i in range(3)] == [True, True, False]
    assert by["episode_1"]["support_raise_method"] == "labels_file:yellow_panel_edge" and by["episode_1"]["changed_by_smoothing"] is True
    assert by["episode_0"]["changed_by_smoothing"] is False
    assert by["episode_3"]["support_raise_method"] == "temporal_neighbors" and by["episode_3"]["support_raised"] is False   # fuera del archivo
    assert by["episode_4"]["support_raised"] is False and by["episode_4"]["changed_by_smoothing"] is None            # v8: no usa el archivo (mismo raw_episode)
    assert by["episode_0"]["support_raise_m"] == pytest.approx(0.104) and by["episode_2"]["support_raise_m"] == 0.0
    assert info["v9"]["labels_file"]["applied"] == 3 and info["v9"]["labels_file"]["changed_by_smoothing"] == 2
    assert info["v9"]["labels_file"]["not_in_file"] == 1 and info["v9"]["blocks"][0]["n"] == 2
    # sin archivo: solo el detector (con vecinos)
    rows2 = [dict(r) for r in rows]
    B.resolve_support_raise(rows2, PARAMS, ["v9", "v8"])
    assert [r["support_raised"] for r in rows2[:3]] == [True, False, True]
