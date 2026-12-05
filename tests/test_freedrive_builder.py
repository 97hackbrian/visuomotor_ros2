"""Pruebas del armado del dataset de entrenamiento desde episodios crudos de Free-Drive (tools/xarm5/freedrive/), sin ROS.

Episodios sintéticos (``make_synthetic_episodes.py``) -> ``build_freedrive_dataset.py`` -> comparación con el dataset de
referencia del modelo v8, la verdad del generador, el código de tiempo de las imágenes, los episodios malos excluidos, el
estimador de desfase (``estimate_time_offset.py``) y el programa de celdas (``make_freedrive_schedule.py``).
"""
import json
import sys
from argparse import Namespace
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "tools" / "xarm5" / "freedrive"
sys.path.insert(0, str(FD))

import build_freedrive_dataset as B  # noqa: E402
import estimate_time_offset as E  # noqa: E402
import make_freedrive_schedule as S  # noqa: E402
import make_synthetic_episodes as M  # noqa: E402

REFERENCE = ROOT / "datasets" / "demonstrations_real_v8_xarm5_2026-11-27.zarr"
DELAY = 0.04
BAD = ["err", "nohold", "camgap", "sha"]
EXPECT_REASON = {"err": "err != 0", "nohold": "sin tramo quieto", "camgap": "hueco de cámara", "sha": "sha256"}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("fd")
    raw = base / "demonstrations_freedrive_test"
    a = M.build_parser().parse_args(["--out", str(raw), "--n", "7", "--bad", ",".join(BAD), "--image-delay-s", str(DELAY),
                                     "--drop-prob", "0.02", "--rest-s", "1.2", "--move-s", "4", "--hold-s", "2.5", "--seed", "3"])
    truth = M.generate(raw, a)
    dst = base / "test_xarm5.zarr"
    ref = REFERENCE if REFERENCE.exists() else None
    if ref is None:
        pytest.skip("falta el dataset de referencia")
    rc = B.main(["--raw", str(raw), "--dst", str(dst), "--reference", str(ref), "--robot-time-offset-s", str(DELAY), "--with-depth"])
    assert rc == 0
    import zarr
    return {"raw": raw, "dst": dst, "truth": {t["episode"]: t for t in truth}, "g": zarr.open_group(str(dst), mode="r"),
            "report": json.loads((base / "test_xarm5_conversion_report.json").read_text())}


def test_arrays_dtypes_attrs_match_reference(built):
    import zarr
    ref = zarr.open_group(str(REFERENCE), mode="r")
    e_ref, e = ref["episode_0"], built["g"]["episode_0"]
    for name in e_ref.array_keys():
        assert name in e, name
        r, d = e_ref[name], e[name]
        assert d.dtype == r.dtype and d.shape[1:] == r.shape[1:], name
        assert repr(d.compressor) == repr(r.compressor), name
        if name in ("image", "state", "action"):
            assert d.chunks[1:] == r.chunks[1:], name
    assert e["joints"].shape[1:] == (5,) and e["depth"].dtype == np.uint16 and e["depth"].shape[1:] == (256, 256)
    conv_ref = dict(ref.attrs)["xarm5_conversion"]
    conv = dict(built["g"].attrs)["xarm5_conversion"]
    for k in ("relative_coordinates", "quaternion_hemisphere", "orientation_mode", "home_xyz_m", "home_rpy_rad"):
        assert conv[k] == conv_ref[k], k
    assert np.allclose(conv["quaternion_reference_xyzw"], conv_ref["quaternion_reference_xyzw"], atol=1e-6)
    assert conv["pose_source"] == "xarm5_encoders" and e.attrs["pose_source"] == "xarm5_encoders"
    for k in ("sampling_rate_hz", "orientation_mode", "relative_coordinates", "home_xyz_m", "frame", "ee_frame"):
        assert k in dict(ref["episode_0"].attrs) and k in dict(e.attrs), k
    for k in ("source_raw", "source_episode", "schedule", "label", "stop_reason", "save_trigger", "robot_time_offset_s",
              "done_frames", "audit_flags", "audit_warnings"):
        assert k in dict(e.attrs), k


def test_grid_pose_matches_generator(built):
    home = np.array([0.15009, 0.0, 0.75])
    for k in sorted(built["g"].group_keys()):
        e = built["g"][k]
        tr = M.Trajectory.from_dict(built["truth"][e.attrs["source_episode"]]["trajectory"])
        t = np.asarray(e["timestamp"])
        assert np.allclose(np.diff(t), 0.05, atol=1e-9)
        xyz, rpy, jn = tr.pose_at(t - DELAY)
        s = np.asarray(e["state"], dtype=np.float64)
        assert np.abs(s[:, :3] + home - xyz).max() < 1e-3
        q_true = np.array([B.rpy_to_quat(*r) for r in rpy])
        assert (np.abs(np.sum(s[:, 3:7] * q_true, axis=1)) > 1 - 1e-6).all()
        assert np.abs(np.asarray(e["joints"]) - jn).max() < 1e-3
        assert np.allclose(np.asarray(e["action"])[:, :8], s)
        assert (s[:, 7] == 0).all()
        # hemisferio 'home': producto con q_ref >= 0
        q_ref = B.rpy_to_quat(3.10176, -0.42961, -0.01136)
        assert (s[:, 3:7] @ q_ref >= 0).all()


def test_chosen_image_matches_stamp(built):
    for k in sorted(built["g"].group_keys()):
        e = built["g"][k]
        tr = M.Trajectory.from_dict(built["truth"][e.attrs["source_episode"]]["trajectory"])
        t, lost, st = np.asarray(e["timestamp"]), np.asarray(e["lost"]), np.asarray(e["image_stamp"])
        img = np.asarray(e["image"])
        for j in range(0, len(t), 7):
            fi = M.decode_frame_index(img[j])
            stamp_of_frame = tr.t0 + 0.25 + fi / 30.0
            assert abs(stamp_of_frame - st[j]) < 2e-3                       # sello de la imagen elegida
            if not lost[j]:
                assert abs(st[j] - t[j]) <= 0.02 + 1e-9


def test_done_contiguous_at_end(built):
    for k in sorted(built["g"].group_keys()):
        d = np.asarray(built["g"][k]["action"])[:, 8] > 0.5
        i0 = int(np.argmax(d))
        assert d.sum() >= 15 and d[i0:].all()


def test_bad_episodes_excluded_with_reason(built):
    ex = built["report"]["excluded"]
    assert len(ex) == len(BAD)
    assert len(built["g"]) == 7 - len(BAD)
    for kind, name in zip(BAD, [f"episode_{i:04d}" for i in range(7 - len(BAD), 7)]):
        reasons = [v for k, v in ex.items() if k.endswith(name)]
        assert reasons and any(EXPECT_REASON[kind] in r for r in reasons[0]), (kind, reasons)
    assert set(built["report"]["episodes"]) == set(built["g"].group_keys())
    assert all("flags" in e for e in built["report"]["episodes"].values())


def test_time_offset_recovered(built):
    a = Namespace(max_lag_s=0.25, smooth_s=0.05, method="farneback", size=128, crop_top_frac=0.12, min_lin_m_s=0.02,
                  min_ang_rad_s=0.1)
    errs = []
    for i in range(3):
        r = E.estimate_episode(built["raw"] / f"episode_{i:04d}.npz", a)
        assert r is not None and r["peak"] > 0.5
        errs.append(abs(r["offset_s"] - DELAY))
    assert max(errs) <= 0.01, errs


def test_schedule_excludes_and_is_balanced():
    ents = S.build_schedule(list(range(1, 10)), [-90, -45, 0, 45, 90, 180], 4, 0, S.parse_exclude(S.DEFAULT_EXCLUDE), [0, 3, 6])
    excl = S.parse_exclude(S.DEFAULT_EXCLUDE)
    assert len(excl) == 6
    combos = Counter((e.cell, S.norm_yaw(e.yaw_deg)) for e, _ in ents)
    assert not (set(combos) & excl)
    assert len(combos) == 9 * 6 - 6 and set(combos.values()) == {4}
    assert [e.index for e, _ in ents] == list(range(len(ents)))
    plat = Counter(p for _, p in ents)
    assert max(plat.values()) - min(plat.values()) <= 1
    for combo in combos:                                                   # por combinación: a lo más 2 de una plataforma en 4
        c = Counter(p for e, p in ents if (e.cell, S.norm_yaw(e.yaw_deg)) == combo)
        assert max(c.values()) - min(c.get(p, 0) for p in (0, 3, 6)) <= 2
    cells = Counter(e.cell for e, _ in ents)
    assert max(cells.values()) - min(cells.values()) <= 4 * 2             # celdas con exclusiones tienen menos, no más de 8
    no_ex = S.build_schedule(list(range(1, 10)), [-90, -45, 0, 45, 90, 180], 4, 0, set())
    assert len(no_ex) == 9 * 6 * 4


# ---------------------------------------------------------------------------------------------------------------------
# Programa v2 (make_freedrive_schedule.py) y atributos de tipo/altura del armador
# ---------------------------------------------------------------------------------------------------------------------
KINDS = {"A": 20, "B": 25, "C": 30, "D1": 18, "D2": 8}
CLASSES = {"baja": (5.0, 12.0), "media": (12.0, 20.0), "alta": (20.0, 30.0)}
CELLS, YAWS = list(range(1, 10)), [-90, -45, 0, 45, 90, 180]


def _feasible_fake(cell, yaw, h_cm):
    return not (cell in (7, 8, 9) and h_cm >= 20.0)              # lejos y alto: no llega


def _v2(seed=0, feasible=_feasible_fake, kinds=KINDS):
    return S.build_schedule_v2(CELLS, YAWS, kinds, [5, 10, 15, 20, 25], CLASSES, seed, feasible)


def test_schedule_v2_counts_blocks_and_order():
    rows, report = _v2()
    assert Counter(r["kind"] for r in rows) == Counter(KINDS)
    assert [r["index"] for r in rows] == list(range(len(rows)))
    # bloques contiguos y en el orden del operador: A; B por plataforma; C por clase
    order = [r["block"] for i, r in enumerate(rows) if i == 0 or r["block"] != rows[i - 1]["block"]]
    assert order == ["A", "B5", "B10", "B15", "B20", "B25", "C-baja", "C-media", "C-alta"]
    base = Counter(r["block"] for r in rows if r["kind"] in ("A", "B", "C"))
    assert base["A"] == 20 and all(base["B%d" % p] == 5 for p in (5, 10, 15, 20, 25)) and all(base[b] == 10 for b in ("C-baja", "C-media", "C-alta"))
    assert sum(b["D1"] for b in report["blocks"]) == 18 and sum(b["D2"] for b in report["blocks"]) == 8
    for i, r in enumerate(rows):
        if r["kind"] == "D1":
            prev = rows[i - 1]
            assert i > 0 and prev["block"] == r["block"] and prev["kind"] in ("A", "B", "C")        # justo después de A/B/C del bloque
            assert (prev["cell"], S.norm_yaw(prev["yaw_deg"])) != (r["cell"], S.norm_yaw(r["yaw_deg"]))
            assert r["start"] == "previous_end" and r["tool_motion"] == "before_start"
            assert r["height_class"] == prev["height_class"] and r["platform_cm"] == prev["platform_cm"]
        else:
            assert r["start"] == "home3_near"
        assert r["tool_motion"] == ({"D1": "before_start", "D2": "mid_approach"}.get(r["kind"], "none"))
    d2_blocks = {r["block"] for r in rows if r["kind"] == "D2"}
    assert len(d2_blocks) >= 4                                                                      # D2 repartidos
    assert all(r["platform_cm"] == float(r["block"][1:]) for r in rows if r["block"].startswith("B"))
    assert all(r["platform_cm"] is None for r in rows if not r["block"].startswith("B"))
    heights = {r["block"]: r["tool_height_cm"] for r in rows}
    assert heights["A"] == 0 and heights["B15"] == 15 and heights["C-media"] == 16 and heights["C-alta"] == 25
    assert rows == _v2()[0]                                                                         # misma semilla, mismo programa
    assert rows != _v2(seed=1)[0]


def test_schedule_v2_feasibility_drops_far_high_combinations():
    rows, report = _v2()
    for r in rows:
        feas_h = {"C-alta": 30.0, "C-media": 20.0, "C-baja": 12.0}.get(r["block"], r["tool_height_cm"])
        assert _feasible_fake(r["cell"], r["yaw_deg"], feas_h), r
    assert not any(r["cell"] in (7, 8, 9) for r in rows if r["block"] in ("B20", "B25", "C-media", "C-alta"))
    assert any(r["cell"] in (7, 8, 9) for r in rows if r["block"] in ("A", "B5", "C-baja"))
    d = report["heights"][25.0]
    assert d["feasible"] == 6 * 6 and d["total"] == 54 and (7, 0) in d["discarded"]
    with pytest.raises(ValueError):
        _v2(feasible=lambda c, y, h: False)


def test_schedule_v2_csv_roundtrip_and_no_overwrite(tmp_path):
    out = tmp_path / "s2.csv"
    rows, _ = _v2()
    S.save_v2(rows, out)
    sys.path.insert(0, str(ROOT / "visuomotor_bringup"))
    from visuomotor_bringup import freedrive_logic as fl
    back = fl.load_schedule(out)
    assert len(back) == len(rows) and [e["kind"] for e in back] == [r["kind"] for r in rows]
    assert [e["cell"] for e in back] == [r["cell"] for r in rows] and back[0]["description"] == rows[0]["description"]
    assert list(out.read_text().splitlines()[0].split(",")) == S.V2_COLUMNS
    assert S.main(["--kinds", "A:4,B:0,C:0", "--out", str(out)]) == 1                               # no sobrescribe


def test_schedule_v1_unchanged_and_matches_current_file(tmp_path):
    out = tmp_path / "v1.csv"
    assert S.main(["--out", str(out)]) == 0
    ref = ROOT / "experiments" / "collection_schedules" / "freedrive_schedule_v1.csv"
    if ref.exists():
        assert out.read_bytes() == ref.read_bytes()
    assert out.read_text().splitlines()[0] == "index,cell,yaw_deg,rep,description"


def test_schedule_v2_with_real_reach_model():
    paths = [ROOT / "datasets/vio_frames/201446_static_board/calib.json"]
    if not paths[0].exists():
        pytest.skip("falta la calibración de la cámara")
    feasible = S.make_reach_feasibility(str(ROOT / "visuomotor_bringup/config/realsense/v8_cells.yaml"), max_tilt_deg=0.0)
    assert feasible(5, 0, 0.0)                              # centro de la mesa, herramienta sobre la mesa
    assert not feasible(9, 0, 30.0)                         # lejos y a 30 cm de altura, sin inclinar: no llega
    assert feasible(5, 0, 0.0) and not feasible(7, 180, 0.0)


def test_builder_kind_and_tool_height_estimates():
    assert B.episode_kind({"schedule": {"kind": "d1"}}) == "D1"
    assert B.episode_kind({"schedule": {"cell": 1}}) == "A" and B.episode_kind({}) == "A"
    assert B.episode_kind({"schedule": {"platform_cm": 5.5}}) == "B"
    assert B.episode_kind({"schedule": {"platform_cm": 0.0}}) == "A"
    assert B.episode_schedule_height({"schedule": {"kind": "C", "height_class": "media", "tool_height_cm": 16.0}}, "C") == ("media", 16.0)
    assert B.episode_schedule_height({"schedule": {"platform_cm": 6.0}}, "B") == ("plataforma", 6.0)
    assert B.episode_day({"created_utc": "2026-12-05T10:00:00Z"}) == "2026-12-05"
    infos = {
        "e0": {"raw": "r", "day": "d1", "kind": "A", "final_z": 0.300},
        "e1": {"raw": "r", "day": "d1", "kind": "A", "final_z": 0.304},
        "e2": {"raw": "r", "day": "d1", "kind": "B", "final_z": 0.452},                 # +15 cm sobre la mesa
        "e3": {"raw": "r", "day": "d2", "kind": "B", "final_z": 0.452},                 # sin A ese día: la de todo el crudo
        "e4": {"raw": "otro", "day": "d1", "kind": "C", "final_z": 0.5},                # sin A en su crudo
    }
    est = B.estimate_tool_heights(infos)
    assert est["e2"]["tool_height_est_m"] == pytest.approx(0.15, abs=1e-9)
    assert est["e2"]["height_source"] == "freedrive_tcp_minus_tableA_day"
    assert est["e0"]["tool_height_est_m"] == pytest.approx(-0.002, abs=1e-9)
    assert est["e3"]["height_source"] == "freedrive_tcp_minus_tableA_dataset"
    assert est["e3"]["tool_height_est_m"] == pytest.approx(0.150, abs=1e-9)
    assert est["e4"]["height_source"] == "none" and np.isnan(est["e4"]["tool_height_est_m"])


def test_built_dataset_has_kind_height_and_start_attrs(built):
    for k in sorted(built["g"].group_keys()):
        at = dict(built["g"][k].attrs)
        assert at["episode_kind"] == "A" and at["height_class"] == "mesa" and at["tool_height_nominal_cm"] == 0.0
        assert at["start_kind"] == "unknown" and len(at["start_tcp_xyz_m"]) == 3
        assert at["height_source"] in ("freedrive_tcp_minus_tableA_day", "freedrive_tcp_minus_tableA_dataset")
        assert abs(at["tool_height_est_m"]) < 0.05
    summ = built["report"]["summary"]
    assert summ["by_episode_kind"]["A"] == len(built["g"]) and summ["by_height_class"] == {"mesa": len(built["g"])}
    assert "mesa" in summ["tool_height_est_m_by_class"]


def test_armador_excluye_episodios_con_marcador_de_descarte(tmp_path):
    (tmp_path / "discards.json").write_text(json.dumps({"episode_0001": {"reason": "a mano"}}))
    (tmp_path / "episode_0002.discard.json").write_text(json.dumps({"episode": "episode_0002", "reason": "deshecho"}))
    (tmp_path / "episode_0001.discard.json").write_text(json.dumps({"reason": "no pisa a discards.json"}))
    d = B.load_discards(tmp_path)
    assert set(d) == {"episode_0001", "episode_0002"}
    assert d["episode_0001"]["reason"] == "a mano" and d["episode_0002"].get("marker") is True
    assert B.list_raw_episodes(tmp_path) == []          # el marcador no se confunde con un episodio


def test_schedule_v2_d1_rotate_or_adjacent_x_cell():
    rows, _ = _v2()
    assert "tool_shift" in S.V2_COLUMNS
    d1 = [(i, r) for i, r in enumerate(rows) if r["kind"] == "D1"]
    assert d1 and {r["tool_shift"] for _, r in d1} == {"rotate", "shift_x"}
    for i, r in d1:
        prev = rows[i - 1]
        if r["tool_shift"] == "rotate":
            assert r["cell"] == prev["cell"] and S.norm_yaw(r["yaw_deg"]) != S.norm_yaw(prev["yaw_deg"])
        else:                                    # fila contigua, misma columna y misma orientación
            assert abs(r["cell"] - prev["cell"]) == 3 and S.norm_yaw(r["yaw_deg"]) == S.norm_yaw(prev["yaw_deg"])
        assert _feasible_fake(r["cell"], r["yaw_deg"], {"C-alta": 30.0, "C-media": 20.0, "C-baja": 12.0}.get(r["block"], r["tool_height_cm"]))
    assert all(r["tool_shift"] == "" for r in rows if r["kind"] != "D1")
    assert S.adjacent_x_cells(1) == [4] and S.adjacent_x_cells(5) == [2, 8] and S.adjacent_x_cells(9) == [6]


def test_voz_d1_nueva():
    import sys as _s
    from visuomotor_bringup import freedrive_logic as fl
    t = fl.entry_announcement({"index": 1, "cell": 5, "yaw_deg": 90.0, "kind": "D1"})
    assert t.startswith("Reaproximación: sin mover el brazo, desplace la herramienta un poco, entre cinco y quince centímetros, o gírela a")
    assert t.endswith("sin sacarla de la vista de la cámara. Espacio para empezar.")
