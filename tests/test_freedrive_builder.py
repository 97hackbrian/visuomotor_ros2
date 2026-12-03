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
