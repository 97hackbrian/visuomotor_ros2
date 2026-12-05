"""Pruebas del análisis por junta de Free-Drive (tools/xarm5/freedrive/fd_joint_report.py) con un CSV sintético.

Ejecutar:  python3 -m pytest tests/test_fd_joint_report.py -q
"""

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/xarm5/freedrive"))

import fd_joint_report as fr  # noqa: E402

HEADER = ["recv", "stamp", "mode", "state", "err", "mt_brake", "mt_able", "x_mm", "y_mm", "z_mm", "roll", "pitch",
          "yaw", "j1", "j2", "j3", "j4", "j5"]
T0 = 1000.0
# Línea de tiempo (hora Jetson): deriva 0-15 s; J1 17-32 (oscila 20 grados); J2 34-49 (quieta, 0.3 grados);
# J3 51-66 (4 grados); J4 68-83 (J4 de 30 grados con 2 ráfagas y J5 se mueve 2 grados: cruzado)
DRIFT_MM = 1.2


def _angles(t):
    j = [0.0] * 5
    if 17 <= t <= 32:
        j[0] = 10 * math.sin(2 * math.pi * (t - 17) / 15)             # +-10 grados -> rango ~20
    if 34 <= t <= 49:
        j[1] = 0.3 * (t - 34) / 15
    if 51 <= t <= 66:
        j[2] = 4.0 * (t - 51) / 15
    if t >= 68:
        k = min(t, 83) - 68
        j[3] = 30 * (1 if 3 <= k <= 5 else 0) + 30 * (1 if 9 <= k <= 11 else 0) * 0.5   # dos ráfagas
        j[4] = 2.0 * k / 15
    return [math.radians(v) for v in j]


def _write_csv(path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        n = int(90 * 100)
        for i in range(n):
            t = i / 100.0
            drift = DRIFT_MM * min(t, 15) / 15 if t <= 15 else DRIFT_MM
            w.writerow([T0 + t, t, 2, 0, 0, 31, 31, 150 + drift, 0, 750, 3.1, -0.4, 0.0] + _angles(t))


def _marks():
    segs = [{"name": "drift", "t_start": T0 + 0, "t_end": T0 + 15}]
    for name, a in (("J1", 17), ("J2", 34), ("J3", 51), ("J4", 68)):
        segs.append({"name": name, "t_start": T0 + a, "t_end": T0 + a + 15})
    return {"segments": segs}


def test_report_by_joint(tmp_path):
    p = tmp_path / "probe.csv"
    _write_csv(p)
    rows = fr.load_csv(p)
    rep = fr.build_report(rows, _marks())
    seg = {s["name"]: s for s in rep["segments"]}
    assert rep["errors_seen"] == [0] and rep["modes_seen"] == [2]
    # J1: rango ~20 grados, LIBERADA, sin movimiento cruzado
    assert abs(seg["J1"]["range_deg"] - 20.0) < 0.5 and seg["J1"]["verdict"] == "LIBERADA"
    assert max(seg["J1"]["cross_range_deg"].values()) < 1e-6
    assert seg["J1"]["speed_deg_s"]["max"] >= seg["J1"]["speed_deg_s"]["p90"] >= seg["J1"]["speed_deg_s"]["median"] > 0
    # J2: 0.3 grados -> BLOQUEADA; J3: 4 grados -> DUDOSO
    assert seg["J2"]["verdict"] == "BLOQUEADA" and abs(seg["J2"]["range_deg"] - 0.3) < 0.02
    assert seg["J3"]["verdict"] == "DUDOSO" and abs(seg["J3"]["range_deg"] - 4.0) < 0.1
    # J4: 30 grados en ráfagas -> LIBERADA, transiciones >= 2 (dos ráfagas = 4 cambios), J5 cruzado ~2 grados
    assert seg["J4"]["verdict"] == "LIBERADA" and abs(seg["J4"]["range_deg"] - 30.0) < 0.5
    assert seg["J4"]["transitions"] >= 4
    assert abs(seg["J4"]["cross_range_deg"]["J5"] - 2.0) < 0.2
    # Deriva conocida: 1.2 mm en x, sin giro -> P3 aprobada
    d = seg["drift"]
    assert abs(d["max_mm"] - DRIFT_MM) < 1e-3 and d["max_deg"] < 1e-6 and d["verdict"] == "P3 APROBADA"
    assert "J1" in fr.format_table(rep)


def test_drift_fails_and_no_data(tmp_path):
    rows = [{"recv": T0 + i * 0.01, "mode": 2, "err": 0, "x_mm": 150 + i * 0.02, "y_mm": 0.0, "z_mm": 750.0,
             "roll": 3.1, "pitch": -0.4, "yaw": 0.0, **{c: 0.0 for c in fr.JOINT_COLS}} for i in range(1000)]
    d = fr.analyze_drift(rows, T0, T0 + 10)   # 20 mm en 10 s
    assert d["verdict"] == "P3 NO APROBADA" and d["max_mm"] > 5
    j = fr.analyze_joint(rows, "J2", T0 + 100, T0 + 110, 0.05, 2.0, 1.0)   # sin filas
    assert j["verdict"] == "SIN DATOS"


def test_cli_writes_json_without_overwrite(tmp_path):
    p, m, o = tmp_path / "p.csv", tmp_path / "m.json", tmp_path / "r.json"
    _write_csv(p)
    m.write_text(json.dumps(_marks()))
    assert fr.main(["--csv", str(p), "--marks", str(m), "--out", str(o)]) == 0
    assert json.loads(o.read_text())["segments"][1]["verdict"] == "LIBERADA"
    try:
        fr.main(["--csv", str(p), "--marks", str(m), "--out", str(o)])
        assert False, "debía negarse a sobrescribir"
    except FileExistsError:
        pass
