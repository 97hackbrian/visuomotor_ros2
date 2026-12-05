#!/usr/bin/env python3
"""Informe por junta de una corrida de fd_joint_test.sh (CSV de fd_probe.py + JSON de marcas). Solo Python estándar.

Entradas:
  --csv    CSV de la sonda (columnas recv, stamp, mode, state, err, mt_brake, mt_able, x_mm.., roll, pitch, yaw, j1..j5;
           las juntas en radianes, ``recv`` = hora de la Jetson).
  --marks  JSON de marcas escrito por fd_joint_test.sh: {"segments": [{"name": "drift"|"J1".."J5", "t_start": s,
           "t_end": s}, ...]} con la hora de la Jetson (epoch, segundos).

Por tramo de junta (filas en modo 2 dentro de [t_start, t_end]):
  - rango de la junta pedida (grados) y de las otras (movimiento cruzado);
  - velocidad de la junta pedida (mediana, p90, máxima; grados/s) en ventanas de ``--window-s`` (0,05 s);
  - transiciones mover/quieto (histéresis: se mueve sobre ``--move-dps``, queda quieta bajo ``--still-dps``), un
    indicador de trabas (el movimiento entrecortado da muchas).
  Veredicto: LIBERADA (rango >= 5 grados), BLOQUEADA (< 1 grado), DUDOSO en medio, SIN DATOS si no hay modo 2.
Tramo "drift" (sin tocar el brazo): desplazamiento máx (mm) y giro máx (grados) respecto de la primera muestra, con el
criterio P3 (< 5 mm y < 1 grado en 10 s) evaluado sobre los primeros 10 s del tramo.
Además: errores y modos vistos en todo el CSV.
"""
import argparse
import bisect
import csv
import json
import math
import statistics
import sys

JOINT_COLS = ["j1", "j2", "j3", "j4", "j5"]
FREE_RANGE_DEG = 5.0
BLOCKED_RANGE_DEG = 1.0
DRIFT_MAX_MM = 5.0
DRIFT_MAX_DEG = 1.0
DRIFT_WINDOW_S = 10.0


def rpy_to_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def rot_angle_deg(ra, rb):
    """Ángulo (grados) de la rotación relativa ra^T rb."""
    tr = sum(ra[k][i] * rb[k][i] for i in range(3) for k in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0))))


def load_csv(path):
    """Lee el CSV de la sonda como lista de dicts con números (mode/err enteros)."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d = {k: float(v) for k, v in r.items()}
            d["mode"] = int(d["mode"])
            d["err"] = int(d["err"])
            rows.append(d)
    rows.sort(key=lambda d: d["recv"])
    return rows


def _percentile(vals, q):
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def window_speeds(t, a_deg, window_s):
    """Velocidad |da/dt| (grados/s) en ventanas contiguas de ``window_s`` (interpolación lineal entre muestras)."""
    if len(t) < 2:
        return []

    def interp(x):
        i = bisect.bisect_left(t, x)
        if i <= 0:
            return a_deg[0]
        if i >= len(t):
            return a_deg[-1]
        t0, t1 = t[i - 1], t[i]
        return a_deg[i - 1] if t1 == t0 else a_deg[i - 1] + (a_deg[i] - a_deg[i - 1]) * (x - t0) / (t1 - t0)

    out, x = [], t[0]
    while x + window_s <= t[-1] + 1e-9:
        out.append(abs(interp(x + window_s) - interp(x)) / window_s)
        x += window_s
    return out


def count_transitions(speeds, move_dps, still_dps):
    """Transiciones quieto<->moviendo con histéresis (entra sobre move_dps, sale bajo still_dps)."""
    moving, n = False, 0
    for v in speeds:
        if not moving and v > move_dps:
            moving = True
            n += 1
        elif moving and v < still_dps:
            moving = False
            n += 1
    return n


def verdict_for_range(rng_deg):
    if rng_deg >= FREE_RANGE_DEG:
        return "LIBERADA"
    if rng_deg < BLOCKED_RANGE_DEG:
        return "BLOQUEADA"
    return "DUDOSO"


def analyze_joint(rows, name, t0, t1, window_s, move_dps, still_dps):
    idx = int(name[1:]) - 1
    seg = [r for r in rows if t0 <= r["recv"] <= t1 and r["mode"] == 2]
    res = {"name": name, "t_start": t0, "t_end": t1, "samples_mode2": len(seg)}
    if len(seg) < 2:
        res.update(verdict="SIN DATOS", range_deg=None, cross_range_deg={}, speed_deg_s=None, transitions=None)
        return res
    ang = {c: [math.degrees(r[c]) for r in seg] for c in JOINT_COLS}
    rng = {c: max(v) - min(v) for c, v in ang.items()}
    t = [r["recv"] for r in seg]
    sp = window_speeds(t, ang[JOINT_COLS[idx]], window_s)
    res.update(
        range_deg=rng[JOINT_COLS[idx]],
        cross_range_deg={c.upper(): rng[c] for c in JOINT_COLS if c != JOINT_COLS[idx]},
        speed_deg_s={"median": statistics.median(sp) if sp else None, "p90": _percentile(sp, 0.9) if sp else None,
                     "max": max(sp) if sp else None, "window_s": window_s},
        transitions=count_transitions(sp, move_dps, still_dps),
        verdict=verdict_for_range(rng[JOINT_COLS[idx]]))
    return res


def analyze_drift(rows, t0, t1):
    seg = [r for r in rows if t0 <= r["recv"] <= t1 and r["mode"] == 2]
    res = {"name": "drift", "t_start": t0, "t_end": t1, "samples_mode2": len(seg)}
    if len(seg) < 2:
        res.update(verdict="SIN DATOS", max_mm=None, max_deg=None)
        return res
    p0 = [seg[0]["x_mm"], seg[0]["y_mm"], seg[0]["z_mm"]]
    r0 = rpy_to_matrix(seg[0]["roll"], seg[0]["pitch"], seg[0]["yaw"])

    def dev(sub):
        return (max(math.dist(p0, [r["x_mm"], r["y_mm"], r["z_mm"]]) for r in sub),
                max(rot_angle_deg(r0, rpy_to_matrix(r["roll"], r["pitch"], r["yaw"])) for r in sub))

    mm, deg = dev(seg)
    first = [r for r in seg if r["recv"] - seg[0]["recv"] <= DRIFT_WINDOW_S]
    mm10, deg10 = dev(first)
    ok = mm10 < DRIFT_MAX_MM and deg10 < DRIFT_MAX_DEG
    res.update(max_mm=mm, max_deg=deg, max_mm_10s=mm10, max_deg_10s=deg10, span_s=seg[-1]["recv"] - seg[0]["recv"],
               verdict="P3 APROBADA" if ok else "P3 NO APROBADA",
               criterion="< %.0f mm y < %.0f grado en %.0f s" % (DRIFT_MAX_MM, DRIFT_MAX_DEG, DRIFT_WINDOW_S))
    return res


def build_report(rows, marks, window_s=0.05, move_dps=2.0, still_dps=1.0):
    segments = []
    for s in marks["segments"]:
        if s["name"] == "drift":
            segments.append(analyze_drift(rows, s["t_start"], s["t_end"]))
        else:
            segments.append(analyze_joint(rows, s["name"], s["t_start"], s["t_end"], window_s, move_dps, still_dps))
    return {"samples": len(rows), "modes_seen": sorted({r["mode"] for r in rows}),
            "errors_seen": sorted({r["err"] for r in rows}), "segments": segments,
            "params": {"window_s": window_s, "move_dps": move_dps, "still_dps": still_dps}}


def _f(v, fmt="%.1f"):
    return "n/d" if v is None else fmt % v


def format_table(rep):
    lines = ["Muestras %d; modos vistos %s; errores vistos %s" % (rep["samples"], rep["modes_seen"], rep["errors_seen"])]
    d = [s for s in rep["segments"] if s["name"] == "drift"]
    for s in d:
        lines.append("Deriva sin tocar: máx %s mm / %s grados (primeros 10 s: %s mm / %s grados) -> %s"
                     % (_f(s.get("max_mm")), _f(s.get("max_deg"), "%.2f"), _f(s.get("max_mm_10s")),
                        _f(s.get("max_deg_10s"), "%.2f"), s["verdict"]))
    lines.append("%-5s %9s %8s %8s %8s %7s %-10s %s" % ("junta", "rango(gr)", "med°/s", "p90°/s", "max°/s", "trans",
                                                        "veredicto", "cruzado (gr)"))
    for s in rep["segments"]:
        if s["name"] == "drift":
            continue
        sp = s["speed_deg_s"] or {}
        cross = " ".join("%s=%.1f" % (k, v) for k, v in s["cross_range_deg"].items())
        lines.append("%-5s %9s %8s %8s %8s %7s %-10s %s" % (
            s["name"], _f(s["range_deg"]), _f(sp.get("median")), _f(sp.get("p90")), _f(sp.get("max")),
            "n/d" if s["transitions"] is None else s["transitions"], s["verdict"], cross))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--marks", required=True)
    ap.add_argument("--out", help="JSON del informe (nunca sobrescribe: si existe, falla)")
    ap.add_argument("--window-s", type=float, default=0.05)
    ap.add_argument("--move-dps", type=float, default=2.0, help="velocidad sobre la que se considera 'moviendo'")
    ap.add_argument("--still-dps", type=float, default=1.0, help="velocidad bajo la que vuelve a 'quieta'")
    a = ap.parse_args(argv)
    rows = load_csv(a.csv)
    with open(a.marks) as f:
        marks = json.load(f)
    rep = build_report(rows, marks, a.window_s, a.move_dps, a.still_dps)
    rep["csv"], rep["marks"] = a.csv, a.marks
    print(format_table(rep))
    if a.out:
        with open(a.out, "x") as f:
            json.dump(rep, f, indent=2)
        print("Informe: %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
