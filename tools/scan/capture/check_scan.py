#!/usr/bin/env python3
"""¿Quedó bien el escaneo? Revisa las pasadas de una herramienta ANTES de despegar la pieza de unión (unos segundos, sin GPU).

    python3 tools/scan/capture/check_scan.py datasets/scans/tijera_poda [--pasadas p1 p2]
    python3 tools/scan/capture/check_scan.py datasets/scans/rociador --una-cara        # parado siempre: sin segunda cara ni pieza
    python3 tools/scan/capture/check_scan.py datasets/scans/rociador --parcial <pasada> # la segunda cara solo agrega la base

Por pasada: tomas, cobertura, tomas donde se ve la pieza y cuánto varía su pose, escala de la profundidad y luz. Entre pasadas: que se puedan
unir. Termina con código 1 si hay que repetir algo.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from join_faces import marker_poses  # noqa: E402

MIN = dict(tomas=60, cobertura=0.80, pieza=10, dispersion_mm=1.0, residuo_mm=2.0, quemado=0.02)


def check_pass(d: Path, piece: bool, partial: bool):
    m, bad, warn = json.loads((d / "meta.json").read_text()), [], []
    n, cov, esc = m["tomas"], m["cobertura"], m["escala_profundidad"]
    if n < MIN["tomas"] and not partial:
        bad.append(f"pocas tomas ({n}; mínimo {MIN['tomas']})")
    if cov < MIN["cobertura"] and not partial:
        falta = [name for name, ring in zip(("vuelta baja", "vuelta en diagonal", "vuelta alta", "desde arriba"), m["cobertura_conteo"])
                 if np.mean([k >= 2 for k in ring]) < 0.75]                      # anillos: elevación 10-30, 30-50, 50-70 y 70-90 grados
        bad.append(f"cobertura {100 * cov:.0f} % (mínimo {100 * MIN['cobertura']:.0f}); falta: {', '.join(falta) or 'repartido'}")
    pz = marker_poses(d)
    seen = max(((k, v[1], v[2]) for k, v in pz.items()), key=lambda x: x[1], default=None)
    if not piece:
        pass
    elif seen is None or seen[1] < MIN["pieza"]:
        bad.append(f"la pieza de unión se ve en {0 if seen is None else seen[1]} tomas (mínimo {MIN['pieza']})")
    elif seen[2] > MIN["dispersion_mm"]:
        bad.append(f"la pose de la pieza varía {seen[2]:.2f} mm: ¿se movió o está arrugada?")
    fixed = d / "correccion" / "informe.json"
    if fixed.exists():
        f = json.loads(fixed.read_text())
        esc = f["escala_profundidad"]
        if f["usadas"] < 0.8 * n:
            bad.append(f"solo {f['usadas']} de {n} tomas con el tablero bien visto")
        if f["error_px_puntos_aparte"] > 0.8:
            warn.append(f"el tablero ajusta a {f['error_px_puntos_aparte']:.2f} px (normal: 0,3 a 0,5): ¿se movió la hoja?")
        for k, v in f["pieza"].items():
            if v["corrimiento_mm"] > 0.8 and piece:
                bad.append(f"la pieza {'AB'[int(k)]} se corrió {v['corrimiento_mm']:.1f} mm durante la pasada")
    elif (d / "calibracion.json").exists():
        warn.append("falta corregir las poses: run_capture.sh check lo hace solo")
    if not 0.95 < esc["factor"] < 1.05 or esc.get("residuo_mm", 0) > MIN["residuo_mm"]:
        warn.append(f"escala de la profundidad {esc['factor']:.4f}, residuo {esc.get('residuo_mm', float('nan')):.2f} mm")
    files = sorted((d / "color").glob("*.png"))
    burned = np.mean([(cv2.imread(str(f))[270:810, 480:1440].min(2) >= 250).mean() for f in files[:: max(1, len(files) // 8)]]) if files else 0
    if burned > MIN["quemado"]:
        warn.append(f"{100 * burned:.1f} % de la zona central quemada: baja la luz o aléjala")
    if not m.get("puntos_sujecion"):
        warn.append("sin punto de agarre marcado (tecla G) en esta pasada")
    line = f"tomas {n}, cobertura {100 * cov:.0f} %" + (f", pieza {'AB'[seen[0]]} en {seen[1]} tomas (varía {seen[2]:.2f} mm)" if seen else "")
    return m, line, bad, warn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tool_dir")
    ap.add_argument("--pasadas", nargs="*", default=None)
    ap.add_argument("--una-cara", action="store_true", help="no pide la segunda cara ni la pieza de unión")
    ap.add_argument("--parcial", nargs="*", default=[], help="pasadas que solo agregan una zona: no se les pide cobertura")
    a = ap.parse_args()
    dirs = [Path(p) for p in a.pasadas] if a.pasadas else sorted(p.parent for p in Path(a.tool_dir).glob("*/frames.json") if not (p.parent / "partida.json").exists())
    if not dirs:
        raise SystemExit(f"no hay pasadas en {a.tool_dir}")
    fail, grasp = False, False
    for d in dirs:
        m, line, bad, warn = check_pass(d, not a.una_cara, d.name in a.parcial)
        fail |= bool(bad)
        grasp |= bool(m.get("puntos_sujecion"))
        print(f"{'REPETIR' if bad else 'BIEN   '} {d.name}: {line}")
        for s in bad:
            print(f"        - {s}")
        for s in warn if not bad or len(warn) > 1 else ():
            print(f"        aviso: {s}")
    if len(dirs) < 2 and not a.una_cara:
        fail = True
        print("FALTA la segunda cara")
    if not grasp:
        print("aviso: ninguna pasada tiene el punto de agarre; se puede marcar después, sobre el modelo")
    print("VEREDICTO:", "REPETIR lo marcado, sin despegar la pieza" if fail else "LISTO: se puede despegar la pieza y pasar a la siguiente")
    raise SystemExit(int(fail))


if __name__ == "__main__":
    main()
