#!/usr/bin/env python3
"""¿Conviene subir el umbral de cierre de la garra del 10 % al 50 %? Se pasan por el binarizador del puente las órdenes que una política real dio en lazo cerrado.

    docker exec -u 1000 -w /ros visuomotor_ros2 python3 experiments/celda_xarm5/2026-12-31_umbral_garra/comparar_umbral.py
Datos: 20 corridas de ``train_500_dataV7_fixed`` en la simulación anterior (``experiments/rl_sim_v2/diagnostics/2026-12-17``), la única Diffusion Policy del proyecto que
aprendió a cerrar la garra. ``agrip`` es la orden cruda (0 abierto, -0,01 cerrado) y ``d_state_obj`` la distancia de la garra al objeto.
"""
import csv
import glob
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "visuomotor_bringup/visuomotor_bringup"))
from xarm5_interface import GripperBinarizer  # noqa: E402

CASOS = [(-0.001, 0.0005), (-0.003, 0.001), (-0.005, 0.002), (-0.005, 0.004), (-0.005, 0.0045), (-0.007, 0.002)]      # el primero es el de hoy
out = []
for f in sorted(glob.glob(str(REPO / "experiments/rl_sim_v2/diagnostics/2026-12-17/**/rollout.csv"), recursive=True)):
    rows = list(csv.DictReader(open(f)))
    g, d = np.array([float(r["agrip"]) for r in rows]), np.array([float(r["d_state_obj"] or "nan") for r in rows])
    for th, hy in CASOS:                                                     # cierra con g <= th; reabre con g > th + hy
        b = GripperBinarizer(th, hy)
        c = np.array([b.update(v) for v in g])
        edge = np.flatnonzero(np.diff(np.r_[False, c].astype(int)) == 1)
        duda = c & (g > -0.005)                                              # cerrada con una orden de menos de la mitad
        sin_firme = c & (np.minimum.accumulate(g) > -0.005)                  # cerrada sin que nunca hubiera una orden firme (50 % o más)
        out.append({"corrida": "/".join(Path(f).parts[-3:-1]), "final": rows[-1]["outcome"], "umbral": th, "histeresis": hy, "pasos": len(g), "cierres": len(edge),
                    "primer_cierre": int(edge[0]) if len(edge) else "", "distancia_mm": round(1000 * float(d[edge[0]]), 1) if len(edge) else "",
                    "pasos_cerrada_dudando": int(duda.sum()), "pasos_cerrada_sin_orden_firme": int(sin_firme.sum())})
with open(Path(__file__).with_name("resultado.csv"), "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print("cierra | reabre | corridas que cierran | cierres (corridas logradas / todas) | pasos cerrada dudando | cerrada sin una orden firme | demora máxima del primer cierre, pasos (logradas / todas)")
base = {r["corrida"]: r for r in out if (r["umbral"], r["histeresis"]) == CASOS[0]}
for th, hy in CASOS:
    R = [r for r in out if (r["umbral"], r["histeresis"]) == (th, hy)]
    ok = [r for r in R if r["final"] == "success"]
    late = lambda Q: max((r["primer_cierre"] - base[r["corrida"]]["primer_cierre"] for r in Q if r["primer_cierre"] != "" and base[r["corrida"]]["primer_cierre"] != ""), default=0)
    print(f"{100 * th / -0.01:4.0f} % | {100 * (th + hy) / -0.01:4.0f} % | {sum(r['cierres'] > 0 for r in R):2d} de {len(R)} | {sum(r['cierres'] for r in ok):3d} / {sum(r['cierres'] for r in R):3d} |"
          f" {sum(r['pasos_cerrada_dudando'] for r in R):5d} | {sum(r['pasos_cerrada_sin_orden_firme'] for r in R):5d} | {late(ok)} / {late(R)}")
