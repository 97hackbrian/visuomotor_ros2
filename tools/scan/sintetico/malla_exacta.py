"""Rehace ``gt_mesh.ply`` de una captura de ``ensayo_herramientas.py`` con la malla exacta sin caras internas (sin Isaac Sim).

    python3 tools/scan/sintetico/malla_exacta.py <rociador|recolector> <carpeta_de_la_captura>    # cara_a, cara_b, ...

Usa ``T_board_conjunto`` de cada ``conjunto_gt.json``. La versión anterior queda como ``gt_mesh_anterior.ply``.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from herramientas_simples import escribir_ply, herramienta, malla_exacta  # noqa: E402

nombre, carpeta = sys.argv[1], Path(sys.argv[2])
V, F = malla_exacta(herramienta(nombre)["partes"])
for d in sorted(p.parent for p in carpeta.glob("*/conjunto_gt.json")):
    Tb = np.array(json.loads((d / "conjunto_gt.json").read_text())["T_board_conjunto"])
    if (d / "gt_mesh.ply").exists() and not (d / "gt_mesh_anterior.ply").exists():
        (d / "gt_mesh.ply").rename(d / "gt_mesh_anterior.ply")
    escribir_ply(d / "gt_mesh.ply", V @ Tb[:3, :3].T + Tb[:3, 3], F)
    print(d, len(F), "triángulos")
