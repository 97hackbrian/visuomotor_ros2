#!/usr/bin/env python3
"""Prueba sintética: copia las pasadas de una herramienta con el tinte de la cámara inyectado en las fotos.

    python3 tools/scan/refine/inject_tint.py <herramienta> <herramienta_con_tinte> [--coef camara_real.json]

Sin ``--coef`` usa un tinte provisional parecido al medido: centro cian (R/G 0,85) y bordes rosados. Con ``--coef``, el
archivo trae la ganancia por canal en la base de ``color_cal`` (filas R, G, B), y se aplica normalizada a su valor medio.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from color_cal import base, uv_of  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--coef", default="")
ap.add_argument("--rojo", type=float, default=0.955, help="tinte fijo del rojo sobre la ganancia (R/G del mantel)")
a = ap.parse_args()
src, dst = Path(a.src), Path(a.dst)
dst.mkdir(parents=True, exist_ok=False)
for d in sorted(p.parent for p in src.glob("*/frames.json")):
    o = dst / d.name
    shutil.copytree(d, o, ignore=shutil.ignore_patterns("color"))
    m = json.loads((d / "meta.json").read_text())
    k = m["intrinsecos_color"]
    xs, ys = np.meshgrid((np.arange(k["w"]) - k["cx"]) / k["fx"], (np.arange(k["h"]) - k["cy"]) / k["fy"])
    u, v = uv_of(xs, ys)
    if a.coef:
        J = json.loads(Path(a.coef).read_text())
        C = np.array(J.get("ganancia_coef_rgb", J.get("coef_rgb")))
        g = base(np.clip(u, -0.8, 0.8), np.clip(v, -0.6, 0.6)) @ C.T     # válido solo en la imagen de 640 x 480: sin extrapolar
        g[..., 0] *= a.rojo
    else:
        r2 = u * u + v * v
        g = np.stack([0.85 + 0.35 * r2, 1.0 - 0.05 * r2, 0.95 + 0.25 * r2], -1)
    (o / "color").mkdir()
    for f in sorted((d / "color").glob("*.png")):
        c = cv2.imread(str(f)).astype(np.float32)
        c = np.clip(c * g[..., ::-1] + 0.5, 0, 255).astype(np.uint8)
        cv2.imwrite(str(o / "color" / f.name), c)
    m["nota"] = (m.get("nota", "") + f" tinte inyectado ({a.coef or 'provisional'})").strip()
    (o / "meta.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    print(o, "R/G centro", round(float(g[k["h"] // 2, k["w"] // 2, 0] / g[k["h"] // 2, k["w"] // 2, 1]), 3), "esquina",
          round(float(g[0, 0, 0] / g[0, 0, 1]), 3))
