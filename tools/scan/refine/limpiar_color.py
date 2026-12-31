#!/usr/bin/env python3
"""En una pieza de un solo color, quita de la textura lo que no es de ese color: el fondo que se coló en las barras delgadas. Lo rellena con el color vecino.

    python3 tools/scan/refine/limpiar_color.py datasets/scans/recolector/refinado_v3 --herramienta recolector --respetar-mm 22

El color es el del ``contorno`` de la herramienta (tools/scan/capture/herramientas.yaml). ``--respetar-mm``: no toca nada a esa distancia del punto de sujeción o detrás de él, a lo
largo de la herramienta (ahí el recolector tiene tornillos de metal). Guarda la original como ``textura_sin_limpiar.png``.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy import ndimage as ND
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("carpeta", type=Path)
ap.add_argument("--herramienta", required=True)
ap.add_argument("--respetar-mm", type=float, default=0.0)
a = ap.parse_args()
col = yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text())[a.herramienta]["contorno"]
src, orig = a.carpeta / "textura.png", a.carpeta / "textura_sin_limpiar.png"
if not orig.exists():
    shutil.copy(src, orig)
tex = cv2.imread(str(orig))
n = tex.shape[0]
V, T, F = [], [], []
for line in open(a.carpeta / "visual.obj"):
    p = line.split()
    if p and p[0] == "v":
        V.append(p[1:4])
    elif p and p[0] == "vt":
        T.append(p[1:3])
    elif p and p[0] == "f":
        F.append([[int(q) for q in k.split("/")[:2]] for k in p[1:4]])
V, T, F = np.array(V, float), np.array(T, float), np.array(F) - 1
c = np.array(json.loads((a.carpeta / "refinado.json").read_text())["punto_de_sujecion"]["centro"])
centro = V[F[:, :, 0]].mean(1)
normal = np.cross(V[F[:, 1, 0]] - V[F[:, 0, 0]], V[F[:, 2, 0]] - V[F[:, 0, 0]])
normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
libre = 1000 * (centro[:, 0] - c[0]) <= a.respetar_mm                       # x de la herramienta: a lo largo
px = np.stack([T[F[:, :, 1]][..., 0] * n - 0.5, (1 - T[F[:, :, 1]][..., 1]) * n - 0.5], -1)
cara = np.zeros((n, n), np.int32)
for k, q in enumerate(np.round(px * 16).astype(np.int32)):
    cv2.fillConvexPoly(cara, q, k + 1, shift=4)
usada, k = cara > 0, np.maximum(cara - 1, 0)
hsv = cv2.cvtColor(tex, cv2.COLOR_BGR2HSV)
lo, hi = col["tono"]
color = (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi) & (hsv[..., 1] >= col["saturacion"])
piso = 0.72 * np.median(hsv[..., 2][usada & color])                        # el fondo negro mezclado con el plástico da un marrón del mismo tono, pero oscuro
bien = usada & color & (hsv[..., 2] >= piso)
bien &= cv2.erode((bien | ~usada).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
mal = usada & ~bien & ~libre[k]
# el color de cada cara sale de sus texeles buenos; si no tiene, de las caras buenas más cercanas en el espacio que miran hacia el mismo lado (en la textura, la vecina puede ser otra barra)
cuenta = np.bincount(k[bien], minlength=len(F)).astype(float)
suma = np.stack([np.bincount(k[bien], tex[..., b][bien].astype(float), len(F)) for b in range(3)], 1)
con = cuenta >= 4
X = np.c_[centro, 0.010 * normal]
d, j = cKDTree(X[con]).query(X, k=12)
w = cuenta[con][j] / np.maximum(d, 5e-4) ** 2
medio = ((suma[con] / cuenta[con][:, None])[j] * w[..., None]).sum(1) / w.sum(1)[:, None]
out = tex.astype(np.float32)
out[mal] = medio[k[mal]]
suave = cv2.GaussianBlur(out, (0, 0), 1.5)
out[mal] = suave[mal]
i = ND.distance_transform_edt(~usada, return_distances=False, return_indices=True)
out = np.where(usada[..., None], out, out[i[0], i[1]])                     # alrededor de cada parche, su propio color: al filtrar no se cuela otro
cv2.imwrite(str(src), np.clip(out, 0, 255).astype(np.uint8))
print(f"{a.carpeta}: {100 * mal.sum() / max(usada.sum(), 1):.1f} % de la textura no era de la herramienta y se rellenó ({100 * (1 - con.mean()):.1f} % de las caras, con el color de las vecinas)")
