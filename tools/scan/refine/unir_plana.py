#!/usr/bin/env python3
"""Une las dos caras de una herramienta plana con una hoja larga (la hoz) por su contorno visto desde arriba y por el espesor de la hoja.

join_silhouettes.py usa la silueta de una parte de color parejo. En la hoz esa parte es el mango, que es redondo: su silueta no dice cuánto está girado sobre su eje, y a
20 cm la punta de la hoja quedaría en cualquier parte. Aquí el contorno completo da la posición y el giro en el plano, y la hoja, que mide lo mismo en todo su largo, da la
altura y las dos inclinaciones: la distancia entre sus dos caras tiene que ser constante. Parte de la pieza de unión.

    docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/scan/refine/unir_plana.py datasets/scans/hoz
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from caras import clean_map  # noqa: E402
from depth_color import AREA  # noqa: E402
from join_faces import marker_poses, piece_T  # noqa: E402


def signed(mask, cell):
    """Distancia (mm) al borde de la máscara, positiva adentro."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)) * cell * 1000, m


class Face:
    def __init__(self, M, cell, blade_max):
        self.M, self.cell = M, cell
        self.sd, m = signed(np.isfinite(M), cell)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        e = max(cs, key=len)[:, 0][:, ::-1]
        z = np.where(np.isfinite(M), M, 0)
        near = cv2.blur(z, (9, 9)) / np.maximum(cv2.blur(np.isfinite(M).astype(float), (9, 9)), 1e-6)                    # altura junto al borde
        self.edge = self.xyz(e[:, 0], e[:, 1], near[e[:, 0], e[:, 1]])
        i, j = np.nonzero(np.isfinite(M) & (-np.nan_to_num(M) < blade_max) & (self.sd > 1.2))
        self.blade = self.xyz(i, j, M[i, j])
        w = np.isfinite(M).astype(np.float32)
        self.smooth = np.where(w > 0, cv2.GaussianBlur(z.astype(np.float32), (0, 0), 1.5) / np.maximum(cv2.GaussianBlur(w, (0, 0), 1.5), 1e-6), np.nan)

    def xyz(self, i, j, z):
        return np.c_[AREA[0][0] + (i + 0.5) * self.cell, AREA[0][1] + (j + 0.5) * self.cell, z]

    def at(self, img, P, cval):
        return map_coordinates(img, [(P[:, 0] - AREA[0][0]) / self.cell - 0.5, (P[:, 1] - AREA[0][1]) / self.cell - 0.5], order=1, cval=cval)


def solve(A, B, T0, gap, rng, half=None):
    c = B.blade.mean(0) @ T0[:3, :3].T + T0[:3, 3]

    def pick(P, n):
        if half is not None:                                                 # mitades por tramos de 15 mm, no punto por punto
            P = P[(np.floor(P[:, 0] / 0.015) + np.floor(P[:, 1] / 0.015)).astype(int) % 2 == half]
        return P[rng.permutation(len(P))[:n]]
    eB, eA, bB = pick(B.edge, 1500), pick(A.edge, 1500), pick(B.blade, 4000)

    def pose(x):
        D = np.eye(4)
        D[:3, :3] = cv2.Rodrigues(np.asarray(x[:3], float))[0]
        D[:3, 3] = x[3:] / 1000 + c - D[:3, :3] @ c
        return D @ T0

    def res(x):
        T = pose(x)
        Ti = np.linalg.inv(T)
        e1 = A.at(A.sd, eB @ T[:3, :3].T + T[:3, 3], -8.0).clip(-8, 8) / 0.6
        e2 = B.at(B.sd, eA @ Ti[:3, :3].T + Ti[:3, 3], -8.0).clip(-8, 8) / 0.6
        Q = bB @ T[:3, :3].T + T[:3, 3]
        t = 1000 * (Q[:, 2] - A.at(A.smooth, Q, np.nan)) - gap
        return np.r_[e1, e2, np.where(np.isfinite(t), t, 3.0).clip(-12, 12) / 0.5]
    x = least_squares(res, np.zeros(6), loss="soft_l1", x_scale=[0.01, 0.01, 0.01, 1, 1, 1], diff_step=1e-3).x
    r = res(x)
    k = len(eB) + len(eA)
    return pose(x), 0.6 * np.abs(r[:k]), 0.5 * r[k:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tool", type=Path)
    ap.add_argument("--espesor-pieza-mm", type=float, default=4.0)
    ap.add_argument("--alto-hoja-m", type=float, default=0.030, help="más arriba de esto ya no es hoja, sino mango")
    a = ap.parse_args()
    t, conf = time.time(), yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text())[a.tool.name]
    ds = sorted(p.parent.parent for p in a.tool.glob("*/correccion/informe.json"))
    assert len(ds) == 2, "una pasada por cara"
    with ThreadPoolExecutor(2) as ex:
        M = [m for m, _ in ex.map(lambda d: clean_map(d, 0.0006, conf.get("tacos")), ds)]
    A, B = [Face(m, 0.0006, a.alto_hoja_m) for m in M]
    mk = [marker_poses(d) for d in ds]
    ia, ib = [max(m, key=lambda k: m[k][1]) for m in mk]
    T0 = mk[0][ia][0] @ piece_T(ia, ib, a.espesor_pieza_mm / 1000, 0) @ np.linalg.inv(mk[1][ib][0])
    gap = conf["hoja_mm"][-1] - 2 * conf.get("hundido_mm", (0, 0))[1]        # lo que mide la cámara entre las dos caras: el espesor menos lo que las hunde
    rng = np.random.default_rng(0)
    T, e, h = solve(A, B, T0, gap, rng)
    T, e, h = solve(A, B, T, gap, rng)
    tips = np.vstack([A.edge[A.edge[:, k].argsort()[[0, -1]]] for k in (0, 1)])
    move = lambda X, Y: 1000 * np.linalg.norm((np.c_[tips, np.ones(4)] @ (np.linalg.inv(X) - np.linalg.inv(Y)).T)[:, :3], axis=1).max()
    halves = [solve(A, B, T, gap, rng, half=k)[0] for k in (0, 1)]
    err = move(*halves) / 2
    print(f"contorno: mediana {np.median(e):.2f} mm, p90 {np.percentile(e, 90):.2f} | espesor de la hoja: {gap + np.median(h):+.2f} mm medido (se espera {gap:+.1f}), dispersión {1.48 * np.median(np.abs(h - np.median(h))):.2f}"
          f" | cambio respecto de la pieza de unión {move(T, T0):.1f} mm en las puntas | entre mitades {2 * err:.2f} mm | {time.time() - t:.0f} s", flush=True)
    (a.tool / "union.json").write_text(json.dumps({"metodo": "herramienta plana: contorno y espesor de la hoja (unir_plana.py)", "T": {ds[0].name: np.eye(4).tolist(), ds[1].name: T.tolist()},
                                                   "caras": [[ds[0].name], [ds[1].name]], "error_mm": round(err, 2), "contorno_mm": round(float(np.median(e)), 2),
                                                   "cambio_respecto_de_la_pieza_mm": round(move(T, T0), 1)}, indent=1, ensure_ascii=False))
    print("escrito", a.tool / "union.json")


if __name__ == "__main__":
    main()
