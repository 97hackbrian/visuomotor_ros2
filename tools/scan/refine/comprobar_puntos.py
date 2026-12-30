#!/usr/bin/env python3
"""¿La superficie del modelo está donde debe? Comprobación con las fotos solas, sin la cámara de profundidad.

Busca los mismos detalles (SIFT) en fotos vecinas, los ubica en 3D con las poses del tablero y mide a qué distancia quedan de la superficie del modelo. Positivo: el
detalle está afuera, o sea que la profundidad hundió la superficie; negativo: la infló. Se separa por material (color), porque el error de la D435i depende de él.

    docker run --rm -u 1000:1000 -e OMP_NUM_THREADS=4 -v "$PWD":/ros -w /ros visuomotor_scan_capture:v1 python3 -B tools/scan/refine/comprobar_puntos.py datasets/scans/rociador
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from vista_previa import Model  # noqa: E402

CLASES = {"rojo": lambda h, s, v: ((h < 8) | (h > 168)) & (s > 120) & (v > 45), "naranja": lambda h, s, v: (h >= 8) & (h < 28) & (s > 130) & (v > 60),
          "verde": lambda h, s, v: (h > 45) & (h < 90) & (s > 100) & (v > 40), "negro": lambda h, s, v: v < 60, "claro o metal": lambda h, s, v: (s < 90) & (v >= 60)}


def photos(d, T, n):
    """Fotos de una pasada sin distorsión: (pose modelo -> cámara, gris, HSV con el papel neutro, K)."""
    c = d / "correccion"
    lens, paper = json.loads((c / "lente.json").read_text()), np.array(json.loads((d / "meta.json").read_text())["camara"].get("papel_bgr", [189, 168, 189]), float)
    K = np.array(lens["K_fabrica"])
    remap = cv2.initUndistortRectifyMap(np.array(lens["K"]), np.array(lens["D"]), None, K, (lens["w"], lens["h"]), cv2.CV_32FC1)
    fr = [f for f in json.loads((c / "frames.json").read_text()) if f["error_px"] < 0.7 and f["avance_mm"] < 0.4]

    def one(f):
        im = cv2.remap(cv2.imread(str(d / "color" / f"{f['i']:05d}.png")), *remap, cv2.INTER_LINEAR)
        return np.linalg.inv(T @ np.array(f["T_board_cam"])), cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.cvtColor(np.clip(im * (200 / paper), 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV), K
    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(one, [fr[i] for i in np.unique(np.linspace(0, len(fr) - 1, min(n, len(fr))).astype(int))]))


def points(ph, M, center, amin=5.0, amax=16.0, px=1.0):
    """Detalles ubicados en 3D por pares de fotos vecinas. -> (puntos, HSV)."""
    cv2.setNumThreads(1)
    clahe = cv2.createCLAHE(3.0, (8, 8))

    def feat(p):
        T, g, _, K = p
        z = M.depth(T, K, g.shape[1], g.shape[0], 0.5)
        m = cv2.resize(cv2.erode(np.isfinite(z).astype(np.uint8), np.ones((3, 3), np.uint8)), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        k, d = cv2.SIFT_create(2500, contrastThreshold=0.012, edgeThreshold=14).detectAndCompute(clahe.apply(g), m)
        return np.array([x.pt for x in k], np.float64).reshape(-1, 2), d
    with ThreadPoolExecutor(6) as ex:
        F = list(ex.map(feat, ph))
    eyes = np.array([-(T[:3, :3].T @ T[:3, 3]) for T, *_ in ph]) - center
    eyes /= np.linalg.norm(eyes, axis=1)[:, None]
    ang = np.degrees(np.arccos(np.clip(eyes @ eyes.T, -1, 1)))
    pairs = [(i, j) for i in range(len(ph)) for j in np.argsort(ang[i]) if j > i and amin < ang[i, j] < amax]

    def match(ij):
        i, j = ij
        (a, da), (b, db) = F[i], F[j]
        if da is None or db is None or len(a) < 8 or len(b) < 8:
            return None
        mm = [m for m, n in (x for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2) if m.distance < 0.75 * n.distance]
        if not mm:
            return None
        p, q, K = a[[m.queryIdx for m in mm]], b[[m.trainIdx for m in mm]], ph[i][3]
        P1, P2 = K @ ph[i][0][:3], K @ ph[j][0][:3]
        X = cv2.triangulatePoints(P1, P2, p.T, q.T)
        X = (X[:3] / X[3]).T
        err = 0
        for P, u in ((P1, p), (P2, q)):
            y = X @ P[:, :3].T + P[:, 3]
            err = np.maximum(err, np.linalg.norm(y[:, :2] / y[:, 2:] - u, axis=1))
        k = err < px
        uv = np.round(p[k]).astype(int)
        return X[k], ph[i][2][uv[:, 1].clip(0, ph[i][2].shape[0] - 1), uv[:, 0].clip(0, ph[i][2].shape[1] - 1)]
    with ThreadPoolExecutor(6) as ex:
        R = [r for r in ex.map(match, pairs) if r is not None and len(r[0])]
    return np.concatenate([r[0] for r in R]), np.concatenate([r[1] for r in R]), len(pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tool", type=Path)
    ap.add_argument("--malla", type=Path, help="por defecto, <tool>/malla_caras.ply")
    ap.add_argument("--fotos", type=int, default=90, help="por pasada")
    a = ap.parse_args()
    t = time.time()
    M = Model(a.malla or a.tool / "malla_caras.ply", 5)
    c = (M.P.max(0) + M.P.min(0)) / 2
    P, C, out = [], [], {}
    for n, T in json.loads((a.tool / "union.json").read_text())["T"].items():
        x, h, k = points(photos(a.tool / n, np.array(T), a.fotos), M, c)
        print(f"{n}: {len(x)} detalles en {k} pares de fotos | {time.time() - t:.0f} s", flush=True)
        P.append(x)
        C.append(h)
    P, C = np.concatenate(P), np.concatenate(C).astype(int)
    q = o3d.core.Tensor(P.astype(np.float32))
    r = M.scene.compute_closest_points(q)
    near, f, w = r["points"].numpy(), M.F[r["primitive_ids"].numpy()], r["primitive_uvs"].numpy()
    N = M.N[f[:, 0]] * (1 - w.sum(1))[:, None] + M.N[f[:, 1]] * w[:, :1] + M.N[f[:, 2]] * w[:, 1:]
    N /= np.linalg.norm(N, axis=1)[:, None]
    s = 1000 * np.linalg.norm(P - near, axis=1) * np.sign(((P - near) * N).sum(1))
    k = np.abs(s) < 12
    tilt = np.abs(N[:, 2])
    for name, fn in CLASES.items():
        m = k & fn(C[:, 0], C[:, 1], C[:, 2])
        if m.sum() < 40:
            continue
        parts = {"todo": m, "caras horizontales": m & (tilt > 0.8), "costados": m & (tilt < 0.4)}
        out[name] = {p: {"n": int(x.sum()), "mediana_mm": round(float(np.median(s[x])), 2), "cuartiles_mm": np.percentile(s[x], [25, 75]).round(1).tolist()} for p, x in parts.items() if x.sum() >= 40}
        print(f"  {name}: " + "; ".join(f"{p} {v['mediana_mm']:+.2f} mm ({v['n']} detalles, mitad central {v['cuartiles_mm'][0]:+.1f} a {v['cuartiles_mm'][1]:+.1f})" for p, v in out[name].items()), flush=True)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
