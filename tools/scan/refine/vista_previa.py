#!/usr/bin/env python3
"""Imágenes de una herramienta recién reconstruida, para verla antes del refinado: dos caras y dos diagonales, en color y solo la forma.

El color de cada punto de la superficie sale de las cuatro fotos que lo ven más de frente y de cerca; si otra parte de la malla lo tapa en una foto, esa foto no
cuenta. En una herramienta de un solo color (``contorno.huecos``) solo se usan píxeles de ese color, para que no se cuele el fondo por los huecos. Lo que ninguna
foto ve toma el color del punto visto más cercano.

    docker run --rm -u 1000:1000 -e OMP_NUM_THREADS=8 -v "$PWD":/ros -w /ros visuomotor_scan_capture:v1 python3 -B tools/scan/refine/vista_previa.py datasets/scans/recolector
    … vista_previa.py datasets/scans/recolector --refinado datasets/scans/recolector/refinado        # el modelo final, con su textura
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
import yaml
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "capture")]
from depth_color import color_mask  # noqa: E402

W, H, F_PX = 1100, 800, 1660.0                                              # cada vista


def load(d, T, n, col):
    """``n`` fotos de una pasada: (pose herramienta -> cámara, foto sin distorsión y con el papel neutro, matriz de la cámara, píxeles válidos)."""
    c = d / "correccion"
    lens, paper = json.loads((c / "lente.json").read_text()), np.array(json.loads((d / "meta.json").read_text())["camara"].get("papel_bgr", [189, 168, 189]), float)
    K = np.array(lens["K_fabrica"])
    remap = cv2.initUndistortRectifyMap(np.array(lens["K"]), np.array(lens["D"]), None, K, (lens["w"], lens["h"]), cv2.CV_32FC1)
    fr = [f for f in json.loads((c / "frames.json").read_text()) if f["error_px"] < 1.0 and f["avance_mm"] < 0.8]

    def one(f):
        im = cv2.remap(cv2.imread(str(d / "color" / f"{f['i']:05d}.png")), *remap, cv2.INTER_LINEAR)
        ok = cv2.erode(color_mask(im, paper, col), np.ones((3, 3), np.uint8)) if col.get("huecos") else np.ones(im.shape[:2], np.uint8)
        return np.linalg.inv(T @ np.array(f["T_board_cam"])), np.clip(im * (200 / paper), 0, 255).astype(np.uint8), K, ok
    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(one, [fr[i] for i in np.unique(np.linspace(0, len(fr) - 1, min(n, len(fr))).astype(int))]))


def rays(eye, R, w, h, f, cx, cy):
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u)], -1) @ R.T
    return np.concatenate([np.broadcast_to(eye, d.shape), d], -1).astype(np.float32)


class Model:
    def __init__(self, path, smooth, texture=None):
        m = o3d.io.read_triangle_mesh(str(path))
        self.tex, self.uv = None, None
        if texture:                                                          # modelo final: ya limpio y en el marco de la herramienta (z hacia arriba)
            self.tex, self.uv = cv2.imread(str(texture)), np.asarray(m.triangle_uvs).reshape(-1, 3, 2)
            m.compute_vertex_normals()
            self.finish(m)
            return
        c, n, _ = m.cluster_connected_triangles()
        c, n = np.asarray(c), np.asarray(n)
        m.remove_triangles_by_mask(n[c] < 0.3 * n.max())
        m.remove_unreferenced_vertices()
        m = m.filter_smooth_taubin(smooth)
        m.compute_vertex_normals()
        self.finish(m)

    def finish(self, m):
        self.mesh, self.P, self.N, self.F = m, np.asarray(m.vertices), np.asarray(m.vertex_normals), np.asarray(m.triangles)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))

    def cast(self, r):
        return self.scene.cast_rays(o3d.core.Tensor(r))

    def depth(self, T, K, w, h, s=0.5):
        """Profundidad del modelo visto desde una foto, a escala ``s``."""
        E = np.linalg.inv(T)
        return self.cast(rays(E[:3, 3], E[:3, :3], int(w * s), int(h * s), K[0, 0] * s, (K[0, 2] + 0.5) * s, (K[1, 2] + 0.5) * s))["t_hit"].numpy()

    def shot(self, photos, eye, target, up):
        fw = (target - eye) / np.linalg.norm(target - eye)
        x = np.cross(fw, up)
        x /= np.linalg.norm(x)
        r = rays(eye, np.stack([x, np.cross(fw, x), fw], 1), W, H, F_PX, W / 2, H / 2)
        a = self.cast(r)
        t = a["t_hit"].numpy()
        hit = np.isfinite(t)
        X, f, b = eye + r[hit][:, 3:] * t[hit][:, None], self.F[a["primitive_ids"].numpy()[hit]], a["primitive_uvs"].numpy()[hit]
        n = self.N[f[:, 0]] * (1 - b.sum(1))[:, None] + self.N[f[:, 1]] * b[:, :1] + self.N[f[:, 2]] * b[:, 1:]
        n /= np.linalg.norm(n, axis=1)[:, None]
        n *= np.where((n * r[hit][:, 3:]).sum(1) > 0, -1, 1)[:, None]
        shade = 0.55 + 0.45 * np.abs((n * r[hit][:, 3:]).sum(1)) / np.linalg.norm(r[hit][:, 3:], axis=1)
        color, form = np.full((H, W, 3), 246.0), np.full((H, W, 3), 246.0)
        form[hit] = np.array([205, 190, 170]) * shade[:, None]
        if self.tex is not None:
            q = self.uv[a["primitive_ids"].numpy()[hit]]
            q = q[:, 0] * (1 - b.sum(1))[:, None] + q[:, 1] * b[:, :1] + q[:, 2] * b[:, 1:]
            s = self.tex.shape[0]
            color[hit] = self.tex[np.clip((s - 1 - q[:, 1] * s + 0.5).astype(int), 0, s - 1), np.clip((q[:, 0] * s).astype(int), 0, s - 1)] * (0.6 + 0.4 * shade[:, None])
            return color, form, 0.0
        cols, ws = np.zeros((len(X), 4, 3)), np.zeros((len(X), 4))
        for T, im, K, ok, z in photos:
            q = X @ T[:3, :3].T + T[:3, 3]
            u, v = q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2], q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]
            ui, vi = np.round(u).astype(int), np.round(v).astype(int)
            k = np.nonzero((ui > 2) & (vi > 2) & (ui < im.shape[1] - 3) & (vi < im.shape[0] - 3))[0]
            k = k[(ok[vi[k], ui[k]] > 0) & (q[k, 2] < z[vi[k] // 2, ui[k] // 2] + 0.002)]
            see = (-T[:3, 3] @ T[:3, :3]) - X[k]                             # del punto a la cámara
            dist = np.linalg.norm(see, axis=1)
            cs = (n[k] * see).sum(1) / dist
            s = np.where(cs > 0.2, cs ** 2 * (0.35 / dist) ** 2, 0)
            j = ws[k].argmin(1)
            g = s > ws[k, j]
            if g.any():
                k, j = k[g], j[g]
                m = -(-len(k) // 2000) * 2000
                uu, vv = np.zeros(m, np.float32), np.zeros(m, np.float32)
                uu[:len(k)], vv[:len(k)] = u[k], v[k]
                cols[k, j] = cv2.remap(im, uu.reshape(-1, 2000), vv.reshape(-1, 2000), cv2.INTER_LINEAR).reshape(-1, 3)[:len(k)]
                ws[k, j] = s[g]
        w4 = ws ** 3
        tot = w4.sum(1)
        c = (cols * w4[..., None]).sum(1) / np.maximum(tot, 1e-12)[:, None]
        blind = tot == 0
        if blind.any() and not blind.all():
            c[blind] = c[~blind][cKDTree(X[~blind]).query(X[blind], workers=6)[1]]
        color[hit] = c
        return color, form, float(blind.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tool", type=Path)
    ap.add_argument("--malla", type=Path, help="por defecto, <tool>/malla_caras.ply")
    ap.add_argument("--refinado", type=Path, help="carpeta de refine.py: muestra el modelo final con su textura")
    ap.add_argument("--suavizado", type=int, default=5)
    ap.add_argument("--fotos", type=int, default=160)
    ap.add_argument("--out", type=Path, help="por defecto, <tool>/vista_previa")
    a = ap.parse_args()
    t0, out = time.time(), a.out or a.tool / "vista_previa"
    conf = yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text()).get(a.tool.name, {})
    U, col, photos = {}, conf.get("contorno", {}), []
    if a.refinado:
        M = Model(a.refinado / "visual.obj", 0, a.refinado / "textura.png")
        out = a.out or a.refinado
    else:
        U = json.loads((a.tool / "union.json").read_text())["T"]
        M = Model(a.malla or a.tool / "malla_caras.ply", a.suavizado)
    for n, T in U.items():
        for T, im, K, ok in load(a.tool / n, np.array(T), a.fotos // len(U), col):
            photos.append((T, im, K, ok, M.depth(T, K, im.shape[1], im.shape[0])))
    print(f"{len(photos)} fotos, {len(M.F)} triángulos | {time.time() - t0:.0f} s", flush=True)
    c = (M.P.max(0) + M.P.min(0)) / 2
    E = np.linalg.eigh(np.cov((M.P - M.P.mean(0)).T))[1]
    standing = bool(conf.get("sin_taco"))
    z = np.array([0, 0, 1.0 if a.refinado else -1.0])                        # el tablero tiene z hacia abajo; el modelo final, hacia arriba
    up = z if standing else E[:, 0] * np.sign(E[:, 0] @ z)                   # parada: la vertical; acostada: el eje más corto
    X = E[:, 2] if not standing else np.linalg.svd((M.P - c) - np.outer((M.P - c) @ up, up), full_matrices=False)[2][0]
    X = X - X @ up * up
    X /= np.linalg.norm(X)
    Y = np.cross(up, X)
    Q = (M.P - c) @ np.stack([X, Y, up], 1)
    size, r = np.percentile(Q, 99.95, axis=0) - np.percentile(Q, 0.05, axis=0), None
    r = 2.15 * size.max()
    at = lambda x, y, z: c + r * (x * X + y * Y + z * up) / np.linalg.norm([x, y, z])
    if standing:
        shots = [("De lado", at(0, -1, 0.10), up), ("De frente", at(1, 0, 0.10), up), ("En diagonal", at(-0.7, -0.7, 0.55), up), ("Desde arriba", at(0, -0.02, 1), Y)]
    else:
        shots = [("Cara 1", at(0, 0.002, 1), Y), ("Cara 2", at(0, 0.002, -1), Y), ("En diagonal, cara 1", at(-0.38, -0.64, 0.64), up), ("En diagonal, cara 2", at(0.24, 0.78, -0.52), -up)]
    S = []
    for name, eye, upv in shots:
        color, form, blind = M.shot(photos, eye, c, upv)
        S.append([cv2.putText(np.ascontiguousarray(i.clip(0, 255).astype(np.uint8)), name, (22, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 60, 60), 2, cv2.LINE_AA) for i in (color, form)])
        print(f"  {name}: {100 * blind:.0f} % sin foto que lo vea | {time.time() - t0:.0f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate(("color", "forma")):
        cv2.imwrite(str(out / (f"vista_{name}.jpg" if a.refinado else f"{name}.jpg")), np.vstack([np.hstack([S[0][k], S[1][k]]), np.hstack([S[2][k], S[3][k]])]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"caja {np.round(1000 * size, 1).tolist()} mm | imágenes en {out} | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
