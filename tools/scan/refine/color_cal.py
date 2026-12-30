#!/usr/bin/env python3
"""Corrección del color de una pasada con el blanco del tablero ChArUco.

La D435i tiñe la imagen según la posición: centro cian y bordes rosados. La ganancia de cada canal se ajusta como polinomio en
la posición, con lo que vale el papel blanco del tablero en todas las tomas de la pasada:
- base 1, u, v, u², v², uv, (u²+v²)²;
- u = 1,517·x, v = 1,516·y + 0,037, con x, y las coordenadas normalizadas de la cámara;
- se trabaja sobre los códigos sRGB.

Cada fotograma se divide por esa ganancia y el papel queda en sRGB 207 neutro (albedo 0,63).

Solo se confía en la zona de la imagen que el tablero cubrió. Fuera de ella, cada celda toma la ganancia de la celda cubierta
más cercana, en vez de extrapolar el polinomio; la fracción cubierta va al informe.
"""
from __future__ import annotations

import cv2
import numpy as np

BLANCO_SRGB = 207.0
GRID = (32, 18)                       # celdas de la imagen (ancho, alto) para la cobertura


def uv_of(x, y):
    return 1.517 * x, 1.516 * y + 0.037


def base(u, v):
    r2 = u * u + v * v
    return np.stack([np.ones_like(u), u, v, u * u, v * v, u * v, r2 * r2], -1)


def white_mask_board(tab, ppm=2000):
    """Máscara del blanco dentro de la grilla del tablero (sin bordes de 1,5 mm) y su escala en px/m."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, tab["dictionary"]))
    b = cv2.aruco.CharucoBoard((tab["squares_x"], tab["squares_y"]), tab["square"], tab["marker"], d)
    W, H = int(round(tab["squares_x"] * tab["square"] * ppm)), int(round(tab["squares_y"] * tab["square"] * ppm))
    img = b.generateImage((W, H), marginSize=0, borderBits=1)
    m = (img > 128).astype(np.uint8)
    m = cv2.erode(m, np.ones((2 * int(0.0015 * ppm) + 1,) * 2, np.uint8))
    return m, ppm


def muestras(p, max_frames=80, por_toma=4000, rng=None):
    """(x, y, R, G, B) del papel blanco en las tomas de una pasada ``refine.Pasada`` (sin corregir)."""
    rng = rng or np.random.default_rng(0)
    tab = p.meta["tablero"]
    mask, ppm = white_mask_board(tab)
    Kc = p.Kc
    K = np.array([[Kc["fx"], 0, Kc["cx"]], [0, Kc["fy"], Kc["cy"]], [0, 0, 1.0]])
    W, H = Kc["w"], Kc["h"]
    S_inv = np.diag([1 / ppm, 1 / ppm, 1.0])                      # px de la máscara -> m del tablero
    frames = p.frames[:: max(1, len(p.frames) // max_frames)]
    out = []
    xs, ys = np.meshgrid(np.arange(W), np.arange(H))
    for fr in frames:
        Tcb = np.linalg.inv(np.array(fr["T_board_cam"]))
        Hm = K @ np.column_stack([Tcb[:3, 0], Tcb[:3, 1], Tcb[:3, 3]]) @ S_inv
        w = cv2.warpPerspective(mask, Hm, (W, H), flags=cv2.INTER_NEAREST)
        w = cv2.erode(w, np.ones((3, 3), np.uint8)).astype(bool)
        # lo que tapa el tablero (herramienta, taco, pieza, mano): profundidad medida delante del plano
        z = p.depth(fr["i"])
        z = cv2.resize(z, (W, H), interpolation=cv2.INTER_NEAREST)
        n, d0 = Tcb[:3, 2], Tcb[:3, 2] @ Tcb[:3, 3]
        ray = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs, float)], -1)
        zp = d0 / (ray @ n)
        tapado = (z > 0) & (z < zp - 0.003)
        tapado = cv2.dilate(tapado.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        c = p.color_crudo(fr["i"])
        ok = w & ~tapado & (c.max(-1) < 250) & (c.min(-1) > 20)
        iy, ix = np.nonzero(ok)
        if len(iy) < 200:
            continue
        s = rng.choice(len(iy), min(por_toma, len(iy)), replace=False)
        iy, ix = iy[s], ix[s]
        bgr = c[iy, ix].astype(np.float64)
        out.append(np.column_stack([(ix - K[0, 2]) / K[0, 0], (iy - K[1, 2]) / K[1, 1], bgr[:, 2], bgr[:, 1], bgr[:, 0]]))
    return np.concatenate(out) if out else np.zeros((0, 5))


class CorreccionColor:
    """Ganancia por canal en función de la posición, ajustada con el blanco del tablero; ``aplicar`` corrige un BGR."""

    def __init__(self, p, min_por_celda=30):
        S = muestras(p)
        Kc = p.Kc
        self.W, self.H = Kc["w"], Kc["h"]
        self.K = np.array([[Kc["fx"], 0, Kc["cx"]], [0, Kc["fy"], Kc["cy"]], [0, 0, 1.0]])
        self.informe = {"muestras": int(len(S))}
        if len(S) < 5000:
            self.mapa = None
            self.informe["aviso"] = "pocas muestras del blanco del tablero: sin corrección de color"
            return
        u, v = uv_of(S[:, 0], S[:, 1])
        A = base(u, v)
        coef, res = [], []
        for c in range(3):
            y = S[:, 2 + c]
            keep = np.ones(len(y), bool)
            for _ in range(3):                                            # recorte robusto (sombras, reflejos)
                k, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
                r = y - A @ k
                s = 1.4826 * np.median(np.abs(r[keep]))
                keep = np.abs(r) < 3 * s
            coef.append(k)
            res.append(float(np.median(np.abs(r[keep]) / (A[keep] @ k))))
        self.coef = np.array(coef)
        # cobertura en celdas de la imagen
        gx = np.clip(((S[:, 0] * self.K[0, 0] + self.K[0, 2]) / self.W * GRID[0]).astype(int), 0, GRID[0] - 1)
        gy = np.clip(((S[:, 1] * self.K[1, 1] + self.K[1, 2]) / self.H * GRID[1]).astype(int), 0, GRID[1] - 1)
        cnt = np.zeros(GRID[::-1], int)
        np.add.at(cnt, (gy, gx), 1)
        cub = cnt >= min_por_celda
        cx = (np.arange(GRID[0]) + 0.5) / GRID[0] * self.W
        cy = (np.arange(GRID[1]) + 0.5) / GRID[1] * self.H
        X, Y = np.meshgrid((cx - self.K[0, 2]) / self.K[0, 0], (cy - self.K[1, 2]) / self.K[1, 1])
        g = base(*uv_of(X, Y)) @ self.coef.T                              # (gy, gx, 3) ganancia RGB
        if not cub.all():
            from scipy.ndimage import distance_transform_edt
            _, (iy, ix) = distance_transform_edt(~cub, return_indices=True)
            g = g[iy, ix]
        self.mapa = cv2.resize(g.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        rg = g[..., 0] / g[..., 1]
        self.informe.update({
            "coeficientes_rgb": np.round(self.coef, 4).tolist(), "residuo_relativo_mediano": [round(x, 4) for x in res],
            "fraccion_imagen_cubierta": round(float(cub.mean()), 3), "blanco_srgb_medio": np.round(g.reshape(-1, 3).mean(0), 1).tolist(),
            "R_G_centro_bordes": [round(float(rg[GRID[1] // 2, GRID[0] // 2]), 3), round(float(np.r_[rg[0], rg[-1], rg[:, 0], rg[:, -1]].mean()), 3)]})
        if cub.mean() < 0.8:
            self.informe["aviso"] = (f"el tablero cubrió el {100 * cub.mean():.0f} % de la imagen: fuera de esa zona la ganancia es la"
                                     " de la celda cubierta más cercana")

    def aplicar(self, bgr):
        if self.mapa is None:
            return bgr
        m = self.mapa if bgr.shape[:2] == self.mapa.shape[:2] else cv2.resize(self.mapa, (bgr.shape[1], bgr.shape[0]))
        rgb = bgr[..., ::-1].astype(np.float32) * (BLANCO_SRGB / np.maximum(m, 1.0))
        return np.clip(rgb[..., ::-1] + 0.5, 0, 255).astype(np.uint8)
