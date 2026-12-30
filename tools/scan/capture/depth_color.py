"""Dónde está de verdad la cámara de profundidad respecto de la de color, con las fotos de una pasada.

La D435i informa una transformación entre las dos cámaras, pero en la cámara real quedaba un error de ~0,6 grados y 2 mm (cuatro pasadas independientes de la
tijera, 2026-12-30), en parte porque board_fit.py mide otro centro y otra focal del color que los de fábrica. Desde cada lado, la superficie salía corrida hacia un
lado distinto: hojas borrosas y pasadas que no calzaban. Aquí se busca la transformación única (más la escala de la profundidad) con la que todas las tomas dan la
misma superficie: ruido de 0,97 a 0,72 mm en la primera pasada. Solo NumPy, SciPy y OpenCV.
"""
from __future__ import annotations

import cv2
import numpy as np

CELL, NX, NY, FAR = 0.0008, 412, 337, 0.37                                  # celda y tamaño del mapa (m), distancia típica
AREA = np.array([-0.08, -0.10]), np.array([0.40, 0.35])                     # zona de la mesa de los mapas de altura, en el tablero (m): una herramienta larga se sale de él


def color_mask(im, paper, c):
    """Silueta de la parte de color ``c`` (tono de OpenCV 0–179; si el primero es mayor que el segundo, da la vuelta por 0), con el papel llevado a neutro."""
    hsv = cv2.cvtColor(np.clip(im * (200.0 / paper), 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    h, (a, b) = hsv[..., 0], c["tono"]
    m = ((h >= a) & (h <= b) if a <= b else (h >= a) | (h <= b)) & (hsv[..., 1] >= c["saturacion"]) & (hsv[..., 2] >= c["valor"])
    if c.get("huecos"):                                                      # jaula: los huecos son parte de la forma
        return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def sample(depth_m, Kd, T, rng, n=6000, a=1.0, b=0.0):
    """Rayos y profundidades de lo que sobresale del tablero y de la hoja, lejos de los saltos. -> (T, rayos n x 3, z n)."""
    h, w = depth_m.shape
    k = (cv2.erode(depth_m, np.ones((5, 5), np.uint8)) > 0) & (cv2.dilate(depth_m, np.ones((5, 5), np.uint8)) - cv2.erode(depth_m, np.ones((5, 5), np.uint8)) < 0.008)
    v, u = np.nonzero(k)
    R, z = np.stack([(u - Kd[0, 2]) / Kd[0, 0], (v - Kd[1, 2]) / Kd[1, 1], np.ones(len(u))], 1), depth_m[v, u].astype(np.float64)
    Q = (R * ((z - b) / a)[:, None]) @ T[:3, :3].T + T[:3, 3]
    q = (Q[:, 2] < 0.02) & (Q[:, 2] > -0.40) & (Q[:, 0] > 0) & (Q[:, 0] < NX * CELL) & (Q[:, 1] > 0) & (Q[:, 1] < NY * CELL)
    up = q & (Q[:, 2] < -0.014)
    i = np.concatenate([rng.choice(np.nonzero(m)[0], min(c, int(m.sum())), replace=False) for m, c in ((up, n), (q & ~up, n // 2))])
    return T, R[i], z[i]


def surface(P):
    """Mapa de alturas: mediana por celda, apenas suavizada."""
    k = (P[:, 0] > 0) & (P[:, 1] > 0) & (P[:, 0] < NX * CELL) & (P[:, 1] < NY * CELL)
    P = P[k]
    g = (P[:, 0] / CELL).astype(int) * NY + (P[:, 1] / CELL).astype(int)
    o = np.lexsort((P[:, 2], g))
    a, i, m = np.unique(g[o], return_index=True, return_counts=True)
    M, ok = np.full(NX * NY, np.nan), m >= 4
    M[a[ok]] = P[o, 2][(i + m // 2)[ok]]
    M = M.reshape(NX, NY)
    s, w = cv2.GaussianBlur(np.nan_to_num(M), (3, 3), 0.7), cv2.GaussianBlur((~np.isnan(M)).astype(float), (3, 3), 0.7)
    return np.where(w > 0.6, s / np.maximum(w, 1e-6), np.nan)


def fit(frames, a, b, iters=14):
    """``frames``: salida de ``sample``. -> (T_color_profundidad, a, b, ruido antes mm, ruido después mm)."""
    from scipy.ndimage import map_coordinates
    X, noise = np.eye(4), []
    for _ in range(iters):
        Q = [((R * ((z - b) / a)[:, None]) @ X[:3, :3].T + X[:3, 3]) @ T[:3, :3].T + T[:3, 3] for T, R, z in frames]
        M = surface(np.concatenate(Q))
        gx, gy = np.gradient(M, CELL)
        H, g, res = np.zeros((8, 8)), np.zeros(8), []
        for (T, R, z), q in zip(frames, Q):
            co = [q[:, 0] / CELL - 0.5, q[:, 1] / CELL - 0.5]
            za, sx, sy = [map_coordinates(m, co, order=1, cval=np.nan) for m in (M, gx, gy)]
            r = za - q[:, 2]
            ok = np.isfinite(r) & np.isfinite(sx) & np.isfinite(sy) & (np.abs(r) < 0.006) & (np.hypot(sx, sy) < 2)
            n = np.c_[-sx, -sy, np.ones(len(r))][ok]
            n /= np.linalg.norm(n, axis=1)[:, None]
            e, zc, nc = r[ok] * n[:, 2], ((z - b) / a)[ok], n @ T[:3, :3]
            pc = (R[ok] * zc[:, None]) @ X[:3, :3].T + X[:3, 3]
            d = (R[ok] @ X[:3, :3].T * nc).sum(1)
            J = np.c_[np.cross(pc - [0, 0, FAR], nc), nc, -d * zc, -d]
            w = np.where(q[ok][:, 2] < -0.014, 1.0, 0.3) / (1 + (e / 0.0012) ** 2)
            H += (J.T * w) @ J
            g += (J.T * w) @ e
            res.append(np.abs(e[q[ok][:, 2] < -0.014]))
        noise.append(1000 * float(np.median(np.concatenate(res))))
        # con pocas tomas o todas del mismo lado, algunas direcciones no se distinguen: una previa suave las deja en cero
        x = np.linalg.solve(H + np.diag([len(g) * 50 / 0.02 ** 2 * 1e-6] * 3 + [50 / 0.01 ** 2 * 1e-6] * 3 + [50 / 0.01 ** 2 * 1e-6, 50 / 0.005 ** 2 * 1e-6]), g)
        D, c = np.eye(4), np.array([0, 0, FAR])
        D[:3, :3] = cv2.Rodrigues(x[:3])[0]
        D[:3, 3] = x[3:6] + c - D[:3, :3] @ c
        X, a = D @ X, a * (1 + x[6])
        b += x[7] * a
    return X, float(a), float(b), noise[0], noise[-1]


# ---------------------------------------------------------------------------------------- mapas de altura: pasadas de la misma cara


def top_map(d, cell=0.0006, el_min=38):
    """Altura de lo que se ve desde arriba en una pasada corregida: mediana de todas las tomas en cada celda. -> (mapa con nan, celda)."""
    import json
    c, I = d / "correccion", json.loads((d / "intrinsics.json").read_text())
    e, X = json.loads((c / "informe.json").read_text())["escala_profundidad"], np.array(json.loads((c / "extrinseca.json").read_text())["T_color_profundidad"])
    (nx, ny), K, P, n = np.round((AREA[1] - AREA[0]) / cell).astype(int), I["depth"], [], 0
    u, v = np.meshgrid(np.arange(K["w"]), np.arange(K["h"]))
    h, plates = 0.0245, [np.array(p["T"]) for p in json.loads((c / "pieza.json").read_text()).values()]        # la pieza de unión no es de la herramienta
    box = np.array([[a, b, q] for a in (-h, h) for b in (-h, h) for q in (0.003, -0.007)])
    for f in json.loads((c / "frames.json").read_text()):
        T = np.array(f["T_board_cam"])
        w = T[:3, 3] - [0.162, 0.126, -0.05]
        if f["error_px"] > 0.9 or np.degrees(np.arctan2(-w[2], np.hypot(*w[:2]))) < el_min:
            continue
        z = cv2.imread(str(d / "depth" / f"{f['i']:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * I["depth_units_m"]
        near, far = cv2.erode(z, np.ones((5, 5), np.uint8)), cv2.dilate(z, np.ones((5, 5), np.uint8))
        k = (near > 0) & (far - near < 0.006)                                # lejos de los saltos
        T = T @ X
        for M in plates:
            q = (box @ M[:3, :3].T + M[:3, 3] - T[:3, 3]) @ T[:3, :3]
            hide = np.zeros(z.shape, np.uint8)
            cv2.fillConvexPoly(hide, np.round(cv2.convexHull((q[:, :2] / q[:, 2:] * [K["fx"], K["fy"]] + [K["cx"], K["cy"]]).astype(np.float32))).astype(np.int32), 1)
            k &= hide == 0
        z = (z[k] - e["desplazamiento_m"]) / e["factor"]
        q = np.stack([(u[k] - K["cx"]) / K["fx"] * z, (v[k] - K["cy"]) / K["fy"] * z, z], 1) @ T[:3, :3].T + T[:3, 3]
        P.append(q[(q[:, 2] < -0.012) & (q[:, 2] > -0.12) & ((q[:, :2] > AREA[0]) & (q[:, :2] < AREA[1] - 1e-4)).all(1)])
        n += 1
    P = np.concatenate(P)
    g = np.minimum(((P[:, 0] - AREA[0][0]) / cell).astype(int), nx - 1) * ny + np.minimum(((P[:, 1] - AREA[0][1]) / cell).astype(int), ny - 1)
    o = np.lexsort((P[:, 2], g))
    a, i, m = np.unique(g[o], return_index=True, return_counts=True)
    M, ok = np.full(nx * ny, np.nan), m >= max(4, 0.12 * n)
    M[a[ok]] = P[o, 2][(i + m // 2)[ok]]
    return M.reshape(nx, ny), cell


def top_color(d, M, cell, n=24):
    """Color (HSV, papel neutro) de cada celda de un mapa de alturas: mediana en las ``n`` fotos más de arriba de la pasada."""
    import json
    c, (i, j) = d / "correccion", np.nonzero(np.isfinite(M))
    l, paper = json.loads((c / "lente.json").read_text()), np.array(json.loads((d / "meta.json").read_text())["camara"].get("papel_bgr", [200] * 3), float)
    P, S = np.c_[AREA[0][0] + (i + 0.5) * cell, AREA[0][1] + (j + 0.5) * cell, M[i, j]], []
    fr = [f for f in json.loads((c / "frames.json").read_text()) if f["error_px"] < 0.8]
    fr.sort(key=lambda f: np.linalg.norm(np.array(f["T_board_cam"])[:2, 3] - P[:, :2].mean(0)) / -f["T_board_cam"][2][3])
    for f in fr[:n]:
        T = np.linalg.inv(np.array(f["T_board_cam"]))
        u = cv2.projectPoints(P.reshape(-1, 1, 3), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], np.array(l["K"]), np.array(l["D"]))[0].reshape(-1, 2)
        im = cv2.cvtColor(np.clip(cv2.GaussianBlur(cv2.imread(str(d / "color" / f"{f['i']:05d}.png")), (3, 3), 0) * (200 / paper), 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
        ok = ((u > 1) & (u < [im.shape[1] - 2, im.shape[0] - 2])).all(1)
        u, s = np.round(np.where(ok[:, None], u, 1)).astype(int), np.full((len(P), 3), np.nan, np.float32)
        s[ok] = im[u[ok, 1], u[ok, 0]]
        S.append(s)
    out = np.full((*M.shape, 3), np.nan, np.float32)
    out[i, j] = np.nanmedian(np.stack(S), 0)
    return out


def block_top(M):
    """Altura del taco (z, hacia abajo): su cara plana es el primer pico, desde abajo, del histograma de alturas. Sin taco, el piso de lo que se mira."""
    h, e = np.histogram(-M[np.isfinite(M)], np.arange(0.014, 0.080, 0.002))
    for i in range(1, len(h) - 1):
        if h[i] > 2 * h[i - 1] and h[i] > 0.04 * h.sum():
            while i + 1 < len(h) and h[i + 1] > h[i]:                        # el pico puede caer entre dos franjas
                i += 1
            return -float(e[i + 1])
    return -0.014


def align_maps(A, B, cell, T0, iters=60):
    """Transformación que pone el mapa ``B`` sobre el ``A`` (misma cara de la herramienta en dos pasadas), usando solo lo que está por encima del taco.
    -> (T, distancia mediana mm, fracción de celdas usadas)."""
    from scipy.ndimage import map_coordinates
    cut = min(block_top(A), block_top(B)) - 0.0025
    s, w = cv2.GaussianBlur(np.nan_to_num(A), (5, 5), 1.0), cv2.GaussianBlur((~np.isnan(A)).astype(float), (5, 5), 1.0)
    S = np.where(w > 0.6, s / np.maximum(w, 1e-6), np.nan)
    gx, gy = np.gradient(S, cell)
    i, j = np.nonzero(np.nan_to_num(B) < cut)
    P, T = np.c_[AREA[0][0] + (i + 0.5) * cell, AREA[0][1] + (j + 0.5) * cell, B[i, j]], np.array(T0, float)
    for k in range(iters):
        Q = P @ T[:3, :3].T + T[:3, 3]
        co = [(Q[:, 0] - AREA[0][0]) / cell - 0.5, (Q[:, 1] - AREA[0][1]) / cell - 0.5]
        za, sx, sy = [map_coordinates(m, co, order=1, cval=np.nan) for m in (S, gx, gy)]
        r = za - Q[:, 2]
        ok = np.isfinite(r) & np.isfinite(sx) & np.isfinite(sy) & (np.abs(r) < max(0.0015, 0.008 * 0.9 ** k)) & (np.hypot(sx, sy) < 1.7) & (za < cut + 0.002)
        n = np.c_[-sx, -sy, np.ones(len(r))][ok]
        n /= np.linalg.norm(n, axis=1)[:, None]
        e, c = r[ok] * n[:, 2], Q[ok].mean(0)
        sc = max(1e-4, 1.4826 * np.median(np.abs(e)))
        wt = 1 / (1 + (e / (1.5 * sc)) ** 2)
        x = np.linalg.lstsq(np.c_[np.cross(Q[ok] - c, n), n] * wt[:, None], e * wt, rcond=None)[0]
        D = np.eye(4)
        D[:3, :3] = cv2.Rodrigues(x[:3])[0]
        D[:3, 3] = x[3:] + c - D[:3, :3] @ c
        T = D @ T
        if k > 25 and np.abs(x).max() < 1e-6:
            break
    return T, 1000 * float(np.median(np.abs(e))), float(ok.mean())
