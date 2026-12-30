#!/usr/bin/env python3
"""Saca de las grabaciones reales lo que hace falta para el modo "mesa_real": texturas del mantel y el defecto de color de la D435i.

Entrada: .npz con ``im`` (N, 480, 640, 3, BGR): el primer cuadro de cada demostración, con los dos ArUco a la vista. Uso:
    python3 extract_real_cloth.py SALIDA table_markers.yaml real_v8.npz real_v9.npz [--grupo 28]      (los .npz: first_frames.py)
Con los ArUco se endereza cada foto a la vista desde arriba. Dentro de un grupo de demostraciones seguidas la herramienta cambia de lugar,
así que la mediana la borra y queda solo el mantel, con sus pliegues y su luz. Escribe ``mantel_real_<i>.png`` (sin los ArUco, escala
de la mesa) y ``camara_real.json`` (ganancia por color según la posición en la imagen).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("markers")
ap.add_argument("npz", nargs="+")
ap.add_argument("--grupo", type=int, default=28)
ap.add_argument("--mesa", type=float, nargs=4, default=[0.40, 1.10, -0.379, 0.361], help="x0 x1 y0 y1 en link_base")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
M = {int(k): np.array(v, float)[:, :2] for k, v in yaml.safe_load(open(a.markers))["table_markers"]["corners_base_m"].items()}
P = np.concatenate([M[12], M[14]]).astype(np.float32)
dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detect = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers if hasattr(cv2.aruco, "ArucoDetector") else (lambda g: cv2.aruco.detectMarkers(g, dic))
RES = 0.001
X0, X1, Y0, Y1 = 0.32, 1.40, -0.52, 0.50
W, H = int(round((Y1 - Y0) / RES)), int(round((X1 - X0) / RES))
S = np.array([[0, -1 / RES, Y1 / RES], [-1 / RES, 0, X1 / RES], [0, 0, 1.0]])                  # mesa (m) -> vista desde arriba (px)
yy, xx = np.mgrid[0:480, 0:640]
U, V = (xx - 322) / 400, (yy - 240) / 400
BASE = np.stack([np.ones_like(U), U, V, U * U, V * V, U * V, (U * U + V * V) ** 2], -1)


def table_corners(im, h):
    """Esquinas del mantel en la foto: refina la mesa nominal con el borde claro/oscuro."""
    x0, x1, y0, y1 = a.mesa
    return cv2.perspectiveTransform(np.float32([[[x0, y1], [x0, y0], [x1, y0], [x1, y1]]]), h)[0]


sets = []
for f in a.npz:
    good = []
    for im in np.load(f)["im"]:
        c, i, _ = detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        ids = [] if i is None else i.ravel().tolist()
        if not {12, 14} <= set(ids):
            continue
        q = np.concatenate([c[ids.index(12)].reshape(4, 2), c[ids.index(14)].reshape(4, 2)])
        good.append((im, cv2.findHomography(P, q)[0]))
    sets.append(good)
    print(f, "útiles", len(good))
# Defecto de color de la cámara: cada píxel del mantel frente a la mediana del mantel en la misma foto
acc, n = np.zeros((480, 640, 3)), np.zeros((480, 640))
tint = []
for im, h in (x for s in sets for x in s):
    f = im[:, :, ::-1].astype(np.float32)
    lum = f @ np.float32([0.2126, 0.7152, 0.0722])
    m = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(m, [np.int32(cv2.perspectiveTransform(np.float32([[[0.44, 0.32], [0.44, -0.34], [1.04, -0.34], [1.04, 0.32]]]), h)[0])], 1)
    med = np.median(lum[m > 0])
    ok = (m > 0) & (np.abs(lum / med - 1) < 0.14) & ((f.max(-1) - f.min(-1)) < 0.22 * f.max(-1))
    ok = cv2.erode(ok.astype(np.uint8), np.ones((5, 5))) > 0
    ref = np.median(f[ok], 0)
    tint.append(ref)
    acc[ok] += (f / ref)[ok]
    n[ok] += 1
G = acc / np.maximum(n, 1)[..., None]
use = n > 12
coef = np.array([np.linalg.lstsq(BASE[use], G[use][:, c], rcond=None)[0] for c in range(3)])
F = BASE @ coef.T
tint = np.array(tint)
corr = tint / np.median(F[use], 0)
q = np.percentile(corr, [10, 50, 90], axis=0)
json.dump({"ganancia_coef_rgb": coef.round(5).tolist(), "base": "1, u, v, u2, v2, uv, (u2+v2)^2 con u=(col-322)/400, v=(fila-240)/400", "mantel_rgb_p10_50_90": q.round(1).tolist(),
           "fotos": int(len(tint)), "residuo": round(float(np.abs(G - F)[use].mean()), 4)}, open(out / "camara_real.json", "w"), indent=1)
print("mantel RGB p10/50/90", q.round(0).tolist(), "| residuo del ajuste", round(float(np.abs(G - F)[use].mean()), 4))
# Mantel por grupos de demostraciones seguidas
x0, x1, y0, y1 = a.mesa
k = 0
for s in sets:
    for i in range(0, len(s) - a.grupo // 2, a.grupo):
        T = np.stack([cv2.warpPerspective(np.clip(im[:, :, ::-1] / F, 0, 255).astype(np.uint8), S @ np.linalg.inv(h), (W, H), flags=cv2.INTER_CUBIC) for im, h in s[i:i + a.grupo]])
        top = np.median(T, 0).astype(np.uint8)
        g = cv2.GaussianBlur(top.max(-1), (0, 0), 2)                        # contorno real del mantel en la vista de arriba
        mask = cv2.morphologyEx((g > 125).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((41, 41)))
        cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
        box = cv2.approxPolyDP(cv2.convexHull(cnt), 0.03 * cv2.arcLength(cnt, True), True).reshape(-1, 2).astype(np.float32)
        if len(box) != 4:
            box = cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32)
        d, e = box.sum(1), np.diff(box, axis=1).ravel()
        box = np.float32([box[d.argmin()], box[e.argmin()], box[d.argmax()], box[e.argmax()]])      # sup-izq, sup-der, inf-der, inf-izq
        w, hh = 1480, 1400                                                 # 0,5 mm por píxel: 74 x 70 cm
        inset = 6
        A = cv2.getPerspectiveTransform(box + np.float32([[inset, inset], [-inset, inset], [-inset, -inset], [inset, -inset]]), np.float32([[0, 0], [w, 0], [w, hh], [0, hh]]))
        tex = cv2.warpPerspective(top, A, (w, hh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        hole = np.zeros((hh, w), np.uint8)
        for c in M.values():
            ctr = c.mean(0)
            r = 0.040
            p = np.float32([[[ctr[0] - r, ctr[1] - r], [ctr[0] - r, ctr[1] + r], [ctr[0] + r, ctr[1] + r], [ctr[0] + r, ctr[1] - r]]])
            cv2.fillPoly(hole, [np.int32(cv2.perspectiveTransform(cv2.perspectiveTransform(p, S), A)[0])], 255)
        small = cv2.inpaint(cv2.resize(tex, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), cv2.resize(hole, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST), 6, cv2.INPAINT_TELEA)
        soft = cv2.GaussianBlur(hole, (0, 0), 9).astype(np.float32)[..., None] / 255
        tex = tex * (1 - soft) + cv2.resize(small, (w, hh), interpolation=cv2.INTER_CUBIC) * soft
        rel = np.clip(tex / np.median(tex.reshape(-1, 3), 0), 0.55, 1.25)                            # 1 = color medio del mantel
        cv2.imwrite(str(out / f"mantel_real_{k}.png"), np.clip(rel * 221, 0, 255).astype(np.uint8)[:, ::-1, ::-1])      # 221 en sRGB = albedo 0,72; columnas hacia +y
        print("mantel", k, "fotos", len(T), "esquinas (m)", [[round(X1 - p[1] * RES, 3), round(Y1 - p[0] * RES, 3)] for p in box], "variación", round(float(rel.mean(-1).std()), 4))
        k += 1
