#!/usr/bin/env python3
"""¿La cámara simulada ve lo mismo que la real? Las mismas medidas sobre fotos reales (first_frames.py) e imágenes de check_environment.py.

    python3 compare_real.py CARPETA_SIM real_v8.npz [real_v9.npz ...]
Color del mantel por posición en la imagen, negro y blanco de los ArUco, nitidez del borde (px) y variación entre demostraciones.
"""
import glob
import sys

import cv2
import numpy as np

dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detect = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers if hasattr(cv2.aruco, "ArucoDetector") else (lambda g: cv2.aruco.detectMarkers(g, dic))
LUM = np.float32([0.2126, 0.7152, 0.0722])


def cloth(f):
    """Píxeles del mantel: claros y poco coloridos, lejos de los bordes."""
    return cv2.erode(((f @ LUM > 125) & (f.max(-1) - f.min(-1) < 0.22 * f.max(-1))).astype(np.uint8), np.ones((9, 9))) > 0


def measure(ims):
    maps, color, ink, paper, edge = [], [], [], [], []
    for im in ims:
        f = im[:, :, ::-1].astype(np.float32)
        ok = cloth(f)
        m = np.where(ok[..., None], f, np.nan)
        maps.append(m[8::16, 8::16])
        color.append(np.median(f[90:340, 150:490][ok[90:340, 150:490]], 0))
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        for q in detect(g)[0]:
            q = q.reshape(4, 2)
            w = cv2.warpPerspective(g, cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [60, 0], [60, 60], [0, 60]])), (60, 60))
            ink.append(np.percentile(w, 8))
            paper.append(np.percentile(w, 97))
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
                c = (q[a] + q[b]) / 2
                d = (c - q.mean(0)) / np.linalg.norm(c - q.mean(0))
                p = (c + np.outer(np.linspace(-3, 3, 121), d)).astype(np.float32)
                s = cv2.remap(g.astype(np.float32), p[:, 0:1], p[:, 1:2], cv2.INTER_CUBIC).ravel()
                step = s[60:].max() - s[:40].min()
                if step > 40:
                    edge.append(step / np.abs(np.gradient(s, 0.05)).max())
    maps = np.array(maps)
    n = np.isfinite(maps[..., 0]).mean(0)
    with np.errstate(all="ignore"):
        med = np.nanmedian(maps, 0)
    med[n < 0.4] = np.nan
    return med, np.array(color), [round(float(np.median(v)), 2) if v else None for v in (ink, paper, edge)]


real = measure([im for f in sys.argv[2:] for im in np.load(f)["im"][::3]])
sim = measure([cv2.imread(p) for p in sorted(glob.glob(sys.argv[1] + "/s???.png"))])
for name, (_, c, (ink, paper, edge)) in (("real     ", real), ("simulado ", sim)):
    q = lambda v: np.percentile(v, [5, 50, 95]).round(3).tolist()
    print(name, len(c), "imágenes | mantel RGB", np.median(c, 0).round().astype(int).tolist(), "| p5/50/95: R/G", q(c[:, 0] / c[:, 1]), "B/G", q(c[:, 2] / c[:, 1]), "G", q(c[:, 1]), "| ArUco negro, blanco", ink, paper, "| borde px", edge)
D = sim[0] - real[0]
ok = np.isfinite(D).all(-1)
print("mapa de color,", int(ok.sum()), "puntos: diferencia media RGB", D[ok].mean(0).round(1).tolist(), "| error absoluto medio", np.abs(D[ok]).mean(0).round(1).tolist(), "de 255")
