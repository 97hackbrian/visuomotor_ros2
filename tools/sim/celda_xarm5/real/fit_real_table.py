#!/usr/bin/env python3
"""Dónde está la mesa real respecto del brazo, con las demostraciones de Free-Drive (la pose de la cámara sale de los encoders).

    python3 fit_real_table.py DATASET.zarr table_markers.yaml
1. Cuánto se corren y giran los ArUco en cada demostración respecto de su posición nominal: va a ``real_table`` de environment_params.yaml.
2. Bordes del mantel en el marco de los ArUco (recta robusta por borde): van a ``mesa`` de cell_params.yaml. Solo lee.
"""
import math
import sys

import cv2
import numpy as np
import yaml
import zarr

z = zarr.open(sys.argv[1], "r")
mk = {int(k): np.array(v, float)[:, :2] for k, v in yaml.safe_load(open(sys.argv[2]))["table_markers"]["corners_base_m"].items()}
nominal = np.concatenate([mk[12], mk[14]])
center = nominal.mean(0)
dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detect = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers if hasattr(cv2.aruco, "ArucoDetector") else (lambda g: cv2.aruco.detectMarkers(g, dic))
T = np.linspace(-0.045, 0.045, 181)
EDGES = {"cerca": ([(0.40, y) for y in np.linspace(-0.33, 0.31, 33)], (1, 0)), "izquierda": ([(x, 0.355) for x in np.linspace(0.43, 0.80, 20)], (0, 1)),
         "derecha": ([(x, -0.390) for x in np.linspace(0.43, 0.80, 20)], (0, 1))}
for raised in (False, True):
    edge, shift = {n: [] for n in EDGES}, []
    for name in z.group_keys():
        g = z[name]
        if g.attrs.get("source") != "fd" or bool(g.attrs.get("support_raised")) != raised:
            continue
        K, top, per = np.array(g.attrs["camera_K_256"], float).reshape(3, 3), 0.020 + (0.104 if raised else 0.0), []
        for i in range(0, min(len(g["image"]), 40), 8):
            im, M = g["image"][i], g["cam_pose_base"][i].astype(float)
            c, ids, _ = detect(cv2.cvtColor(cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2GRAY))
            ids = [] if ids is None else ids.ravel().tolist()
            if not {12, 14} <= set(ids):
                continue
            q = (np.concatenate([c[ids.index(w)].reshape(4, 2) for w in (12, 14)]) + 0.5) / 4 - 0.5
            r = np.c_[(q[:, 0] - K[0, 2]) / K[0, 0], (q[:, 1] - K[1, 2]) / K[1, 1], np.ones(8)] @ M[:3, :3].T
            w = (M[:3, 3] + ((top - M[2, 3]) / r[:, 2])[:, None] * r)[:, :2]                      # esquinas de los ArUco sobre la mesa, en link_base
            b = w.mean(0)
            H = (nominal - center).T @ (w - b)
            a = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            per.append([*(b - center) * 1000, math.degrees(a)])
            gray = im.astype(np.float32).max(-1)
            for n, (points, d) in EDGES.items():
                for p0 in points:
                    p = (np.c_[(np.array(p0) + np.outer(T, d) - center) @ R.T + b, np.full(len(T), top)] - M[:3, 3]) @ M[:3, :3]
                    u, v = (K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]).astype(np.float32), (K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]).astype(np.float32)
                    if min(u.min(), v.min()) < 2 or max(u.max(), v.max()) > 253:
                        continue
                    s = cv2.remap(gray, u[:, None], v[:, None], cv2.INTER_LINEAR).ravel()
                    j = np.nonzero(np.diff(np.sign(s - (s.max() + s.min()) / 2)))[0]
                    if s.max() - s.min() > 60 and len(j) == 1:
                        k = 0 if n == "cerca" else 1
                        edge[n].append((p0[1 - k], p0[k] + T[j[0]]))
        if per:
            shift.append(np.median(per, 0))
    if not shift:
        continue
    print("mesa", "elevada" if raised else "baja", "| demostraciones", len(shift), "| corrimiento de los ArUco p10/50/90: x mm, y mm, giro deg", np.percentile(shift, [10, 50, 90], axis=0).round(2).T.tolist())
    for n, v in edge.items():
        v = np.array(v)
        if len(v) < 30:
            continue
        ok = np.ones(len(v), bool)
        for _ in range(6):
            A = np.polyfit(v[ok, 0], v[ok, 1], 1)
            r = v[:, 1] - np.polyval(A, v[:, 0])
            ok = np.abs(r - np.median(r[ok])) < max(3.7 * np.median(np.abs(r[ok] - np.median(r[ok]))), 0.002)
        at = 0.0 if n == "cerca" else 0.60
        print(f"  borde {n}: {np.polyval(A, at):.4f} m en {at} | pendiente {math.degrees(math.atan(A[0])):+.2f} deg | residuo {1000 * r[ok].std():.1f} mm | {ok.sum()} de {len(v)} puntos")
