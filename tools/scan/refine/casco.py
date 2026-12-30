#!/usr/bin/env python3
"""Forma de una herramienta de un solo color por sus siluetas (casco visual), con las pasadas ya unidas.

Para el recolector: una jaula translúcida que la profundidad mide mal, pero que tiene el mismo color en todas partes. Un punto es de la herramienta si cae dentro
de la silueta en todas las fotos; los huecos entre las barras también cuentan. Con cientos de fotos desde todos lados, lo que queda es la jaula. No ve una
concavidad que ninguna silueta muestre.

Se tolera una fracción de fotos en contra por pasada, por errores de pose o de color, y eso adelgaza un poco la forma, que se corrige con un margen. Los dos números
se eligen con fotos que no se usan para construir: los que más se parecen a sus siluetas (``--tolera`` y ``--margen-mm`` los fijan a mano). Debajo de ``apoyo_m``
(altura sobre el tablero) una pasada opina con mucha más tolerancia: ahí la herramienta se apoya en el rollo, una barra blanda se dobla (4 mm medidos en el
recolector) y el rollo la tapa; la otra pasada la ve libre y desde arriba.

    docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/scan/refine/casco.py datasets/scans/recolector
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from caras import Grid, surface_nets, write_ply  # noqa: E402
from depth_color import color_mask  # noqa: E402

S = 2 / 3                                                                   # escala de las siluetas


def views(d, T, col, max_px=0.8, max_adv=0.6):
    """Siluetas de una pasada: (pose grilla -> cámara de color, distancia con signo al borde en píxeles, zona sin dato)."""
    c = d / "correccion"
    lens, paper = json.loads((c / "lente.json").read_text()), np.array(json.loads((d / "meta.json").read_text())["camara"].get("papel_bgr", [200] * 3), float)
    K0, W, H = np.array(lens["K_fabrica"]), int(lens["w"] * S), int(lens["h"] * S)
    K = np.array([[K0[0, 0] * S, 0, K0[0, 2] * S + S / 2 - 0.5], [0, K0[1, 1] * S, K0[1, 2] * S + S / 2 - 0.5], [0, 0, 1]])
    remap = cv2.initUndistortRectifyMap(np.array(lens["K"]), np.array(lens["D"]), None, K0, (lens["w"], lens["h"]), cv2.CV_32FC1)
    plates, (lo, hi) = [np.array(v["T"]) for v in json.loads((c / "pieza.json").read_text()).values()], col["alto_m"]
    for f in json.loads((c / "frames.json").read_text()):
        if f["error_px"] > max_px or f["avance_mm"] > max_adv:
            continue
        Tc = np.array(f["T_board_cam"])
        im = cv2.resize(cv2.remap(cv2.imread(str(d / "color" / f"{f['i']:05d}.png")), *remap, cv2.INTER_LINEAR), (W, H), interpolation=cv2.INTER_AREA)
        m, Ti = color_mask(im, paper, col), np.linalg.inv(Tc)
        px = lambda P: (lambda q: np.round(q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(np.int32))(P @ Ti[:3, :3].T + Ti[:3, 3])
        near = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(near, cv2.convexHull(px(np.array([[a, b, -h] for a in (-0.02, 0.345) for b in (-0.04, 0.295) for h in (lo - 0.01, hi + 0.01)]))), 1)
        # un reflejo de las lámparas sobre el plástico sale blanco: si es angosto y tiene color a los dos lados, es de la herramienta
        hsv = cv2.cvtColor(np.clip(im * (200.0 / paper), 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
        m |= cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) & ((hsv[..., 1] < col["saturacion"]) & (hsv[..., 2] > 150)).astype(np.uint8)
        m &= near
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        m = np.isin(lab, [k for k in range(1, n) if st[k, 4] > 150]).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
        m[np.isin(lab, [k for k in range(1, n) if st[k, 4] < 25])] = 1       # brillos y tornillos
        if m.sum() < 3000:
            continue
        hide = np.zeros((H, W), np.uint8)                                    # la pieza de unión con su pegamento
        for M in plates:
            box = np.array([[a, b, e] for a in (-0.030, 0.030) for b in (-0.030, 0.030) for e in (0.008, -0.012)]) @ M[:3, :3].T + M[:3, 3]
            cv2.fillConvexPoly(hide, cv2.convexHull(px(box)), 1)
        sd = np.where(m > 0, cv2.distanceTransform(m, cv2.DIST_L2, 5) - 0.5, 0.5 - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)).astype(np.float32)
        sd[cv2.dilate(hide, np.ones((7, 7), np.uint8)) > 0] = 1e3
        yield np.linalg.inv(T @ Tc), sd, K


@torch.no_grad()
def field(V, X, keep, every=False):
    """Para cada punto, la ``keep``-ésima peor distancia (mm) al borde de las siluetas: positiva = adentro en casi todas. Con ``every``, las ``keep`` peores, en orden."""
    worst = torch.full((keep, len(X)), 30.0, device=X.device)
    for T, sd, K in V:
        T, im = torch.tensor(T, dtype=torch.float32, device=X.device), torch.tensor(sd, device=X.device)[None, None]
        H, W = sd.shape
        for a in range(0, len(X), 4_000_000):
            q = X[a:a + 4_000_000] @ T[:3, :3].T + T[:3, 3]
            u, v = q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2], q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]
            d = torch.nn.functional.grid_sample(im, torch.stack([(2 * u + 1) / W - 1, (2 * v + 1) / H - 1], -1)[None, None], align_corners=False, padding_mode="border")[0, 0, 0] * q[:, 2] / K[0, 0] * 1000
            d = torch.where((u < 2) | (v < 2) | (u > W - 3) | (v > H - 3) | (d > 30), torch.full_like(d, 30.0), d)
            w = worst[:, a:a + 4_000_000]
            top, i = w.max(0)
            j = torch.nonzero(d < top).ravel()
            w[i[j], j] = d[j]
    return worst.sort(0)[0] if every else worst.max(0)[0]


@torch.no_grad()
def likeness(V, X, F):
    """Parecido (intersección sobre unión) y sobrante del contorno en mm, entre la silueta de los puntos con ``F`` > 0 y la de cada foto de ``V``."""
    P, iou, bias = X[F > 0], [], []
    for T, sd, K in V:
        T, (H, W) = torch.tensor(T, dtype=torch.float32, device=X.device), sd.shape
        q = P @ T[:3, :3].T + T[:3, 3]
        u, v = (q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2]).round().long(), (q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]).round().long()
        ok = (u >= 0) & (v >= 0) & (u < W) & (v < H)
        m = torch.zeros(H, W, device=X.device)
        m[v[ok], u[ok]] = 1
        m = -torch.nn.functional.max_pool2d(-torch.nn.functional.max_pool2d(m[None, None], 3, 1, 1), 3, 1, 1)[0, 0] > 0      # cierra los poros de la grilla
        s = torch.tensor(sd, device=X.device)
        see = s < 500
        a, b = m & see, (s > 0) & see
        iou.append(float((a & b).sum() / (a | b).sum()))
        bias.append(float((a.sum() - b.sum()) / ((s.abs() < 1) & see).sum() * 2 * q[:, 2].median() / K[0, 0] * 1000))
    return float(np.mean(iou)), float(np.median(bias))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tool", type=Path)
    ap.add_argument("--voxel", type=float, default=0.0006)
    ap.add_argument("--tolera", type=float, help="fracción de fotos en contra que se admite por pasada (si no, se elige sola)")
    ap.add_argument("--margen-mm", type=float, help="engorda (+) o adelgaza (-) la forma (si no, se elige solo)")
    ap.add_argument("--fotos", type=int, default=400)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    t, u = time.time(), json.loads((a.tool / "union.json").read_text())
    col = yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text())[a.tool.name]["contorno"]
    V, test = {}, []
    for n, T in u["T"].items():
        v = list(views(a.tool / n, np.array(T), col))
        v = [v[i] for i in np.unique(np.linspace(0, len(v) - 1, min(a.fotos // len(u["T"]), len(v))).astype(int))]
        test += v[4::8]                                                     # estas no construyen: sirven para elegir y para medir
        V[n] = [x for i, x in enumerate(v) if i % 8 != 4]
    every = [x for v in V.values() for x in v]
    print(f"{' + '.join(str(len(v)) for v in V.values())} siluetas y {len(test)} aparte | {time.time() - t:.0f} s", flush=True)
    G = Grid((-0.02, -0.04, -0.22), (0.345, 0.295, -0.015), 0.003)
    F = field(every[::4], G.X, max(3, round(0.03 * len(every)))).reshape(*G.n).cpu().numpy()
    n, lab = cv2.connectedComponents((F > -1.5).any(2).astype(np.uint8))
    big = np.argmax([(lab == k).sum() for k in range(1, n)]) + 1
    I = np.argwhere((F > -1.5) & (lab == big)[..., None])
    lo, hi = G.lo + I.min(0) * G.v - 0.006, G.lo + (I.max(0) + 1) * G.v + 0.006
    G2 = Grid(lo, hi, a.voxel)
    # solo cerca de la forma: la jaula ocupa poco
    near = torch.nn.functional.max_pool3d(torch.tensor((F > -4.0).astype(np.float32), device=G2.dev)[None, None], 3, 1, 1)[0, 0] > 0
    i = ((G2.X - torch.tensor(G.lo, dtype=torch.float32, device=G2.dev)) / G.v).round().long()
    i = torch.stack([i[:, k].clamp(0, int(G.n[k]) - 1) for k in range(3)], 1)
    pick = torch.nonzero(near[i[:, 0], i[:, 1], i[:, 2]]).ravel()
    print(f"grilla {G2.n.tolist()}, {len(pick) / 1e6:.1f} de {len(G2.X) / 1e6:.1f} millones de puntos | {time.time() - t:.0f} s", flush=True)
    X, tols = G2.X[pick], [a.tolera] if a.tolera else [0.02, 0.04, 0.06, 0.08, 0.10]
    F = torch.full((len(tols), len(X)), 30.0, device=G2.dev)
    for n, v in V.items():
        M = np.linalg.inv(np.array(u["T"][n]))
        low = -(X @ torch.tensor(M[2, :3], dtype=torch.float32, device=G2.dev) + M[2, 3]) < col.get("apoyo_m", 0)
        ks = [max(2, round(x * len(v))) for x in tols]
        w = field(v, X, max(ks), every=True)[[k - 1 for k in ks]]
        if low.any():
            w[:, low] = torch.maximum(w[:, low], field(v, X[low], round(0.35 * len(v))))
        F = torch.minimum(F, w)
    marks = [a.margen_mm] if a.margen_mm is not None else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    score = {(x, m): likeness(test, X, f + m) for x, f in zip(tols, F) for m in marks}
    best = max(score, key=lambda k: score[k][0])
    for x in tols:
        print(f"  tolera {100 * x:.0f} %: " + "  ".join(f"{m:+.1f} mm {100 * score[x, m][0]:.1f} % ({score[x, m][1]:+.2f})" for m in marks), flush=True)
    print(f"elegido: tolera {100 * best[0]:.0f} %, margen {best[1]:+.1f} mm; parecido con las fotos aparte {100 * score[best][0]:.1f} %, contorno {score[best][1]:+.2f} mm | {time.time() - t:.0f} s", flush=True)
    out = torch.full((len(G2.X),), -5.0, device=G2.dev)
    out[pick] = F[tols.index(best[0])]
    F = -(out.reshape(*G2.n) + best[1]).cpu().numpy()
    P, tri = surface_nets(np.clip(F, -3, 3), G2.lo, a.voxel)
    out = a.out or a.tool / "malla_caras.ply"
    write_ply(out, P, tri)
    print(f"caja {np.round(1000 * (P.max(0) - P.min(0)), 1).tolist()} mm, {len(tri)} triángulos | {time.time() - t:.0f} s\nescrito {out}", flush=True)


if __name__ == "__main__":
    main()
