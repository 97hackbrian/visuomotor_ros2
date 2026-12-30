#!/usr/bin/env python3
"""Forma de una herramienta hecha de una chapa y un mango redondo (la hoz), con los espesores medidos con el calibre (idea del usuario, 2026-12-30).

Las dos caras tienen el mismo contorno, así que cada una completa a la otra: el borde es el promedio de los dos y, donde una no se vio bien (el filo contra el rollo
blanco), manda la que hay. La chapa es una lámina de espesor constante que sigue el plano medio entre las dos caras. El mango es un sólido de revolución: su eje sale de
las dos caras y su radio, del ancho visto desde arriba, llevado al diámetro medido. Hace falta ``union.json`` (unir_plana.py).

    docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/scan/refine/lamina_mango.py datasets/scans/hoz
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
from scipy.ndimage import gaussian_filter1d, map_coordinates

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from caras import biggest, clean_map, surface_nets, write_ply  # noqa: E402
from depth_color import AREA  # noqa: E402

V = 0.0005                                                                  # celda (m)


def blur(img, w, s):
    """Promedio suave de ``img`` donde ``w`` > 0."""
    w = w.astype(np.float32)
    return cv2.GaussianBlur(np.where(w > 0, img, 0).astype(np.float32), (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-6)


def other_face(M, T):
    """Mapa de la otra cara llevado a la grilla de la primera."""
    i, j = np.nonzero(np.isfinite(M))
    P = np.c_[AREA[0][0] + (i + 0.5) * V, AREA[0][1] + (j + 0.5) * V, M[i, j]] @ T[:3, :3].T + T[:3, 3]
    a, b = ((P[:, 0] - AREA[0][0]) / V).astype(int), ((P[:, 1] - AREA[0][1]) / V).astype(int)
    k = (a >= 0) & (b >= 0) & (a < M.shape[0]) & (b < M.shape[1])
    s, w = np.zeros(M.shape, np.float32), np.zeros(M.shape, np.float32)
    np.add.at(s, (a[k], b[k]), P[k, 2])
    np.add.at(w, (a[k], b[k]), 1)
    full = cv2.morphologyEx((w > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    return np.where(full, blur(s / np.maximum(w, 1), w, 0.8), np.nan)


def signed(m):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)) * V


def smooth_side(P, edge, keep_mm=40.0, knot_mm=42.0):
    """Un lado del contorno de la hoja (celdas, de la punta hacia el mango) como curva suave: spline cúbica con ajuste robusto. Lo que sobresale deja de contar enseguida
    (los restos del rollo donde apoyaba solo agregan material) y lo que falta, menos. Los últimos ``keep_mm``, junto al mango, quedan como están: ahí la chapa tiene
    escalones de verdad. ``edge``: distancia al borde, positiva adentro."""
    from scipy.interpolate import LSQUnivariateSpline
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] * V * 1000
    s, i = np.unique(s, return_index=True)
    P, w, end = P[i].astype(float), np.ones(len(i)), s[-1] - keep_mm
    k = np.arange(knot_mm * 0.5, s[-1] - 5, knot_mm)
    w[s < 3] = 5                                                             # la punta no se mueve
    for _ in range(25):
        Q = np.stack([LSQUnivariateSpline(s, P[:, a], k, w=np.sqrt(w))(s) for a in (0, 1)], 1)
        n = np.gradient(Q, axis=0)
        r = np.abs(((P - Q) * np.c_[-n[:, 1], n[:, 0]]).sum(1) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)) * V * 1000
        out = map_coordinates(edge, Q.T, order=1) > 0                       # la curva pasa por adentro: el contorno crudo sobresale
        w = np.where(s < 3, 5, 1 / (1 + (r / np.where(out, 0.25, 0.9)) ** 2) ** 2)
    f = np.clip((s - end) / 10, 0, 1)[:, None]
    return Q * (1 - f) + P * f, float(np.percentile(r[s < end], 95)), float(r[s < end].max())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tool", type=Path)
    ap.add_argument("--borde-mm", type=float, default=0.8, help="lo que el mapa de alturas recorta de cada borde (el filtro de saltos de profundidad)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    t, conf = time.time(), yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text())[a.tool.name]
    u, blade_mm, handle_mm = json.loads((a.tool / "union.json").read_text()), conf["hoja_mm"][-1], conf["mango_mm"]
    (na,), (nb,) = u["caras"]
    with ThreadPoolExecutor(2) as ex:
        A, B = [m for m, _ in ex.map(lambda n: clean_map(a.tool / n, V, conf.get("tacos")), (na, nb))]
    za, zb = A, other_face(B, np.array(u["T"][nb]))
    sa, sb = signed(np.isfinite(za)), signed(np.isfinite(zb))
    both, thick = np.isfinite(za) & np.isfinite(zb), np.nan_to_num(zb - za)

    # mango: lo grueso. Eje en planta y en altura, y radio según el ancho
    m = cv2.morphologyEx((both & (thick > 0.008)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = lab == 1 + st[1:, 4].argmax()
    I = np.argwhere(m)
    c, (w, E) = I.mean(0), np.linalg.eigh(np.cov(I.T))
    d = E[:, 1] * np.sign((np.argwhere(sa > 0).mean(0) - c) @ -E[:, 1])      # del lado de la hoja hacia la punta del mango
    e = np.array([-d[1], d[0]])
    s = np.arange(-260, 261)                                                # posiciones a lo largo del eje (celdas de 0,5 mm)
    off = np.arange(-60, 61)
    L = c + s[:, None, None] * d + off[None, :, None] * e
    prof = np.maximum(*[map_coordinates(x, [L[..., 0], L[..., 1]], order=1, cval=-1) for x in (sa, sb)]) > 0
    ctr, half = np.full(len(s), np.nan), np.full(len(s), np.nan)
    for k in range(len(s)):
        q = off[prof[k] & (np.abs(off) < 45)]
        if len(q) > 4:
            ctr[k], half[k] = (q.max() + q.min()) / 2, (q.max() - q.min() + 1) / 2
    th = map_coordinates(np.where(both, thick, 0), [L[:, 60, 0], L[:, 60, 1]], order=1)
    on = np.isfinite(half) & (th > 0.008)
    k0, k1 = np.nonzero(on)[0][[0, -1]]
    body = np.zeros(len(s), bool)
    body[k0 + 40:k1 - 12] = True                                            # sin la virola ni el canto
    line = np.polyfit(s[body], ctr[body], 1)
    mid0 = np.where(both, (np.nan_to_num(za) + np.nan_to_num(zb)) / 2, 0)
    zc = map_coordinates(mid0, [L[:, 60, 0], L[:, 60, 1]], order=1)
    zline = np.polyfit(s[body], zc[body], 1)
    r = gaussian_filter1d(np.interp(s, s[np.isfinite(half)], half[np.isfinite(half)]) * V, 3)
    scale = handle_mm / 2000 / np.median(r[body])
    print(f"mango: {(k1 - k0) * V * 1000:.0f} mm de largo; diámetro visto {2000 * np.median(r[body]):.1f} mm (de {2000 * r[body].min():.1f} a {2000 * r[body].max():.1f}) y espesor {1000 * np.median(th[body]):.1f}; "
          f"se lleva a {handle_mm:g} mm (x {scale:.3f})", flush=True)
    r *= scale

    # chapa: contorno de las dos caras juntas, plano medio y espesor constante
    ok = np.maximum(sa, sb) > 0
    edge = np.where((sa > -0.004) & (sb > -0.004), (sa + sb) / 2, np.maximum(sa, sb)) + a.borde_mm / 1000
    slim = cv2.dilate((cv2.distanceTransform((edge > 0).astype(np.uint8), cv2.DIST_L2, 5) * V > 0.0045).astype(np.uint8), np.ones((25, 25), np.uint8)) == 0
    soft = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 0.0025 / V)
    edge = np.where(slim, edge, soft)                                       # borde parejo, salvo en la punta, que se acortaría
    n, lab, st, _ = cv2.connectedComponentsWithStats((edge > 0).astype(np.uint8))
    edge = np.where((edge > 0) & (lab != 1 + st[1:, 4].argmax()), -0.001, edge)
    # cada lado de la hoja, de la punta al mango, como curva suave
    cs, _ = cv2.findContours((edge > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    K = max(cs, key=len)[:, 0][:, ::-1].astype(float)
    along = (K - c) @ d
    free = along < s[k0] - 2                                                 # lo que no es mango ni virola
    K = np.roll(K, -np.nonzero(~free)[0][0], 0)
    along, free = (K - c) @ d, (K - c) @ d < s[k0] - 2
    run = np.nonzero(free)[0]
    run = run[(run >= run[0]) & (run <= run[-1])]
    C = K[run[0]:run[-1] + 1]
    base = (C[0] + C[-1]) / 2
    walk = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    mitad = (walk > 0.35 * walk[-1]) & (walk < 0.65 * walk[-1])              # la punta: lo más agudo cerca de la mitad del recorrido
    a1, a2 = [np.stack([np.interp(walk + o, walk, C[:, q]) for q in (0, 1)], 1) - C for o in (-16, 16)]
    cosang = (a1 * a2).sum(1) / np.maximum(np.linalg.norm(a1, axis=1) * np.linalg.norm(a2, axis=1), 1e-9)
    tip = int(np.where(mitad, cosang, -2).argmax())
    q1, p1, m1 = smooth_side(C[tip::-1], edge)
    q2, p2, m2 = smooth_side(C[tip:], edge)
    print(f"filo y lomo como curvas: {1000 * V * walk[tip]:.0f} y {1000 * V * (walk[-1] - walk[tip]):.0f} mm; se apartaban hasta {m1:.1f} y {m2:.1f} mm (95 %: {p1:.1f} y {p2:.1f})", flush=True)
    poly = np.vstack([q1[::-1], q2[1:], [base + 30 * d]])
    fine = np.zeros(edge.shape, np.uint8)
    cv2.fillPoly(fine, [np.round(poly[:, ::-1] * 16).astype(np.int32)], 1, shift=4)
    keep = (edge > 0) & ((np.indices(edge.shape).transpose(1, 2, 0) - c) @ d > s[k0] - 2)
    fine = ((fine > 0) | keep).astype(np.uint8)
    edge = (cv2.distanceTransform(fine, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - fine, cv2.DIST_L2, 5)) * V
    one = np.where(both, mid0, np.where(np.isfinite(za), np.nan_to_num(za) + blade_mm / 2000, np.where(np.isfinite(zb), np.nan_to_num(zb) - blade_mm / 2000, 0)))
    mid = np.zeros(za.shape, np.float32)
    ww = np.zeros(za.shape, np.float32)
    flat = ok & ~(cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (sa + sb > 0.001)
    for sg, k in ((0.0035, 1.0), (0.010, 1e-4), (0.030, 1e-8)):
        mid += k * cv2.GaussianBlur(np.where(flat, one, 0).astype(np.float32), (0, 0), sg / V)
        ww += k * cv2.GaussianBlur(flat.astype(np.float32), (0, 0), sg / V)
    mid /= np.maximum(ww, 1e-14)

    # sólido en una grilla: distancia con signo (mm), negativa adentro
    zs = np.nanpercentile(np.r_[za[both], zb[both]], [0.1, 99.9])
    z = np.arange(zs[0] - 0.006, zs[1] + 0.006, V)
    i, j = np.nonzero(edge > -0.006)
    i0, i1, j0, j1 = i.min() - 14, i.max() + 15, j.min() - 14, j.max() + 15
    ed, md = edge[i0:i1, j0:j1, None], mid[i0:i1, j0:j1, None]
    half_b = np.clip(0.0003 + 0.6 * ed, 0, blade_mm / 2000)
    X, Y = np.meshgrid(np.arange(i0, i1) + 0.0, np.arange(j0, j1) + 0.0, indexing="ij")
    ax = (X - c[0]) * d[0] + (Y - c[1]) * d[1]                               # posición a lo largo del mango
    lat = ((X - c[0]) * e[0] + (Y - c[1]) * e[1] - np.polyval(line, ax)) * V
    rad = np.interp(ax, s, r)
    cap = np.maximum(s[k0] - ax, ax - s[k1] - 0.003 / V) * V                # tapas planas; la pieza de unión, pegada en la punta, tapaba los últimos 3 mm
    blade = np.maximum(np.abs(z - md) - half_b, -ed)
    blade = np.where((ax > s[k0] + 30)[..., None], 0.01, blade)             # la espiga queda dentro del mango
    handle = np.maximum(np.sqrt(lat[..., None] ** 2 + (z - np.polyval(zline, ax)[..., None]) ** 2) - rad[..., None], cap[..., None])
    F = np.clip(1000 * np.minimum(blade, handle), -3, 3).astype(np.float32)
    F[[0, -1]], F[:, [0, -1]], F[:, :, [0, -1]] = 3, 3, 3
    P, tri = surface_nets(biggest(F), np.array([AREA[0][0] + (i0 + 0.5) * V, AREA[0][1] + (j0 + 0.5) * V, z[0]]), V)
    out = a.out or a.tool / "malla_caras.ply"
    write_ply(out, P, tri)
    print(f"caja {np.round(1000 * (P.max(0) - P.min(0)), 1).tolist()} mm, {len(tri)} triángulos | {time.time() - t:.0f} s\nescrito {out}", flush=True)


if __name__ == "__main__":
    main()
