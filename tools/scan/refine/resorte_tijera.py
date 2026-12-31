#!/usr/bin/env python3
"""El resorte de la tijera de fruta como una hélice de alambre, con sus vueltas leídas en una foto casi desde arriba (2026-12-31).

    docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/resorte_tijera.py SALIDA

La profundidad lo ve como una banda plana y no ve entre las vueltas. En la foto 0 (cara 1, 81° de elevación), enderezada a 26 píxeles por mm, cada vuelta tiene un brillo arriba: eso da el paso, más
corto en los extremos; los bordes de la mancha dan el centro y el diámetro. La altura (11,4 mm, a mitad de los mangos) sale de leer dónde está el centro en ocho
fotos de costado de las dos caras: coinciden a 0,2 mm. Buscarla sola, por los bordes, engaña: el paso de las vueltas da otro máximo 3 mm más abajo.

Escribe ``resorte.ply`` (la hélice) y ``resorte_liso.ply`` (un tubo del mismo diámetro, para la forma de choque), cerradas, en el marco de ``refinado_v4`` (z sin bajar).
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator

A, B, Z = np.array([0.0026, 0.0429]), np.array([0.0250, -0.0029]), 0.0114     # extremos de la línea de la regla, en planta, y altura del centro (m)
X0, ESCALA, Y0 = 87.0, 26.0 * 1000, 260.0                                     # recorte: píxel de A, píxeles por metro, fila de la línea
BRILLOS = [100, 125, 150, 180, 230, 283, 338, 398, 462, 532, 606, 685, 766, 848, 931, 1006, 1076, 1138, 1195, 1245, 1289, 1328, 1365, 1395]     # uno por vuelta
BORDES = {150: (130, 320), 300: (150, 350), 500: (170, 400), 700: (178, 425), 900: (182, 415), 1100: (182, 385), 1300: (180, 365)}          # columna: (arriba, abajo)
ALAMBRE = 0.0012


def linea():
    e = (B - A) / np.linalg.norm(B - A)
    u = np.array([-e[1], e[0]])                                               # hacia las hojas: arriba en el recorte
    x = np.array(sorted(BORDES), float)
    y = np.array([BORDES[k] for k in sorted(BORDES)], float)
    s = (x - X0) / ESCALA
    centro = np.polynomial.Polynomial.fit(s, -(y.mean(1) - Y0) / ESCALA, 3)
    radio = np.polynomial.Polynomial.fit(s, (y[:, 1] - y[:, 0]) / 2 / ESCALA, 2)
    return e, u, centro, radio


def tubo(P, r, lados=10):
    """Malla cerrada de un alambre de radio ``r`` (constante o por punto) que sigue los puntos ``P``."""
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.cross(t, [0.0, 0.0, 1.0])
    k = np.linalg.norm(n, axis=1) < 0.2
    n[k] = np.cross(t[k], [1.0, 0.0, 0.0])
    n[0] /= np.linalg.norm(n[0])
    for i in range(1, len(P)):                                                # sin torsión
        n[i] = n[i - 1] - t[i] * (n[i - 1] @ t[i])
        n[i] /= np.linalg.norm(n[i])
    b = np.cross(t, n)
    a = np.linspace(0, 2 * np.pi, lados, endpoint=False)
    r = np.broadcast_to(np.asarray(r, float), len(P))
    V = (P[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * n[:, None] + np.sin(a)[None, :, None] * b[:, None])).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(lados), indexing="ij")
    i, j = i.ravel(), j.ravel()
    p, q, c, d = i * lados + j, i * lados + (j + 1) % lados, (i + 1) * lados + (j + 1) % lados, (i + 1) * lados + j
    m, k = len(V), np.arange(lados)
    F = np.r_[np.c_[p, q, c], np.c_[p, c, d], np.c_[np.full(lados, m), (k + 1) % lados, k], np.c_[np.full(lados, m + 1), m - lados + k, m - lados + (k + 1) % lados]]
    M = trimesh.Trimesh(np.r_[V, P[[0]], P[[-1]]], F, process=False)
    if M.volume < 0:
        M.invert()
    assert M.is_watertight
    return M


def piezas(z=Z):
    e, u, centro, radio = linea()
    vuelta = PchipInterpolator(np.arange(len(BRILLOS)), (np.array(BRILLOS, float) - X0) / ESCALA)
    v = np.linspace(0, len(BRILLOS) - 1, (len(BRILLOS) - 1) * 28)
    s, th = vuelta(v), 2 * np.pi * v + np.pi / 2                              # θ: 0 hacia las hojas, 90° arriba (el brillo), 180° hacia los mangos
    r = radio(s) - ALAMBRE / 2
    helice = np.c_[A + s[:, None] * e + (centro(s) + r * np.cos(th))[:, None] * u, z + r * np.sin(th)]
    s = np.linspace(s[0] - 0.001, s[-1] + 0.001, 60)
    return tubo(helice, ALAMBRE / 2), tubo(np.c_[A + s[:, None] * e + centro(s)[:, None] * u, np.full(len(s), z)], radio(s), 40)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for nombre, m in zip(("resorte", "resorte_liso"), piezas()):
        m.export(out / f"{nombre}.ply")
        print(nombre, "caja mm", (1000 * m.bounds).round(1).tolist(), "caras", len(m.faces))
