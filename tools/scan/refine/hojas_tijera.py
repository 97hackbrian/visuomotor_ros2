#!/usr/bin/env python3
"""Las dos hojas de la tijera de fruta como placas curvas de 2 mm (calibre), con los filos leídos en una foto tomada casi desde arriba (2026-12-31).

    docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/hojas_tijera.py SALIDA

La profundidad de la D435i casi no ve una chapa de 2 mm: faltaban 5 mm de punta y los bordes ondulaban. Aquí la planta de cada filo sale de la foto 389 (77° de elevación), donde se
distingue a ojo del tablero; cada píxel fija un rayo. Lo que ese rayo no dice es la altura: es una curva suave entre el eje y la punta, buscada con otras 50 fotos de las dos caras
(donde el contorno proyectado cae sobre bordes de verdad). Las puntas dan (80,7; 72,0; 7,2) y (97,8; 35,9; 7,0) mm; trianguladas aparte, (80,8; 71,9; 6,7) y (97,8; 35,8; 6,6).

Escribe ``hoja_izq.ply`` y ``hoja_der.ply``, cerradas, en el marco de ``tijera_fruta/refinado_v4`` (z sin bajar). Llegan hasta debajo del eje para unirse con el cuerpo.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

# cámara de la foto 389 (cara 1), en el recorte de 1000 px de foto_vs_modelo.py: K = fx, fy, cx, cy; T = cámara -> herramienta
CAMARA = {"K": [1698.0211, 1697.2298, 176.0872, 372.1503],
    "T": [[0.4277524, -0.8839164, 0.1889965, -0.0601342],
          [-0.9026989, -0.4285009, 0.0390095, 0.0670629],
          [0.0465041, -0.1872933, -0.9812026, 0.3192731],
          [0.0000000, 0.0000000, 0.0000000, 1.0000000]]}
EJE = np.array([0.0426, 0.0329])                                          # centro del eje, en planta (m)
ESPESOR, BISEL_ANCHO, BISEL_ALTO = 0.0020, 0.0022, 0.0013
HOJAS = {
    # a: lado izquierdo en la foto; b: lado derecho; z: altura (mm) a 12 mm del eje, a la mitad y en la punta; punta en planta (m); filo: el lado que corta; arriba: el bisel mira a la cara 1
    "izq": dict(punta=(0.0808, 0.0719), z=(11.5, 11.0, 7.2), filo="b", bisel_arriba=True, aparta=0.0005,
                a=[(386.7, 24.7), (383.8, 30), (387.5, 40), (391.7, 50), (395.5, 60), (400, 70), (404.2, 80), (408, 90), (411.7, 100), (413.8, 110), (415.4, 120), (418.6, 132), (421.7, 142.5), (426, 150),
                   (428.7, 160), (431.3, 170), (433.6, 180), (436.5, 190), (439.6, 200), (442.6, 210), (445.6, 220), (448.5, 230), (451.3, 240), (454.2, 250)],
                b=[(386.7, 24.7), (391.3, 30), (400, 40), (406.6, 50), (413.2, 60), (420.2, 70), (427.3, 80), (433.8, 90), (439.7, 100), (445.6, 110), (450.8, 120), (456.5, 130), (462.5, 140), (469, 150),
                   (474.4, 160), (480.3, 170), (486.2, 180), (491.8, 190), (497.5, 200), (503.5, 210), (510, 220), (517, 231), (529, 250)]),
    "der": dict(punta=(0.0978, 0.0358), z=(11.0, 10.0, 6.95), filo="a", bisel_arriba=False, aparta=-0.0008,
                a=[(587.5, 29.2), (583.8, 30.5), (580, 40), (575.2, 50), (570.8, 60), (566.2, 70), (561.6, 80), (556.6, 90), (550.3, 100), (544, 110), (538.7, 120), (533.8, 130), (528, 140), (521.6, 150),
                   (515.9, 160), (510.6, 170), (506.1, 180), (501.7, 190), (497, 200), (492.5, 210), (488, 220), (483.5, 230), (479, 240)],
                b=[(587.5, 29.2), (591.2, 32), (591.2, 40), (590, 50), (588.5, 60), (586.2, 70), (583.6, 80), (581.3, 90), (579.1, 100), (576.8, 110), (574.5, 120), (572.2, 130), (569.8, 140), (567.2, 150),
                   (564.7, 160), (562.3, 170), (559.7, 180), (556.8, 190), (553.8, 200), (551.4, 210), (548.9, 220), (546.2, 230), (543.5, 240), (540.8, 250)])}


def placa(h, n=90):
    """Malla cerrada de una hoja: secciones de seis puntos a lo largo de ella, con el bisel del lado que corta."""
    K, T = CAMARA["K"], np.array(CAMARA["T"])
    C, L = T[:3, 3], np.linalg.norm(np.array(h["punta"]) - EJE)
    e = (np.array(h["punta"]) - EJE) / L
    w, co = np.array([-e[1], e[0]]), np.polyfit([0.012, L / 2 + 0.004, L], np.array(h["z"]) / 1000, 2)
    lados = {}
    for q in "ab":
        P = np.array(h[q], float)
        d = np.c_[(P[:, 0] - K[2]) / K[0], (P[:, 1] - K[3]) / K[1], np.ones(len(P))] @ T[:3, :3].T
        X = C + d * ((0.009 - C[2]) / d[:, 2])[:, None]
        for _ in range(4):                                                 # el punto del rayo que está a la altura de la hoja en ese lugar
            X = C + d * ((np.polyval(co, (X[:, :2] - EJE) @ e) - C[2]) / d[:, 2])[:, None]
        s, v = (X[:, :2] - EJE) @ e, (X[:, :2] - EJE) @ w
        lados[q] = (s, np.poly1d(np.polyfit(s[1:], v[1:], 5)))             # una curva suave: la lectura tiene ±0,3 mm
    s1, s0 = max(lados[q][0].max() for q in "ab"), max(lados[q][0].min() for q in "ab")
    S = s0 + (s1 - s0) * np.sin(np.linspace(0, np.pi / 2, n))              # más secciones cerca de la punta
    v = {q: f(S) for q, (_, f) in lados.items()}
    # la punta redondeada de ~0,8 mm: los dos lados se juntan en el último milímetro
    m, k = (v["a"] + v["b"]) / 2, np.sqrt(np.clip((s1 - S) / 0.0010, 0.02, 1))
    ancho = np.maximum(np.abs(v["b"] - v["a"]), 0.0009) * k
    lado = np.sign(np.median(v[h["filo"]] - m))                             # hacia qué lado está el filo
    z = np.polyval(co, S) + h["aparta"] * np.clip((0.030 - S) / 0.018, 0, 1)  # cerca del eje una hoja pasa sobre la otra
    lejos, filo = m - lado * ancho / 2, m + lado * ancho / 2
    b = np.minimum(BISEL_ANCHO, 0.6 * ancho)
    t, r = ESPESOR / 2, np.minimum(BISEL_ALTO, BISEL_ALTO * ancho / 0.004)
    arriba, abajo = (r, 0 * r) if h["bisel_arriba"] else (0 * r, r)
    sec = [(lejos, z + t), (filo - lado * b, z + t), (filo, z + t - arriba), (filo, z - t + abajo), (filo - lado * b, z - t), (lejos, z - t)]
    A = np.stack([np.c_[EJE + S[:, None] * e + q[:, None] * w, zz] for q, zz in sec], 1)     # (n, 6, 3)
    V, c, F = A.reshape(-1, 3), A.shape[1], []
    for i in range(n - 1):
        for j in range(c):
            p, q, r_, u = i * c + j, i * c + (j + 1) % c, (i + 1) * c + (j + 1) % c, (i + 1) * c + j
            F += [[p, q, r_], [p, r_, u]]
    F += [[0, j + 1, j] for j in range(1, c - 1)] + [[(n - 1) * c, (n - 1) * c + j, (n - 1) * c + j + 1] for j in range(1, c - 1)]
    M = trimesh.Trimesh(V, np.array(F), process=False)
    if M.volume < 0:
        M.invert()
    assert M.is_watertight
    return M


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for k, h in HOJAS.items():
        m = placa(h)
        m.export(out / f"hoja_{k}.ply")
        print(json.dumps({"hoja": k, "caja_mm": (1000 * m.bounds).round(1).tolist(), "volumen_mm3": round(1e9 * m.volume)}))


if __name__ == "__main__":
    main()
