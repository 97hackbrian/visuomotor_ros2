#!/usr/bin/env python3
"""Las chapas de la tijera de fruta como lo que son: dos hojas de 2 mm que siguen en una lengüeta, los mangos de chapa doblada que las abrazan, el perno y los remaches (2026-12-31).

    docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/fruit_shears_parts.py datasets/scans/tijera_fruta/piezas SALIDA

Con materiales de verdad, el niquelado mostraba como abolladuras las ondas de medio milímetro que deja la profundidad. Aquí cada contorno está leído en la foto 0 de la cara 1, enderezada al plano
z = 11,4 mm con 20 píxeles por mm (la misma de ``chapas_tijera.py``), y cada altura es la de la profundidad, pareja. El filo de cada hoja es el de ``hojas_tijera.py``. Los mangos son los de ese
directorio (``mangos_tijera.py``), cortados derechos donde termina el plástico; la correa y el resorte no cambian.
**Solo es lo que se ve**: la forma de choque, la bisagra y el punto de sujeción siguen siendo los de ``refinado_v6`` (``articular_tijera.py``). Marco de ``refinado_v4``.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from pruning_shears_parts import Zona, curva  # noqa: E402

C2 = np.eye(4)
PERNO, REMACHES = (43.2, 33.3), {"a": (32.7, 14.8), "b": (22.5, 38.0)}                          # (x, y) en mm
# (y, x) en mm, en el orden del borde. La mitad A lleva el mango derecho y pasa por arriba; la B, el izquierdo
MANGO_A = [(16.6, 41.2), (14.8, 41.9), (13, 42.2), (10, 42.0), (5, 41.0), (0, 39.8), (-4, 38.0), (-7.5, 35.2), (-10.5, 31.5), (-12.7, 28.6), (-13.6, 26.6), (-13.6, 23.6), (-10.0, 17.0), (-6.8, 15.9), (-5.5, 17.4),
           (-4.9, 20.5), (-4.6, 23.0), (-2, 25.0), (0.3, 27.5), (2.5, 29.8), (4.3, 30.7), (7.5, 30.0), (10, 28.6), (12.6, 26.9), (14.3, 26.3), (16, 27.0), (18, 28.6), (20, 31.0), (21.5, 33.1), (22.3, 34.5)]
MANGO_B = [(46.1, 28.3), (43, 28.4), (40, 28.4), (36.5, 28.4), (34.8, 27.8), (33.7, 26.5), (33.2, 24.5), (33.1, 22), (33.5, 20), (35.2, 18.0), (40, 16.2), (43.2, 14.7), (43.8, 13.2), (43.8, 9), (44.2, 4),
           (42.8, 0), (41.9, -3.4), (44, -6.4), (51.5, -5.2), (53.8, -1.6), (55.2, 4), (56, 10), (54.2, 16), (51, 21.7), (48, 26.2)]
# de la hoja, lo que hay alrededor del perno y la lengüeta que entra en el mango; el resto lo siguen los filos
LENGUA_A = [(47, 48.7), (45, 46.2), (40, 40.2), (38, 38.0), (36, 36.4), (34, 35.5), (32, 35.0), (30, 35.0), (28, 35.6), (26, 36.2), (24.3, 35.8), (22.6, 34.4), (20.5, 31.8), (18, 29.5), (14, 28.8), (11, 32),
            (11.5, 37), (16.4, 41.3), (20.7, 43.9), (24, 45.8), (27, 47.9), (30, 50.2), (32.5, 52.0)]
LENGUA_B = [(26.6, 48.0), (26.9, 42), (28, 36.5), (31, 33.6), (33, 32.4), (34.2, 30.4), (34.6, 28.0), (35, 24), (37, 19.5), (42, 21.5), (45.5, 28.6), (43.8, 31.6), (41.6, 34.8), (40.0, 38.6), (39.6, 43), (39.4, 48.0)]
JUNTA = {"a": ((-14.3, 28.0), (-5.0, 16.3)), "b": ((55.2, -0.9), (41.0, -3.7))}                # donde termina el plástico
ESPESOR = 2.0
Z = {"a": (12.35, 11.35), "b": (10.25, 11.05)}                                                  # plano medio de cada hoja: en el perno y en el remache


def xy(L):
    return np.array([(x, y) for y, x in L], float)


def filos(lado):
    """Los dos bordes de la hoja desde 14 mm del perno hasta la punta (mm), cuál corta, y la altura de su plano medio según la distancia al perno."""
    from hojas_tijera import CAMARA, EJE, HOJAS
    h = HOJAS[{"a": "izq", "b": "der"}[lado]]
    K, T = CAMARA["K"], np.array(CAMARA["T"])
    C, L = T[:3, 3], np.linalg.norm(np.array(h["punta"]) - EJE)
    e = (np.array(h["punta"]) - EJE) / L
    w, co = np.array([-e[1], e[0]]), np.polyfit([0.012, L / 2 + 0.004, L], np.array(h["z"]) / 1000, 2)
    B = {}
    for q in "ab":
        P = np.array(h[q], float)
        d = np.c_[(P[:, 0] - K[2]) / K[0], (P[:, 1] - K[3]) / K[1], np.ones(len(P))] @ T[:3, :3].T
        X = C + d * ((0.009 - C[2]) / d[:, 2])[:, None]
        for _ in range(4):
            X = C + d * ((np.polyval(co, (X[:, :2] - EJE) @ e) - C[2]) / d[:, 2])[:, None]
        s, v = (X[:, :2] - EJE) @ e, (X[:, :2] - EJE) @ w
        f = np.poly1d(np.polyfit(s[1:], v[1:], 5))
        t = np.linspace(0.016, s.max() - 0.0004, 40)
        B[q] = 1000 * (EJE + t[:, None] * e + f(t)[:, None] * w)
    return B, h["filo"], e, lambda s: 1000 * np.polyval(co, np.asarray(s) / 1000), h["bisel_arriba"]


def hoja(lado):
    """Una chapa de 2 mm de la punta al remache: plana alrededor del perno, con un doblez de un milímetro hacia la lengüeta, y la cara del filo pulida en un bisel ancho."""
    B, filo, e, z_hoja, arriba = filos(lado)
    L = xy({"a": LENGUA_A, "b": LENGUA_B}[lado])
    # del final de la lengüeta por un borde hasta la punta y de vuelta por el otro
    ida, vuelta = sorted((B["a"], B["b"]), key=lambda q: np.linalg.norm(q[0] - L[-1]))
    P = np.r_[curva(np.r_[vuelta[:3][::-1], L, ida[:3]], 0.05), ida[3:], vuelta[::-1][:-3]]
    g = Zona(P, 4.5, 15.0)
    p, r = np.array(PERNO), np.array(REMACHES[lado])
    t = ((g.x - p[0]) * (r - p)[0] + (g.y - p[1]) * (r - p)[1]) / ((r - p) ** 2).sum()           # 0 en el perno, 1 en el remache
    s = (g.x - p[0]) * e[0] + (g.y - p[1]) * e[1]                                              # mm hacia la punta
    paso = lambda q: np.clip(q, 0, 1) ** 2 * (3 - 2 * np.clip(q, 0, 1))  # noqa: E731
    z = Z[lado][0] + (Z[lado][1] - Z[lado][0]) * paso((t - 0.36) / 0.24)
    k = paso((s - 5) / 24)
    z = z * (1 - k) + z_hoja(np.maximum(s, 12.0)) * k
    d = g.dentro(P)
    F = g.chapa(d, z - ESPESOR / 2, z + ESPESOR / 2, 0.2, 0.2)
    b = 1.35 * np.clip(1 - g.linea(B[filo]) / 3.7, 0, 1) * paso((s - 7.6) / 1.6)                 # el bisel: 3,7 mm de ancho en la foto del teléfono
    F = np.maximum(F, ((g.z - (z + ESPESOR / 2 - b)[..., None]) if arriba else ((z - ESPESOR / 2 + b)[..., None] - g.z)) * 0.95)
    return g.malla(F, 11000)


def plastico(lado, viejo):
    """El mango de ``mangos_tijera.py`` más su comienzo, cortado derecho en la junta con el metal."""
    m = o3d.io.read_triangle_mesh(str(viejo))
    V = 1000 * np.asarray(m.vertices)
    j0, j1 = xy(JUNTA[lado])
    t = np.array([-(j1 - j0)[1], (j1 - j0)[0]]) / np.linalg.norm(j1 - j0)                        # hacia el mango
    if (V[:, :2].mean(0) - j0) @ t < 0:
        t = -t
    s = (V[:, :2] - j0) @ t
    k = (s > 6.5) & (s < 9.5)
    fuera = 0.6 * (j0 - j1) / np.linalg.norm(j0 - j1)
    from scipy.spatial import ConvexHull
    Q = np.r_[[j0 + fuera - 1.5 * t], [j1 - fuera - 1.5 * t], V[k][:, :2]]
    Q = Q[ConvexHull(Q).vertices]
    g = Zona(np.r_[V[:, :2], Q], V[:, 2].min() - 1, V[:, 2].max() + 1, v=0.3)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(np.asarray(m.triangles).astype(np.uint32)))
    X = np.stack(np.broadcast_arrays(g.x[..., None], g.y[..., None], g.z), -1).astype(np.float32)
    F = sc.compute_signed_distance(o3d.core.Tensor(X), nsamples=5).numpy()
    zz = V[k][:, 2]
    medio = (Z[lado][1] + 0.35 + (zz.min() + zz.max()) / 2) / 2
    R, a = 3.9, g.dentro(Q)[..., None]
    A, B = a + R, np.abs(g.z - medio) - 4.75 + R
    cuello = np.minimum(np.maximum(A, B), 0) + np.hypot(np.maximum(A, 0), np.maximum(B, 0)) - R
    h = np.clip(0.5 + 0.5 * (cuello - F) / 1.6, 0, 1)                                          # unión suave
    F = cuello * (1 - h) + F * h - 1.6 * h * (1 - h)
    F = np.maximum(F, -((g.x - j0[0]) * t[0] + (g.y - j0[1]) * t[1])[..., None])
    return g.malla(F, 14000, 0.3)


def mango(lado):
    """La chapa doblada: plana alrededor del remache y cada vez más gruesa y redonda hacia el plástico."""
    P = curva(xy({"a": MANGO_A, "b": MANGO_B}[lado]), 0.06, cerrada=True)
    g = Zona(P, 3.0, 19.0, v=0.25)
    r = np.array(REMACHES[lado])
    fin = np.array({"a": (22.5, -10.5), "b": (-2.0, 48.5)}[lado])
    t = ((g.x - r[0]) * (fin - r)[0] + (g.y - r[1]) * (fin - r)[1]) / np.linalg.norm(fin - r)                         # mm desde el remache hacia el plástico
    k = np.clip((t - 5.0) / 17.0, 0, 1)
    k = k * k * (3 - 2 * k)
    medio, alto = Z[lado][1] + 0.35 * k, 2.05 + 1.75 * k                                       # de 4,1 a 7,6 mm de alto
    radio = 0.45 + 2.9 * k
    d, R = g.dentro(P), radio[..., None]
    a, b = d[..., None] + R, np.abs(g.z - medio[..., None]) - alto[..., None] + R
    F = np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - R
    return g.malla(F, 14000, 0.45)


def boton(c, radio, z0, z1, borde=0.35, caras=900):
    P = np.array(c) + (radio + 0.2) * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    g = Zona(P, z0, z1, v=0.12)
    q = np.hypot(g.x - c[0], g.y - c[1])
    return g.malla(g.chapa(q - radio, z0, z1, borde, borde), caras)


def main():
    viejas, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for n in ("correa", "resorte"):
        shutil.copy(viejas / f"{n}.ply", out / f"{n}.ply")
    nuevas = {"hoja_a": hoja("a"), "hoja_b": hoja("b"), "chapa_a": mango("a"), "chapa_b": mango("b"), "mango_a": plastico("a", viejas / "mango_der.ply"), "mango_b": plastico("b", viejas / "mango_izq.ply")}
    # perno: cabeza lisa arriba; abajo, la remachada, dentro de su arandela oscura
    nuevas["perno_a"] = boton(PERNO, 2.9, 11.0, Z["a"][0] + 1.0 + 0.55, 0.5)
    nuevas["arandela_b"] = boton(PERNO, 4.05, Z["b"][0] - 1.0 - 0.35, 10.5, 0.3)
    nuevas["perno_b"] = boton(PERNO, 3.0, Z["b"][0] - 1.0 - 0.60, 10.5, 0.4)
    for l in "ab":
        z = Z[l][1]
        nuevas[f"remache_{l}"] = boton(REMACHES[l], 2.65, z - 2.05 - 0.22, z + 2.05 + 0.22, 0.2)
    for n, m in nuevas.items():
        m.scale(0.001, (0, 0, 0))
        m.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out / f"{n}.ply"), m)
        c = 1000 * np.r_[m.get_min_bound(), m.get_max_bound()]
        print(json.dumps({"pieza": n, "caja_mm": c.round(1).tolist(), "caras": len(m.triangles)}), flush=True)


# assemble_parts.py: qué piezas giran con el mango derecho, y de qué es cada una
MITAD_A = ("hoja_a", "chapa_a", "mango_a", "perno_a", "remache_a")
MATERIAL = {"hoja_a": "inoxidable", "hoja_b": "inoxidable", "chapa_a": "niquelado", "chapa_b": "niquelado", "perno_a": "acero_claro", "perno_b": "acero_claro", "arandela_b": "negro", "remache_a": "acero_claro",
            "remache_b": "acero_claro", "mango_a": "naranja", "mango_b": "naranja", "correa": "cuero", "resorte": "alambre"}

if __name__ == "__main__":
    main()
