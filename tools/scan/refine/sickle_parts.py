#!/usr/bin/env python3
"""La hoz pieza por pieza: la hoja, una chapa de 2 mm con el contorno de la foto del teléfono; la virola y el mango, torneados (2026-12-31).

    docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/sickle_parts.py SALIDA

El contorno se separó del mantel por color (GrabCut) y se corrigió a mano cerca de la punta, donde la sombra se sumaba. La pose del teléfono es la que hace coincidir la silueta con ``refinado_v2``
(mediana 0,5 mm). La altura de la hoja y la del eje del mango son las de ese modelo, parejas. **Solo es lo que se ve**: el choque, la masa y el punto de sujeción siguen siendo los de ``refinado_v2``.
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from pruning_shears_parts import Zona, curva  # noqa: E402

C2, FISICA_DE = np.eye(4), "refinado_v2"
FOCAL, CENTRO = 2773.0, (895.5, 1999.5)
TELEFONO = None                                                                               # cámara -> herramienta (m): foto_telefono/camara.json
LOMO = [(277, 2308), (292, 2142), (278, 2044), (263, 1934), (248, 1800), (236, 1745), (228, 1681), (222, 1591), (222, 1513), (227, 1448), (234, 1400), (253, 1315), (272, 1255), (296, 1196), (323, 1143),
        (362, 1080), (403, 1026), (457, 966), (525, 907), (571, 874), (631, 837), (730, 791), (792, 769), (898, 743), (978, 732), (1042, 728), (1114, 728), (1210, 737), (1330, 761), (1457, 798)]
PUNTA = [(1457, 798), (1576, 880), (1659, 957), (1700, 1003), (1725, 1036)]
FILO = [(1725, 1036), (1680, 1019), (1642, 1004), (1617, 994), (1580, 987.5), (1530, 977), (1467, 956), (1398, 936), (1322, 921), (1233, 908), (1163, 896), (1096, 889), (1030, 886), (980, 890), (921, 898),
        (833, 922), (775, 947), (701, 978), (650, 1012), (575, 1070), (527, 1121), (487, 1178), (450, 1248), (423, 1311), (398, 1386), (383, 1450), (375, 1525), (374, 1600), (378, 1660), (396, 1749), (412, 1818),
        (423, 1880)]
TALON = [(423, 1880), (427, 1950), (429, 2056), (432, 2140), (438, 2160), (456, 2178), (466, 2203), (471, 2232), (467, 2262), (455, 2288), (446, 2309)]
DIENTES = 1790                                                                                # fila de la foto donde terminan, hacia el mango
# mango: x del centro en planta, y, radio (mm), de la punta al extremo; bordes leídos en la foto y puestos a la altura del eje
VIROLA = [(-44.6, 33.6, 9.25), (-45.6, 33.4, 9.4), (-49.5, 32.2, 9.8), (-53.6, 31.0, 10.2)]
MANGO = [(-53.2, 31.4, 10.7), (-54.4, 31.1, 11.5), (-57.5, 30.5, 12.4), (-60.5, 29.7, 12.75), (-64.2, 28.8, 12.85), (-73.7, 25.8, 12.55), (-87, 22.0, 12.2), (-102.0, 17.7, 11.9), (-114, 14.2, 11.7), (-125.1, 11.0, 11.65),
         (-134, 8.3, 11.75), (-141.0, 6.1, 11.95), (-148.8, 3.7, 12.75), (-155.4, 1.7, 13.2), (-158.8, 0.6, 13.3), (-160.9, 0.0, 13.2), (-161.6, -0.2, 12.6)]     # cortado derecho, con el canto apenas quebrado (fotos del escaneo)
SURCOS = (-64.2, -73.3, -102.4, -141.0, -148.3)                                               # x de los anillos quemados
ALTO_EJE = lambda x: 13.4 + 0.0205 * -(x + 82.3) / 0.95  # noqa: E731


def z_hoja(x, y):
    u, v = x / 100, y / 100
    return 11.67 + 1.81 * u + 2.68 * v - 0.12 * u * u - 0.80 * u * v + 0.33 * v * v


def tel(px):
    """De la foto a la superficie media de la hoja, en planta (mm)."""
    px = np.array(px, float)
    d = np.c_[(px - CENTRO) / FOCAL, np.ones(len(px))] @ TELEFONO[:3, :3].T
    z = np.full(len(px), 12.0)
    for _ in range(4):
        P = 1000 * TELEFONO[:3, 3] + d * ((z - 1000 * TELEFONO[2, 3]) / d[:, 2])[:, None]
        z = z_hoja(P[:, 0], P[:, 1]) + 1.0
    return P[:, :2]


def hoja():
    dentro = [q for q in FILO if q[1] < DIENTES or q[0] > 600]
    P = np.r_[curva(tel(LOMO), 0.12), curva(tel(PUNTA), 0.05)[1:], curva(np.r_[tel(FILO), tel(TALON)[1:]], 0.12)[1:]]
    P = np.r_[P, [P[-1] + [-6, -1.8]], [P[0] + [-6, -1.8]]]                                    # sigue dentro de la virola
    z = z_hoja(P[:, 0], P[:, 1])
    g = Zona(P, z.min() - 1.2, z.max() + 1.2, v=0.2)
    # el borde separado por color se lleva un poco de mantel: 0,3 mm menos; y los dientes, uno cada 1,5 mm
    d, m, E = g.dentro(P) + 0.3, z_hoja(g.x, g.y), curva(tel(dentro), 0.12, 0.15)
    from scipy.spatial import cKDTree
    lejos, i = cKDTree(E).query(np.c_[g.x.ravel(), g.y.ravel()], distance_upper_bound=2.5)
    s = np.r_[np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1)), 0, 0][np.minimum(i, len(E))]
    d = d + (0.45 * np.where(np.isfinite(lejos), np.abs(np.sin(np.pi * s / 1.5)), 0)).reshape(d.shape)
    F = g.chapa(d, m - 1.0, m + 1.0, 0.2, 0.2)
    b = 1.25 * np.clip(1 - g.linea(E) / 6.2, 0, 1)                      # la cara de los dientes baja hacia el filo
    F = np.maximum(F, (g.z - (m + 1.0 - b)[..., None]) * 0.97)
    return g.malla(F, 16000, 0.1)


def torneado(L, surcos=(), n=160, na=96):
    """Superficie de revolución alrededor del eje del mango, cerrada en los extremos."""
    from scipy.interpolate import PchipInterpolator
    L = np.array(sorted(L), float)
    y, r = np.polyfit(L[:, 0], L[:, 1], 1), PchipInterpolator(L[:, 0], L[:, 2])
    x = np.unique(np.concatenate([np.linspace(L[0, 0], L[-1, 0], n), L[0, 0] + 2.5 * (1 - np.cos(np.linspace(0, np.pi / 2, 12)))] + [s + np.linspace(-0.9, 0.9, 9) for s in surcos]))
    R = r(x) - sum(0.22 * np.exp(-((x - s) / 0.35) ** 2) for s in surcos) if surcos else r(x)
    e = np.array([1.0, y[0], -0.0205 / 0.95])
    e /= np.linalg.norm(e)
    a = np.cross(e, [0, 0, 1.0])
    a /= np.linalg.norm(a)
    b, t = np.cross(e, a), np.linspace(0, 2 * np.pi, na, endpoint=False)
    C = np.c_[x, np.polyval(y, x), ALTO_EJE(x)]
    V = (C[:, None] + R[:, None, None] * (np.cos(t)[None, :, None] * a + np.sin(t)[None, :, None] * b)).reshape(-1, 3)
    k, m = np.arange(na), len(x)
    F = [np.r_[np.c_[i * na + k, i * na + (k + 1) % na, (i + 1) * na + (k + 1) % na], np.c_[i * na + k, (i + 1) * na + (k + 1) % na, (i + 1) * na + k]] for i in range(m - 1)]
    V = np.r_[V, C[[0]], C[[-1]]]
    F += [np.c_[np.full(na, m * na), (k + 1) % na, k], np.c_[np.full(na, m * na + 1), (m - 1) * na + k, (m - 1) * na + (k + 1) % na]]
    F = np.concatenate(F)
    if np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() < 0:
        F = F[:, ::-1]
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(np.ascontiguousarray(F, np.int32)))


# assemble_parts.py
MATERIAL = {"hoja": "acero_hoz", "virola": "virola", "mango": "madera"}
# el extremo del mango: en el escaneo tenía pegado el papel de un ArUco, y su dibujo no sirve. Madera cortada, con el agujero de la espiga
_PUNTA, _EJE = np.array([-161.6, -0.2, ALTO_EJE(-161.6)]), np.array([1.0, 0.2915, -0.0216]) / np.linalg.norm([1.0, 0.2915, -0.0216])
_largo = lambda X: (X - _PUNTA) @ _EJE  # noqa: E731                                          # mm desde el extremo, a lo largo del mango
ZONAS = [("mango", "madera_lisa", lambda X, N: _largo(X) < 3.0), ("mango", "testa", lambda X, N: _largo(X) < 0.6),
         ("mango", "negro", lambda X, N: (_largo(X) < 0.3) & (np.linalg.norm(np.cross(X - _PUNTA, _EJE), axis=1) < 1.6))]


def main():
    global TELEFONO
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    TELEFONO = np.array(json.loads((HERE.parents[2] / "datasets/scans/hoz/foto_telefono/camara.json").read_text())["T_herramienta_camara"])
    for n, m in (("hoja", hoja()), ("virola", torneado(VIROLA, n=24)), ("mango", torneado(MANGO, SURCOS))):
        m.scale(0.001, (0, 0, 0))
        m.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out / f"{n}.ply"), m)
        c = 1000 * np.r_[m.get_min_bound(), m.get_max_bound()]
        print(json.dumps({"pieza": n, "caja_mm": c.round(1).tolist(), "caras": len(m.triangles)}), flush=True)


if __name__ == "__main__":
    main()
