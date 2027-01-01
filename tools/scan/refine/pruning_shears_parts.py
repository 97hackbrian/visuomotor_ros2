#!/usr/bin/env python3
"""La tijera de poda pieza por pieza, cada una como lo que es: chapas con su espesor, una hoja con filo, una tuerca dentada, un resorte de voluta y dos mangos (2026-12-31).

    docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/pruning_shears_parts.py SALIDA [pieza …]

La profundidad de la D435i redondeaba los bordes 3 o 4 mm y juntaba todo en una sola piel. Aquí cada contorno está leído en una foto: la cara 1, en una del teléfono (0,09 mm por píxel); la cara 2, en la
foto 97 de su primera pasada. La pose del teléfono sale de seis detalles triangulados con el escaneo (tornillos, eje, puntas) y del contorno rojo: quedan a 0,4 mm o menos, y con la distancia focal
libre da la misma de fábrica. Las alturas son las de la profundidad, corregidas con el calibre (2,54 mm la hoja oscura, 7,40 el gancho) y con lo triangulado. Las dos caras estaban bien unidas en planta
(menos de 0,5 mm) y torcidas 0,6°: ``C2`` lo corrige.

Cada pieza es una distancia con signo en una grilla fina y sale como malla cerrada, con sus normales, en mm y en el marco de ``tijera_poda/refinado_v9``. Las palancas y la traba giran: están donde
las muestra el teléfono, que es la foto que las pinta.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy import ndimage as nd
from scipy.interpolate import UnivariateSpline

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]

# cámara del teléfono -> herramienta (m), y la de la foto 97 de la cara 2 (su centro, mm, antes de C2)
FOCAL, CENTRO = 2773.0, (895.5, 1999.5)
TELEFONO = np.array([[-0.062242, -0.997566, 0.031418, 0.022657], [-0.998058, 0.06229, 0.000571, -0.007467], [-0.002527, -0.031322, -0.999506, 0.255828], [0, 0, 0, 1.0]])
CAMARA_2, PLANO_2 = np.array([-22.69, 47.19, -386.49]), 9.5
C2 = np.array([[0.99992, 0.00698, 0.0106, 0.09], [-0.00698, 0.99998, 0.0, -0.25], [-0.0106, -0.00007, 0.99994, -0.27], [0, 0, 0, 1.0]])            # mm
EJE = np.array([23.9, -7.5])                                                                  # el eje, en planta


def tel(px, z):
    """Puntos de la foto del teléfono (px) en el plano z (mm) -> planta (mm)."""
    px = np.array(px, float)
    d = np.c_[(px - CENTRO) / FOCAL, np.ones(len(px))] @ TELEFONO[:3, :3].T
    return (1000 * TELEFONO[:3, 3] + d * ((z - 1000 * TELEFONO[2, 3]) / d[:, 2])[:, None])[:, :2]


def rec(L, x0, y0):
    """Lecturas en un recorte ampliado tres veces con esquina en (x0, y0)."""
    return [(x0 + c / 3, y0 + r / 3) for c, r in L]


def abajo(L, z):
    """Lecturas (y, x) de la foto de la cara 2, enderezada al plano ``PLANO_2`` -> planta (mm) de lo que está a la altura z."""
    q = np.array([(x, y, PLANO_2) for y, x in L], float)
    d = q - CAMARA_2
    p = CAMARA_2 + d * ((z + 0.27 + 0.0106 * q[:, 0] - CAMARA_2[2]) / d[:, 2])[:, None]
    return (p @ C2[:3, :3].T + C2[:3, 3])[:, :2]


def curva(P, suave=0.08, paso=0.3, cerrada=False):
    """Línea suave por los puntos leídos: la lectura tiene ±0,1 mm."""
    P = np.asarray(P, float)
    if cerrada:
        n = len(P)
        P = np.r_[P[-4:], P, P[:5]]
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    f = [UnivariateSpline(t, P[:, i], k=3, s=len(t) * suave ** 2) for i in (0, 1)]
    a, b = (t[4], t[4 + n]) if cerrada else (0, t[-1])
    s = np.linspace(a, b, max(8, int((b - a) / paso)), endpoint=not cerrada)
    return np.c_[f[0](s), f[1](s)]


class Zona:
    """Grilla de una pieza (mm) y distancias en planta."""

    def __init__(self, P, z0, z1, v=0.2, margen=1.2):
        self.v, self.lo = v, np.r_[np.min(P, 0) - margen, z0 - margen]
        self.n = np.ceil((np.r_[np.max(P, 0) + margen, z1 + margen] - self.lo) / v).astype(int) + 1
        x, y, z = (self.lo[i] + v * np.arange(self.n[i]) for i in range(3))
        self.x, self.y = np.meshgrid(x, y, indexing="ij")
        self.z = z[None, None]

    def _raster(self, P, cerrado=True, f=4):
        im = np.zeros((self.n[0] * f, self.n[1] * f), np.uint8)
        q = np.round((((np.asarray(P) - self.lo[:2]) / self.v * f + (f - 1) / 2)[:, ::-1]) * 16).astype(np.int32)
        cv2.fillPoly(im, [q], 1, shift=4) if cerrado else cv2.polylines(im, [q], False, 1, 1, cv2.LINE_8, 4)
        return im, f

    def _media(self, d, f):
        return d.reshape(self.n[0], f, self.n[1], f).mean((1, 3)) * self.v / f

    def dentro(self, P):
        """Distancia con signo al polígono (negativa adentro)."""
        im, f = self._raster(P)
        return self._media(cv2.distanceTransform(1 - im, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - cv2.distanceTransform(im, cv2.DIST_L2, cv2.DIST_MASK_PRECISE), f)

    def linea(self, P):
        """Distancia a una línea abierta."""
        im, f = self._raster(P, False)
        return self._media(cv2.distanceTransform(1 - im, cv2.DIST_L2, cv2.DIST_MASK_PRECISE), f)

    def semiplano(self, a, b):
        """Distancia con signo a la recta a-b: positiva a la izquierda de a -> b."""
        t = (np.array(b, float) - a) / np.linalg.norm(np.array(b, float) - a)
        return (self.y - a[1]) * t[0] - (self.x - a[0]) * t[1]

    def chapa(self, d, z0, z1, r0=0.5, r1=0.5):
        """Chapa de contorno ``d`` entre las alturas z0 y z1 (números o mapas), con los cantos de abajo y de arriba redondeados."""
        z0, z1 = (np.broadcast_to(np.asarray(q, float), d.shape)[..., None] for q in (z0, z1))
        arriba = self.z > (z0 + z1) / 2
        r = np.where(arriba, r1, r0)
        a, b = d[..., None] + r, np.where(arriba, self.z - z1, z0 - self.z) + r
        return np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - r

    def malla(self, F, caras=None, alisa=0.0):
        """Superficie F = 0 con las normales del campo, aligerada donde es plana."""
        from forma_por_fotos import malla_de
        F = nd.gaussian_filter(F, alisa / self.v) if alisa else F
        m = malla_de(F.astype(np.float32), self.lo, self.v)
        if caras and len(m.triangles) > caras:
            m = m.simplify_quadric_decimation(caras)
            m.remove_degenerate_triangles()
            m.remove_unreferenced_vertices()
        V = (np.asarray(m.vertices) - self.lo) / self.v
        N = np.stack([nd.map_coordinates(np.gradient(F, axis=i), V.T, order=1, mode="nearest") for i in range(3)], 1)
        m.vertex_normals = o3d.utility.Vector3dVector(N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9))
        return m


def poli(M, x, y, c):
    return sum(k * M[0] ** i * M[1] ** j for (i, j), k in c.items())


# ------------------------------------------------------------------------------------------------------------- alturas (mm)

# la cara de arriba del aluminio: polinomio de la profundidad cruda en u = (x - 45) / 45, v = y / 30, más lo que la cámara la hunde
ALUMINIO = {(0, 0): 10.284, (0, 1): 11.344, (0, 2): -16.589, (1, 0): -14.65, (1, 1): 47.194, (1, 2): -18.903, (2, 0): -15.02, (2, 1): 5.289, (2, 2): -11.41, (3, 0): 12.526, (3, 1): -9.499, (4, 0): 1.219}


def z_aluminio(x, y):
    """A lo largo del gancho; cerca del eje, plana."""
    k = np.clip((x - 34) / 10, 0, 1)
    k = k * k * (3 - 2 * k)
    h = np.interp(x, [30, 40, 50, 60, 65, 70, 75, 80, 84, 88, 92], [14.3, 14.3, 14.2, 13.8, 13.5, 13.0, 12.4, 11.4, 10.5, 9.4, 8.6])
    return 14.3 * (1 - k) + k * h


def z_acero(x):
    """La cara de abajo de la contrahoja."""
    return np.minimum(6.9 - 0.0233 * (x - 45), 7.0)


def z_hoja(x):
    """La cara de arriba de la hoja oscura."""
    return 6.7 + 0.019 * (x - 43)


ACERO, HOJA, FILO = 2.4, 2.54, 0.62                                                          # espesores (calibre) y lo que queda en el filo
Z_BRAZO, Z_PLACA, Z_TRINQUETE, Z_TUERCA, Z_PALANCA = 0.3, 16.9, 17.5, 20.1, 16.4
# altura cruda de la profundidad a lo largo de cada mango: x, arriba, abajo; el plástico rojo brillante se ve 1,8 mm hundido (comprobar_puntos.py)
HUNDIDO, Z_JUNTA = 1.8, {"izq": 14.8, "der": 15.1}
ALTOS = {"izq": [(8, 12.4, 2.1), (2, 12.4, 2.1), (-4, 12.3, 2.1), (-10, 12.3, 2.3), (-16, 12.4, 2.4), (-22, 12.6, 2.5), (-28, 12.8, 2.5), (-34, 12.7, 2.6), (-40, 12.8, 2.8), (-46, 13.0, 3.0), (-52, 13.3, 3.0),
                 (-58, 13.3, 3.1), (-64, 13.0, 3.4), (-70, 12.9, 3.7), (-76, 12.6, 4.1), (-82, 12.2, 4.6), (-90, 11.6, 5.2)],
         "der": [(8, 13.3, 2.0), (2, 13.2, 2.0), (-4, 13.2, 2.2), (-10, 13.4, 2.3), (-16, 13.7, 2.2), (-22, 13.9, 2.2), (-28, 14.0, 2.4), (-34, 14.1, 2.5), (-40, 14.2, 2.8), (-46, 14.2, 3.0), (-52, 14.1, 3.3),
                 (-58, 14.1, 3.5), (-64, 14.1, 3.6), (-70, 14.0, 3.8), (-76, 14.0, 4.1), (-82, 13.8, 4.4), (-94, 13.2, 5.2)]}

# ---------------------------------------------------------------------------------------- contornos en la foto del teléfono (cara 1)

ACERO_DENTRO = rec([(570, 45), (615, 60), (635, 90), (635, 130), (625, 175), (608, 230), (595, 285), (580, 350), (568, 420), (558, 490), (552, 560), (550, 630), (550, 690), (552, 760), (556, 830), (563, 900),
                    (572, 970), (585, 1040), (602, 1110), (622, 1180), (645, 1250), (675, 1320), (708, 1390), (750, 1460), (800, 1525), (850, 1580), (905, 1635), (960, 1675), (1020, 1705), (1085, 1730),
                    (1150, 1750), (1229, 1768)], 490, 1310)
GANCHO_FUERA = rec([(530, 52), (490, 70), (470, 100), (440, 135), (405, 190), (375, 235), (340, 290), (305, 355), (275, 415), (245, 490), (218, 560), (198, 630), (175, 710), (158, 780), (145, 860), (135, 940),
                    (130, 1020), (131, 1100), (137, 1180), (148, 1260), (162, 1330), (182, 1410), (207, 1490), (237, 1570), (272, 1640), (315, 1715), (360, 1785), (410, 1850), (460, 1910), (495, 1950)], 490, 1310)
ALU_DENTRO = rec([(500, 106), (528, 113), (545, 130), (550, 160), (545, 210), (530, 270), (518, 330), (508, 400), (498, 470), (487, 560), (480, 650), (478, 740), (480, 830), (490, 920), (505, 1000), (525, 1080),
                  (550, 1160), (590, 1240), (640, 1320), (690, 1400), (740, 1480), (790, 1550), (838, 1607), (890, 1655), (950, 1692), (1010, 1719), (1090, 1744), (1229, 1772)], 490, 1310)
A_ARRIBA = rec([(600, 0), (650, 20), (710, 55), (770, 95), (830, 140), (880, 190), (930, 245), (980, 295), (1030, 340), (1080, 390), (1140, 445), (1200, 490), (1270, 540), (1340, 590), (1410, 640), (1455, 680)], 740, 1910)
A_ABAJO = rec([(950, 1240), (900, 1180), (850, 1110), (800, 1050), (745, 985), (710, 970), (640, 967), (540, 972), (470, 965), (400, 950), (330, 930), (270, 912), (225, 895)], 740, 1910)
A_IZQ = [(808, 2206), (790, 2183), (773, 2160), (756, 2137), (740, 2110), (728, 2088), (720, 2066), (703, 2030), (680, 1993), (655, 1960)]
PLACA = rec([(540, 72), (450, 78), (380, 100), (310, 140), (240, 200), (180, 270), (135, 350), (105, 440), (95, 540), (102, 640), (125, 740), (160, 830), (205, 900), (235, 905), (290, 860), (350, 822), (375, 825),
             (430, 855), (480, 885), (540, 903), (700, 930), (860, 955), (1020, 980), (1130, 995), (1210, 985), (1270, 945), (1310, 890), (1332, 820), (1325, 750), (1295, 690), (1250, 632), (1190, 575), (1110, 490),
             (1020, 395), (930, 305), (850, 225), (780, 160), (700, 110), (620, 80)], 740, 1910)
TRINQUETE = rec([(835, 510), (1000, 565), (1130, 620), (1240, 632), (1295, 690), (1325, 750), (1332, 820), (1310, 890), (1270, 945), (1210, 985), (1130, 990), (1020, 960), (900, 905), (740, 865), (722, 850),
                 (735, 825), (775, 805), (765, 760), (730, 735), (735, 715), (800, 700), (815, 680), (805, 630), (780, 600), (850, 575), (855, 550), (832, 525)], 740, 1910)
PALANCA = rec([(455, 188), (480, 195), (520, 230), (570, 275), (620, 305), (660, 312), (710, 298), (780, 295), (850, 315), (900, 350), (940, 400), (955, 450), (962, 540), (980, 590), (1020, 635), (1090, 690),
               (1160, 765), (1230, 845), (1300, 910), (1365, 975), (1395, 1015), (1398, 1060), (1375, 1115), (1335, 1148), (1290, 1140), (1230, 1115), (1120, 1075), (1030, 1030), (960, 980), (880, 930), (800, 875),
               (720, 810), (640, 730), (570, 650), (520, 580), (470, 505), (420, 430), (380, 360), (362, 320), (370, 290), (400, 240), (430, 200)], 480, 2090)
FILO_HOJA = rec([(1290, 46), (1240, 42), (1190, 48), (1130, 60), (1060, 75), (1000, 92), (930, 120), (860, 145), (790, 175), (720, 205), (660, 245), (600, 285), (540, 330), (480, 380), (420, 435), (360, 505),
                 (300, 575), (255, 640), (215, 715), (175, 790), (140, 870), (115, 950), (95, 1020), (75, 1100), (62, 1180), (60, 1270), (65, 1340)], 860, 1410)
LOMO_HOJA = rec([(1290, 46), (1310, 60), (1312, 90), (1290, 140), (1255, 225), (1215, 335), (1170, 440), (1120, 560), (1080, 660), (1035, 760), (990, 870), (950, 970), (905, 1085), (860, 1200), (820, 1310),
                 (780, 1440), (740, 1560), (700, 1700), (660, 1830)], 860, 1410)
HOMBRO_B = [(718, 2083), (735, 2115), (750, 2145), (770, 2172), (792, 2195), (812, 2208), (826, 2234), (828, 2252), (825, 2270), (821, 2290), (814, 2305), (796, 2330), (772, 2350), (745, 2358), (715, 2362),
            (670, 2338), (625, 2298), (590, 2258), (568, 2222), (580, 2205), (600, 2188), (640, 2152), (660, 2133), (700, 2097)]                       # entra 2 o 3 mm en el mango
MANGO = {"izq": [(579, 2207), (564, 2208), (536, 2225), (511, 2244), (501, 2259), (500, 2280), (510, 2353), (520, 2426), (521, 2460), (518, 2481), (508, 2513), (487, 2562), (465, 2613), (454, 2654), (447, 2694),
                 (430, 2755), (419, 2779), (398, 2820), (376, 2860), (356, 2920), (342, 2972), (318, 3016), (290, 3052), (263, 3085), (244, 3113), (220, 3156), (190, 3223), (172, 3252), (147, 3282), (117, 3311),
                 (88, 3338), (67, 3363), (62, 3378), (63, 3396), (69, 3414), (79, 3423), (94, 3424), (116, 3420), (138, 3411), (167, 3394), (200, 3368), (241, 3330), (292, 3271), (336, 3207), (380, 3141),
                 (434, 3051), (497, 2933), (546, 2825), (589, 2713), (616, 2630), (643, 2546), (662, 2499), (664, 2466), (669, 2420), (676, 2389), (687, 2375), (707, 2365), (726, 2361)],
         "der": [(1093, 2320), (1123, 2317), (1137, 2319), (1149, 2328), (1162, 2345), (1177, 2377), (1187, 2444), (1202, 2468), (1218, 2491), (1249, 2551), (1280, 2611), (1336, 2701), (1406, 2797), (1461, 2880),
                 (1509, 2986), (1533, 3043), (1556, 3108), (1596, 3239), (1624, 3307), (1640, 3334), (1659, 3353), (1682, 3365), (1701, 3365), (1713, 3355), (1720, 3336), (1721, 3302), (1717, 3269), (1702, 3196),
                 (1685, 3136), (1636, 2994), (1601, 2911), (1549, 2807), (1505, 2730), (1446, 2634), (1387, 2538), (1352, 2474), (1330, 2427), (1315, 2382), (1308, 2342), (1306, 2297), (1308, 2213), (1304, 2194),
                 (1290, 2176), (1261, 2152), (1241, 2138), (1228, 2137)]}
JUNTA = {"izq": ((579, 2206), (716, 2356)), "der": ((1227, 2137), (1070, 2322))}               # donde termina el plástico
ESPIRAS = {"arriba": [(662, 2432), (690, 2430), (725, 2429), (760, 2428), (793, 2427), (830, 2427), (870, 2428), (930, 2428), (985, 2426), (1020, 2420), (1055, 2414), (1090, 2408), (1125, 2402), (1160, 2397), (1190, 2393)],
           "abajo": [(662, 2496), (690, 2499), (725, 2505), (760, 2513), (793, 2521), (830, 2528), (880, 2532), (930, 2531), (985, 2524), (1020, 2516), (1055, 2507), (1090, 2497), (1125, 2486), (1160, 2475), (1195, 2464)]}

# --------------------------------------------------------------------------------------- contornos en la foto de la cara 2: (y, x) en mm

BRAZO_B = [(-31.0, 47), (-30.5, 50), (-29.5, 52), (-28, 53), (-26.5, 52.5), (-25, 51), (-23.5, 49), (-22, 46.7), (-20, 44.3), (-18, 42.6), (-16, 41.4), (-14, 40.5), (-12, 39.7), (-10, 39.0), (-8, 38.3), (-6, 37.6),
           (-4, 36.9), (-2, 36.0), (0, 34.8), (2, 33.0), (4, 30.5), (5.5, 28), (7, 26), (8.5, 24), (10, 22.3), (12, 20.5), (14, 19.2), (16, 18), (18, 16.4), (20, 14.9), (21.3, 14.2), (22.8, 11.8), (19.5, 8.6), (14.5, 4.6),
           (9.5, 1.7), (5.5, 0.7), (4.0, 0.6), (3, 2.0), (2, 5), (1, 8.5), (0.2, 10.8), (-0.5, 11.8), (-2, 12.2), (-4, 12.3), (-8, 12.2), (-12, 12.4), (-15, 13.2), (-17.5, 14.4), (-19.5, 16.3), (-21, 18.3), (-22.2, 20.8), (-23, 23.5),
           (-23.8, 26.2), (-24.5, 29), (-25.5, 32), (-26.8, 35), (-28, 38.5), (-29.3, 42), (-30.5, 45)]
HOMBRO_A = [(-37, 17), (-34, 19.5), (-30, 23.0), (-27.5, 25.2), (-26, 26), (-25.2, 25), (-25, 22.5), (-24, 20), (-22.8, 17), (-21, 14), (-19, 11), (-17.2, 9.0), (-17, 7.8), (-18, 5.5), (-20, 2.5), (-21.5, 1.0),
            (-23, 1.4), (-26.5, 2.8), (-31, 5.8), (-35, 9.8), (-38.4, 14.2)]
VACIADO = [(-41.5, 68.3), (-36, 66), (-32, 63.5), (-28, 60), (-25, 56.5), (-23, 52.5), (-22.2, 50), (-20, 45.2), (-16, 42.5), (-12, 41.3), (-8, 41.3), (-6.0, 42.0)]             # donde empieza el vaciado hacia el filo
REMACHES = [((17.4, 63.6), 2.05), ((12.3, 44.4), 2.2)]
TORNILLO_HOJA, TORNILLO_TRINQUETE, TORNILLO_PALANCA = (1067.3, 1847.3), (1116, 2168), (731.7, 2243)
AGUJERO, PERNO, R_PERNO = (-25.2, 44.8), (-9.35, 24.45), 5.8
LENGUA = [(4.5, 0.3), (6.4, -0.3), (10.2, -0.2), (12.6, -0.9), (14.5, -2.6), (15.9, -4.5)]     # el plástico bajo la palanca: solo se ve desde la cara 2


# ------------------------------------------------------------------------------------------------------------------------- piezas


def gancho():
    """Mitad A, aluminio: del hombro derecho al gancho, por encima de todo."""
    fuera = tel([(656.7, 1345.5), (645, 1352), (632, 1366), (620, 1381)] + GANCHO_FUERA[6:], 11.0)
    dentro = tel(ALU_DENTRO, 11.0)
    P = np.r_[curva(np.r_[dentro, tel(A_ARRIBA, 12.8)[1:]]), tel([(1250, 2166), (1214, 2216), (1160, 2274), (1112, 2306), (1076, 2321)], 12.5), curva(tel(A_ABAJO[::1], 12)), curva(np.r_[tel(A_IZQ, 12), fuera[::-1][1:]])]
    g = Zona(P, 6, 15.5)
    d = g.dentro(P)
    # sobre la contrahoja, y alrededor del eje hasta la hoja de abajo
    # el gancho se afina hacia la punta con una cara inclinada del lado de adentro
    e = g.linea(dentro)
    cae = np.clip((g.x - 52) / 30, 0, 1) * np.clip(1 - e / 7.5, 0, 1) * 2.6
    techo = np.maximum(z_aluminio(g.x, g.y) - cae, z_acero(g.x) + ACERO + 1.0)
    F = g.chapa(d, z_acero(g.x) + ACERO - 0.3, techo, 0.3, 1.1)
    return g.malla(F, 15000, 0.15)


def contrahoja():
    """La chapa de acero remachada bajo el gancho."""
    raiz = [(-6.5, 37.0), (0, 31.0), (6.0, 25.0), (9.2, 24.6)]
    P = np.r_[curva(tel(ACERO_DENTRO, 8.0)), abajo(raiz, 8.0), curva(tel(GANCHO_FUERA[::-1], 8.0))]
    g = Zona(P, 4.5, 10.5)
    d, z = g.dentro(P), z_acero(g.x)
    F = g.chapa(d, z, z + ACERO, 0.25, 0.25)
    e = g.linea(curva(tel(ACERO_DENTRO, 8.0)))                                                 # filo: bisel de 1 mm hacia abajo
    F = np.maximum(F, ((z + 0.8 * np.clip(1 - e / 1.1, 0, 1))[..., None] - g.z) * 0.8)
    return g.malla(F, 5000)


def hoja():
    """La hoja oscura: 2,54 mm en el lomo y vaciada por abajo hasta el filo. Sigue como un disco alrededor del eje."""
    filo, lomo = curva(tel(FILO_HOJA, 6.8)), curva(tel(LOMO_HOJA, 6.8), 0.1)
    a = np.radians(np.linspace(5, 262, 100))                                                  # la raíz: 16,4 mm hacia el gancho, donde se ve; hacia los mangos, 12,6 y no asoma
    disco = EJE + (16.4 - 3.8 * np.clip((np.degrees(a) - 95) / 30, 0, 1))[:, None] * np.c_[np.cos(a), np.sin(a)]
    P = np.r_[filo, disco, lomo[::-1]]
    g = Zona(P, 2.5, 9.0, v=0.15)
    d, z = np.minimum(g.dentro(P), np.hypot(g.x - EJE[0], g.y - EJE[1]) - 12.6), z_hoja(g.x)
    F = g.chapa(d, z - HOJA, z, 0.12, 0.12)
    e, b = g.linea(filo), g.linea(curva(abajo(VACIADO, 4.4)))
    lado = g.dentro(np.r_[filo, abajo(VACIADO, 4.4)[::-1]]) < 0                                # entre el filo y la línea del vaciado
    esp = np.where(lado, FILO + (HOJA - FILO) * np.clip(e / np.maximum(e + b, 1e-3), 0, 1), HOJA)
    F = np.maximum(F, (z - esp)[..., None] - g.z)
    F = np.maximum(F, (g.z - (z - 0.27 * np.clip(1 - e / 1.2, 0, 1))[..., None]) * 0.95)        # el asentado del filo, por arriba
    q = tel([TORNILLO_HOJA], 6.8)[0]
    F = np.maximum(F, -np.maximum((np.hypot(g.x - q[0], g.y - q[1]) - 3.38)[..., None], (z - 0.7)[..., None] - g.z))        # el hueco donde va el tornillo
    return g.malla(F, 13000)


def brazo_b():
    """Mitad B, aluminio: el brazo de abajo, del hombro izquierdo a la hoja oscura."""
    P = curva(abajo(BRAZO_B, 0.6), 0.12, cerrada=True)
    g = Zona(P, -1, 7)
    piso = Z_BRAZO + np.clip(g.x - 45.5, 0, None) * 0.42                                       # la punta sube
    techo = np.where(g.x > 30, z_hoja(g.x) - HOJA + 0.3, 6.2)
    F, q = g.chapa(g.dentro(P), piso, techo, 0.9, 0.3), abajo([AGUJERO], 0.4)[0]
    F = np.maximum(F, -np.maximum((np.hypot(g.x - q[0], g.y - q[1]) - 1.72)[..., None], g.z - 2.6))                       # por donde asoma el tornillo de la hoja
    return g.malla(F, 8000, 0.1)


def hombro_b():
    """El cuerpo de la mitad B donde nace su mango: más alto que el brazo."""
    P = curva(tel(HOMBRO_B, 13.0), 0.1, cerrada=True)
    g = Zona(P, 0.5, 15)
    return g.malla(g.chapa(g.dentro(P), 1.2, 14.0, 0.6, 0.6), 4000, 0.12)


def hombro_a():
    """El cuerpo de la mitad A donde nace su mango: baja hasta el nivel del brazo B."""
    P = curva(abajo(HOMBRO_A, 0.8), 0.1, cerrada=True)
    g = Zona(P, -0.5, 13)
    return g.malla(g.chapa(g.dentro(P), 0.6, 12.0, 0.8, 0.3), 3500, 0.12)


def placa():
    P = curva(tel(PLACA, Z_PLACA), 0.06, cerrada=True)
    g = Zona(P, 13, 18)
    return g.malla(g.chapa(g.dentro(P), 13.8, Z_PLACA, 0.2, 0.55), 5000)


def trinquete():
    P = tel(TRINQUETE, Z_TRINQUETE)
    P = curva(P, 0.03, 0.15, cerrada=True)
    g = Zona(P, 16, 18.5, v=0.15)
    return g.malla(g.chapa(g.dentro(P), 16.4, Z_TRINQUETE, 0.15, 0.3), 4500)


def tuerca():
    """Corona de 20 dientes, el cuerpo con dos planos, el chaflán claro y la punta del perno hundida."""
    c = tel([(905.5, 2076)], 18.0)[0]
    a = np.linspace(0, 2 * np.pi, 20 * 24, endpoint=False)
    fase = (a * 20 / (2 * np.pi) + 0.35) % 1
    r = 8.25 + 1.2 * np.clip(1 - np.abs(fase - 0.5) / 0.32, 0, 1) ** 0.7
    corona = c + r[:, None] * np.c_[np.cos(a), np.sin(a)]
    g = Zona(corona, 15.5, 21.5, v=0.15)
    d, q = g.dentro(corona), np.hypot(g.x - c[0], g.y - c[1])
    F = g.chapa(d, 16.4, 18.3, 0.15, 0.3)
    giro = np.radians(38)                                                                    # los dos planos, como en la foto
    plano = np.abs((g.x - c[0]) * np.cos(giro) + (g.y - c[1]) * np.sin(giro)) - 6.2
    alto = np.interp(q, [0, 4.7, 7.6], [Z_TUERCA, Z_TUERCA, 18.7])
    F = np.minimum(F, g.chapa(np.maximum(q - 7.5, plano), 16.4, alto, 0.15, 0.4))
    F = np.maximum(F, -np.maximum((q - 3.9)[..., None], (Z_TUERCA - 1.3) - g.z))               # el hueco del centro
    F = np.minimum(F, g.chapa(q - 2.6, 16.4, Z_TUERCA - 0.35, 0.1, 0.35))
    return g.malla(F, 10000)


def disco(centro, radio, z0, z1, r1=0.15, r0=0.1, caras=700, cruz=None):
    """``cruz``: grados que está girada la ranura en cruz."""
    P = np.array(centro) + radio * np.c_[np.cos(np.linspace(0, 2 * np.pi, 90, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 90, endpoint=False))]
    g = Zona(P, z0, z1, v=0.12)
    x, y = g.x - centro[0], g.y - centro[1]
    F = g.chapa(np.hypot(x, y) - radio, z0, z1, r0, r1)
    if cruz is not None:
        a = np.radians(cruz)
        u, v = np.abs(x * np.cos(a) + y * np.sin(a)), np.abs(y * np.cos(a) - x * np.sin(a))
        ala = np.minimum(np.maximum(u - 0.55 * radio, v - 0.62), np.maximum(v - 0.55 * radio, u - 0.62))
        F = np.maximum(F, -np.maximum(ala[..., None], (z1 - 1.0) - g.z + 0.8 * (np.hypot(u, v) / radio)[..., None]))        # más honda en el centro
    return g.malla(F, caras)


def tornillos():
    """Los dos negros de arriba, enrasados."""
    return [disco(tel([TORNILLO_TRINQUETE], Z_TRINQUETE)[0], 3.72, 15.5, Z_TRINQUETE + 0.1, 0.35, caras=2600, cruz=8), disco(tel([TORNILLO_PALANCA], Z_PALANCA)[0], 3.95, 14.0, Z_PALANCA + 0.1, 0.35, caras=2600, cruz=-26)]


def tornillo_hoja():
    c = tel([TORNILLO_HOJA], 6.8)[0]
    return disco(c, 3.05, 5.0, float(z_hoja(c[0])) + 0.05, 0.2, caras=2600, cruz=42)


def remaches():
    return [disco(abajo([p], 6.7)[0], r, float(z_acero(p[1])) - 0.12, 8.0, 0.1, 0.15) for p, r in REMACHES]


def perno():
    """La cabeza redonda del perno, del lado de abajo, con su hexágono hundido."""
    c = abajo([PERNO], 0.3)[0]
    P = c + (R_PERNO + 0.3) * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    g = Zona(P, -2.0, 1.5, v=0.15)
    q = np.hypot(g.x - c[0], g.y - c[1])
    piso = -1.35 + 1.45 * np.clip(q / R_PERNO, 0, 1.2) ** 3.0
    F = np.maximum(g.chapa(q - R_PERNO, piso, 1.2, 0.15, 0.1), -1e3)
    hexa = np.max([np.abs((g.x - c[0]) * np.cos(t) + (g.y - c[1]) * np.sin(t)) for t in np.radians([10, 70, 130])], 0) - 1.55
    return g.malla(np.maximum(F, -np.maximum(hexa[..., None], g.z - 0.2)), 3000)


def palanca():
    """La traba: una placa con la cola gruesa y redondeada, que pasa por encima del resorte."""
    P = curva(tel(PALANCA, Z_PALANCA), 0.06, cerrada=True)
    g = Zona(P, 11.5, 18.5)
    d = g.dentro(P)
    eje, punta = tel([(732, 2243)], Z_PALANCA)[0], tel([(915, 2440)], Z_PALANCA)[0]
    s = np.clip(((g.x - eje[0]) * (punta - eje)[0] + (g.y - eje[1]) * (punta - eje)[1]) / ((punta - eje) ** 2).sum(), 0, 1)      # 0 en el tornillo, 1 en la punta
    k = np.clip((s - 0.25) / 0.45, 0, 1)
    k = k * k * (3 - 2 * k)
    r = 0.45 + 2.0 * k
    zt, zb = Z_PALANCA + 0.9 * k, 13.8 - 0.4 * k
    a, b = d[..., None] + r[..., None], np.where(g.z > ((zt + zb) / 2)[..., None], g.z - zt[..., None], zb[..., None] - g.z) + r[..., None]
    F = np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - r[..., None]
    return g.malla(F, 7000, 0.3)


def resorte():
    """Dos volutas de cinta de acero, encontradas: tramos rectos que se achican hacia los mangos, con el escalón de cada vuelta."""
    z = 8.5
    A, B = tel(ESPIRAS["arriba"], z), tel(ESPIRAS["abajo"], z)
    eje, r = (A + B) / 2, np.linalg.norm(A - B, axis=1) / 2
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(eje, axis=0), axis=1))]
    f = [UnivariateSpline(t, eje[:, i], k=3, s=len(t) * 0.15 ** 2) for i in (0, 1)]
    r = UnivariateSpline(t, r, k=3, s=len(t) * 0.12 ** 2)
    u = np.linspace(t[0] - 3.0, t[-1] + 3.0, 19)                                                # 18 tramos: la vuelta de 3 mm que se ve en la foto; los extremos entran en los mangos
    medio = t[int(np.argmax(r(t)))]
    out, NP = [], 40
    for i in range(len(u) - 1):
        a, b = u[i] - (0.5 if u[i] >= medio else 0), u[i + 1] + (0.5 if u[i + 1] <= medio else 0)              # la vuelta de más afuera monta sobre la siguiente
        s = a + (b - a) * np.array([0, 0.03, 0.27, 0.5, 0.73, 0.97, 1.0])
        c = np.clip(s, t[0], t[-1])
        P = np.c_[f[0](s), f[1](s)]
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        n = np.c_[-T[:, 1], T[:, 0]]
        R = float(r(np.clip((u[i] + u[i + 1]) / 2, t[0], t[-1]))) - np.r_[0.24, 0, 0, 0, 0, 0, 0.24]                                               # canto vivo, apenas matado
        th = np.linspace(0, 2 * np.pi, NP, endpoint=False)
        inclina = 0.35 * np.sin(th)                                                            # cada vuelta corta un poco al sesgo
        V = np.concatenate([np.c_[P[j] + (R[j] * np.cos(th))[:, None] * n[j] + inclina[:, None] * T[j], z + R[j] * np.sin(th)] for j in range(7)])
        V = np.r_[V, [[*P[0], z], [*P[-1], z]]]
        F, e = [], np.arange(NP)
        for j in range(6):
            p, q = j * NP + e, j * NP + (e + 1) % NP
            F += [np.c_[p, q, q + NP], np.c_[p, q + NP, p + NP]]
        F += [np.c_[np.full(NP, 7 * NP), (e + 1) % NP, e], np.c_[np.full(NP, 7 * NP + 1), 6 * NP + e, 6 * NP + (e + 1) % NP]]
        F = np.concatenate(F)
        if np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() < 0:
            F = F[:, ::-1]
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(np.ascontiguousarray(F, np.int32)))
        m.compute_vertex_normals()
        out.append(m)
    return out


def mango(lado):
    """El plástico rojo: el contorno de la foto, redondeado como un tubo, entre las alturas de la profundidad; en el hombro queda plano y termina en la junta con el metal."""
    H = np.array(ALTOS[lado], float)
    H = H[np.argsort(H[:, 0])]
    zt, zb = (UnivariateSpline(H[:, 0], H[:, k] + s * HUNDIDO, k=3, s=len(H) * 0.25 ** 2) for k, s in ((1, 1), (2, -1)))
    P, (j0, j1) = tel(MANGO[lado], 7.8), (tel([q], 14.0)[0] for q in JUNTA[lado])
    if lado == "izq":
        lengua = abajo(LENGUA, 3.0)
        borde = curva(np.r_[P, lengua[::-1]], 0.07)
        fin = abajo([(4.0, 0.6)], 3.0)[0]
    else:
        borde = curva(np.r_[P], 0.07)
        fin = P[0]
        borde = borde[::-1]
    t = np.array([-(j1 - j0)[1], (j1 - j0)[0]]) / np.linalg.norm(j1 - j0)                       # hacia el metal
    if t[0] < 0:
        t = -t
    Q = np.r_[borde, [fin + 9 * t], [borde[0] + 9 * t]]                                         # sigue 9 mm dentro del metal y después se corta en la junta
    g = Zona(np.r_[borde, [j0, j1]], -2, 18, v=0.35, margen=3.0)
    d, x = g.dentro(Q), np.clip(g.x, H[0, 0], H[-1, 0])
    corte = (g.x - j0[0]) * t[0] + (g.y - j0[1]) * t[1]
    k = np.clip(-corte / 13, 0, 1)
    k = k * k * (3 - 2 * k)                                                                    # 0 en la junta: el plástico copia la forma del metal, 0,7 mm por fuera; 1: un tubo
    R = (1.6 + 4.8 * k)[..., None]
    z1, z0 = (k * zt(x) + (1 - k) * Z_JUNTA[lado])[..., None], (k * zb(x) + (1 - k) * -0.4)[..., None]
    a, b = d[..., None] + R, np.maximum(g.z - z1, z0 - g.z) + R
    F = np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - R
    F = nd.gaussian_filter(F, 0.9 / g.v)
    r = 0.5
    a, b = F + r, np.broadcast_to(corte[..., None], F.shape) + r
    F = np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - r
    return g.malla(F, 11000)


PIEZAS = {"gancho": gancho, "contrahoja": contrahoja, "hoja": hoja, "brazo_b": brazo_b, "hombro_b": hombro_b, "hombro_a": hombro_a, "placa": placa, "trinquete": trinquete, "tuerca": tuerca, "tornillos": tornillos,
          "tornillo_hoja": tornillo_hoja, "remaches": remaches, "perno": perno, "palanca": palanca, "resorte": resorte, "mango_izq": lambda: mango("izq"), "mango_der": lambda: mango("der")}


# de qué es cada una (materials.py)
MATERIAL = {"gancho": "aluminio", "contrahoja": "acero", "hoja": "acero_hoja", "brazo_b": "aluminio", "hombro_b": "aluminio", "hombro_a": "aluminio", "placa": "pavonado", "trinquete": "pavonado", "tuerca": "negro",
            "tornillos": "negro", "tornillo_hoja": "acero_claro", "remaches": "acero_claro", "perno": "negro", "palanca": "pavonado", "resorte": "resorte", "mango_izq": "rojo", "mango_der": "rojo"}


def _vaciado(X, N):
    """Lo recubierto de negro: el vaciado de la hoja, del lado de abajo."""
    q = np.r_[curva(tel(FILO_HOJA, 6.8)), abajo(VACIADO, 4.4)[::-1]]
    im = np.zeros((1200, 1200), np.uint8)
    cv2.fillPoly(im, [np.round((q + [10, 60]) * 10 * 16).astype(np.int32)], 1, shift=4)
    i = np.round((X[:, :2] + [10, 60]) * 10).astype(int).clip(0, 1199)
    return (N[:, 2] < -0.3) & (im[i[:, 1], i[:, 0]] > 0)


def _anillo(X, N):
    c = tel([(905.5, 2076)], 18.0)[0]
    q = np.hypot(X[:, 0] - c[0], X[:, 1] - c[1])
    return (q > 3.75) & (q < 4.75) & (X[:, 2] > Z_TUERCA - 0.9)


ZONAS = [("hoja", "acero_negro", _vaciado), ("tuerca", "gastado", _anillo)]


def main():
    from concurrent.futures import ProcessPoolExecutor
    out, nombres = Path(sys.argv[1]), sys.argv[2:] or list(PIEZAS)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        for r in ex.map(guardar, nombres, [out] * len(nombres)):
            print(json.dumps(r, ensure_ascii=False), flush=True)


def guardar(nombre, out):
    m = PIEZAS[nombre]()
    if isinstance(m, list):
        s = o3d.geometry.TriangleMesh()
        for q in m:
            s += q
        m = s
    m.scale(0.001, (0, 0, 0))
    o3d.io.write_triangle_mesh(str(out / f"{nombre}.ply"), m)
    c = 1000 * np.r_[m.get_min_bound(), m.get_max_bound()]
    return {"pieza": nombre, "caja_mm": c.round(1).tolist(), "caras": len(m.triangles), "cerrada": bool(m.is_edge_manifold(allow_boundary_edges=False))}


if __name__ == "__main__":
    main()
