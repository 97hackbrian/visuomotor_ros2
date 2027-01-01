#!/usr/bin/env python3
"""El rociador por piezas: el tanque verde con sus 14 estrías y su tapón, la boquilla torneada con sus agarres y su aro, y el cabezal: cilindro, cuello, cuerpo, joroba y pantalla
con sus contornos leídos en las fotos, y el mango del escaneo, alisado (2026-12-31).

    docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/sprayer_parts.py datasets/scans/rociador SALIDA

La profundidad borraba las estrías (casi 2 mm) y dejaba el tanque ondulado. Medido en ``refinado_v3`` a lo largo de toda la altura, lo que se repite 14 veces por vuelta sobresale del ruido y da la fase;
la hondura y el ancho salen de la foto del teléfono. La altura de cada radio es la mediana de la vuelta. Las patas quedan como en el escaneo.
En lo negro la profundidad se equivoca más: da el costado +y del cabezal 2,4 mm afuera y borra las aristas. Los contornos de arriba se leyeron en una foto del escaneo casi vertical, enderezada al
plano z = 241 mm con 9 píxeles por mm, y se comprobaron dibujándolos sobre otras tres. El aro, el tapón y la lente están triangulados con 4 a 6 fotos (a menos de 1,5 mm).
**Solo es lo que se ve**: el choque, la masa y el punto de sujeción siguen siendo los de ``refinado_v3``.
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]

C2, FISICA_DE, TEXTURA_DE = np.eye(4), "refinado_v3", "refinado_v3"
EJE, N_ESTRIAS, HONDO = np.array([-29.76, 0.24]), 14, 1.8                                      # mm
CUELLO, TAPA = 176.0, 181.0                                                                   # hasta dónde llega lo verde, y cuánto entra en el cabezal
BOQUILLA = dict(y=1.4, z=220.2, base=-69.0)                                                   # su eje va en -x
# distancia a la base (mm) y radio, leídos en la foto
PERFIL = [(0.0, 11.7), (0.5, 12.3), (21.5, 12.25), (22.2, 11.7), (22.9, 12.2), (28.0, 12.0), (28.6, 11.6), (40.6, 11.4), (42.2, 10.8), (46.0, 7.6), (46.9, 6.6), (47.2, 5.0)]
AGARRES, GRIPS = 12, (29.6, 44.6)
# cabezal: el cilindro, y el cuello más angosto que entra en el tanque
CENTRO, RADIO, R_CUELLO = np.array([-28.9, 1.3]), 37.6, 35.6
ESCALON, TECHO, FONDO = 194.0, 235.5, 214.0
# el cuerpo visto de arriba: por fuera, y donde empieza el chaflán de su cara
FUERA = [(-67.3, -11.0), (-66.3, -11.9), (-61, -17.8), (-52.8, -24.4), (-47, -25.9), (13.9, -25.2), (20, -23.6), (25, -21.1), (30, -16.8), (34.4, -10.6), (36.1, -4), (36.4, 2), (36, 8.3), (33.3, 17.2),
         (29.5, 21.8), (25, 25), (20.5, 27.6), (16, 28.9), (-47, 28.9), (-57, 23.9), (-61.7, 18.3), (-66.3, 15.0), (-67.3, 14.0)]
CARA = [(-56, -17), (-47, -21.5), (15, -21.9), (22, -19.5), (26.5, -16.5), (30, -12.8), (32.6, -6), (33.3, -0.5), (32.8, 8.3), (29.4, 18.3), (21.7, 23.9), (13.9, 26.1), (-45.6, 26.3), (-55.6, 20.6), (-56.2, 12)]
JOROBA = [(-57.2, -9.2), (-15, -9.2), (-10.5, -8.4), (-6, -6.7), (-1, -2.2), (1.1, 2.8), (0.5, 7.2), (-2.8, 10.6), (-8.3, 12.6), (-15, 13.3), (-57.2, 13.1)]
LOMO = [(-57, 13.0), (-25, 12.8), (-20, 12.2), (-15, 10.9), (-10, 8.5), (-5, 5.8), (1.1, 4.5)]          # x, alto de la joroba sobre la cara
MARCO, PANTALLA = ((5.5, 23.9), (-6.7, 12.2)), ((8.3, 21.7), (-5.3, 11.7))
ETIQUETA = [(494, 1411), (891.5, 1411), (891.5, 1621.5), (494, 1630)]                       # sus esquinas en la foto del teléfono, desde arriba a la izquierda
SURCOS = [((1.5, -8.4), (31.5, -8.4)), ((-1.5, 13.5), (31.5, 13.5))]
TAPON, LENTE = dict(c=(-50.1, -39.7, 163.6), r=5.3), dict(c=(-57.2, 2.6, 251.2), r=5.0)


def superficie(V, caras):
    F = np.asarray(caras, np.int64)
    if np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() < 0:
        F = F[:, ::-1]
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(np.ascontiguousarray(F, np.int32)))


def reja(m, n, tapas=True):
    """Caras de una superficie de ``m`` anillos de ``n`` puntos, con un centro en cada extremo."""
    i, k = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij")
    i, k = i.ravel(), k.ravel()
    a, b, c, d = i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k
    F, e = [np.c_[a, b, c], np.c_[a, c, d]], np.arange(n)
    if tapas:
        F += [np.c_[np.full(n, m * n), (e + 1) % n, e], np.c_[np.full(n, m * n + 1), (m - 1) * n + e, (m - 1) * n + (e + 1) % n]]
    return np.concatenate(F)


def tanque(v3):
    V, F = 1000 * np.asarray(v3.vertices), np.asarray(v3.triangles)
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    th, z = np.linspace(0, 2 * np.pi, 720, endpoint=False), np.arange(1.0, TAPA, 1.0)
    o = np.stack(np.broadcast_arrays(EJE[0] + 66 * np.cos(th)[None], EJE[1] + 66 * np.sin(th)[None], z[:, None]), -1)
    d = np.broadcast_to(np.c_[-np.cos(th), -np.sin(th), 0 * th][None], o.shape)
    M = 66 - s.cast_rays(o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32)))["t_hit"].numpy()
    M = np.where(np.isfinite(M), M, np.nan)
    R = np.nanmedian(M, 1)
    R = nd.gaussian_filter1d(R, 1.5, mode="nearest")
    k = (z > 45) & (z < 135)
    f = np.nan_to_num(np.nanmedian(M[k] - R[k][:, None], 0))
    fase = np.angle(np.fft.rfft(f)[N_ESTRIAS])                                                 # dónde están los lomos
    x = np.cos(N_ESTRIAS * th + fase)
    onda = np.tanh(2.2 * (x + 0.10)) / np.tanh(2.2)                                            # lomos y valles anchos, con el paso corto
    print(f"estrías: el escaneo ve {2 * abs(np.fft.rfft(f)[N_ESTRIAS]) / 720:.2f} mm de amplitud en la armónica {N_ESTRIAS}")
    suave = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))  # noqa: E731
    sube = lambda a, b: suave((z - a) / (b - a))  # noqa: E731
    A = sube(20, 34) * (1 - sube(158, 168))
    # arriba, cada canal termina en un arco, como los de una columna
    canal = np.abs((N_ESTRIAS * th + fase) % (2 * np.pi) - np.pi) / np.radians(95)                # 0 en el medio del canal, 1 en su borde
    arco = suave((z[:, None] - (152.0 + 5.5 * np.sqrt(np.clip(1 - canal**2, 0, 1)))[None] + 1.3) / 2.6)
    P = R[:, None] + A[:, None] * (0.5 * HONDO * (onda[None] * (1 - arco) + arco) + 0.35)      # el contorno de las fotos queda 0,35 mm más afuera que la mediana de la profundidad
    # las patas y la base, del escaneo
    L = np.where(np.isfinite(M), M, R[:, None])
    L = nd.gaussian_filter(np.pad(L, ((0, 0), (40, 40)), "wrap"), (1.2, 6), mode="nearest")[:, 40:-40]
    g = (1 - sube(16, 30))[:, None]
    P = P * (1 - g) + L * g
    P[z > CUELLO - 7] = np.minimum(R, np.interp(z, [CUELLO - 7, CUELLO - 0.5, CUELLO, TAPA], [99, 36.4, 34.0, 32.0]))[z > CUELLO - 7][:, None]           # termina justo bajo el cuello del cabezal
    X = np.stack([EJE[0] + P * np.cos(th), EJE[1] + P * np.sin(th), np.broadcast_to(z[:, None], P.shape)], -1)
    V = np.r_[X.reshape(-1, 3), [[*EJE, z[0]], [*EJE, z[-1]]]]
    m = superficie(V, reja(len(z), 720))
    return m.simplify_quadric_decimation(60000)


def cabezal(v3):
    """Del escaneo, alisado, lo que queda a la vista: el mango y la parte de abajo del cuerpo. Lo demás se quita, o queda metido 1,5 mm adentro de las piezas nuevas."""
    from pruning_shears_parts import Zona
    m = o3d.geometry.TriangleMesh(v3)
    m = m.filter_smooth_taubin(number_of_iterations=40)
    V = 1000 * np.asarray(m.vertices)
    V[:, 1] -= 2.4 * np.clip((V[:, 1] - 5) / 12, 0, 1) * np.clip((46 - V[:, 0]) / 10, 0, 1) * np.clip((V[:, 2] - 198) / 6, 0, 1)             # el costado +y, que la profundidad corre
    g = Zona(np.array(FUERA), 0, 1, v=0.25, margen=16)
    d = g.dentro(np.array(FUERA))
    q = ((V[:, :2] - g.lo[:2]) / g.v).T
    D = nd.map_coordinates(d, q, order=1, mode="nearest")
    N = np.stack([nd.map_coordinates(nd.gaussian_filter(np.gradient(d, g.v, axis=i), 4), q, order=1, mode="nearest") for i in (0, 1)], 1)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)
    r = np.hypot(*(V[:, :2] - CENTRO).T)
    fuera = ((V[:, 2] < CUELLO + 0.5) & (r < 68)) | ((V[:, 2] < ESCALON - 1) & (r < 45)) | (r < RADIO - 1) | (V[:, 0] < -5) | ((V[:, 2] > FONDO + 6) & (D < -2.0))
    k = np.clip((V[:, 2] - FONDO - 1) / 4, 0, 1) * np.clip((3.6 - D) / 1.0, 0, 1) * (D > -2.5) * np.clip((38 - V[:, 0]) / 5, 0, 1)
    V[:, :2] -= N * (np.maximum(D + 1.2, 0) * k)[:, None]
    k = np.clip((RADIO + 4.5 - r) / 2, 0, 1) * (V[:, 2] < FONDO + 14)                         # y lo que rodea al cilindro entra en él
    V[:, :2] -= (V[:, :2] - CENTRO) * (5 * k / np.maximum(r, 1))[:, None]
    m.vertices = o3d.utility.Vector3dVector(V / 1000)
    m.remove_vertices_by_mask(fuera)
    return m.simplify_quadric_decimation(50000)


def cuerpo():
    """El cuerpo alargado con su chaflán, el frente inclinado, la joroba y el hueco de la pantalla."""
    from pruning_shears_parts import Zona
    from pruning_shears_parts import curva
    redonda = lambda L, a, b: np.r_[np.array(L[:a]), curva(L[a:b], 0.25), np.array(L[b:])]  # noqa: E731
    P, C, J = redonda(FUERA, 5, 18), redonda(CARA, 2, 13), redonda(JOROBA, 1, 10)              # la punta de atrás es una curva, no un polígono
    g = Zona(P, FONDO, 262.0, v=0.3, margen=2.0)
    fuera, cara = g.dentro(P), g.dentro(C)
    x, y = g.x, g.y
    f = np.clip(cara, 0, None) / np.maximum(np.clip(cara, 0, None) + np.clip(-fuera, 0, None), 1e-3)                                    # 0 en el borde de la cara, 1 en el de afuera
    alto = 246.8 - 0.0022 * (y - 2.3) ** 2 - f * (5.2 + 4.2 * np.clip((-57 - x) / 6, 0, 1))
    alto = nd.gaussian_filter(alto, 1.2)
    F = g.chapa(fuera, FONDO, alto, 1.5, 0.3)
    dj, H = g.dentro(J), np.interp(x, *np.array(LOMO).T)
    u = np.clip(1 + dj / 11.2, 0, 1)
    F = np.minimum(F, g.chapa(dj, 240.0, 246.3 + H * (1 - u**2.3) ** (1 / 2.3), 0.3, 0.3))
    (a, b), (c, d) = MARCO
    caja = np.maximum(np.abs(x - (a + b) / 2) - (b - a) / 2, np.abs(y - (c + d) / 2) - (d - c) / 2)
    F = np.maximum(F, -np.maximum(caja[..., None], (alto - 1.0)[..., None] - g.z))
    for q in SURCOS:
        F = np.maximum(F, -np.maximum((g.linea(np.linspace(*map(np.array, q), 80)) - 0.35)[..., None], (alto - 0.5)[..., None] - g.z))
    return g.malla(F, 45000, 0.24)


def pantalla():
    from pruning_shears_parts import Zona
    (a, b), (c, d) = PANTALLA
    P = np.array([(a, c), (b, c), (b, d), (a, d)], float)
    g = Zona(P, 242.0, 248.0, v=0.2)
    return g.malla(g.chapa(g.dentro(P), 243.5, 246.8 - 0.0022 * (g.y - 2.3) ** 2 - 0.6, 0.2, 0.2), 1200)


def vueltas(L, n=360):
    """Sólido de revolución cerrado alrededor del eje del cabezal: ``L`` son pares (z, radio)."""
    L, t = np.array(L, float), np.linspace(0, 2 * np.pi, n, endpoint=False)
    X = np.stack([CENTRO[0] + L[:, 1:] * np.cos(t), CENTRO[1] + L[:, 1:] * np.sin(t), np.broadcast_to(L[:, :1], (len(L), n))], -1)
    return superficie(np.r_[X.reshape(-1, 3), [[*CENTRO, L[0, 0]], [*CENTRO, L[-1, 0]]]], reja(len(L), n))


def cilindro():
    a = np.linspace(0, np.pi / 2, 7)
    return vueltas([(ESCALON, RADIO - 0.5), (ESCALON + 0.5, RADIO), *zip(TECHO - 2.5 + 2.5 * np.sin(a), RADIO - 2.5 + 2.5 * np.cos(a))])


def cuello():
    return vueltas([(170.0, 32.0), (CUELLO - 0.8, 33.0), (CUELLO - 0.4, R_CUELLO - 0.5), (CUELLO + 0.1, R_CUELLO), (ESCALON + 0.5, R_CUELLO)])


def etiqueta(camara):
    """La calcomanía de advertencia: un parche del cilindro, entre las cuatro esquinas leídas en la foto del teléfono."""
    K, T = np.array(camara["K"]), np.array(camara["T_herramienta_camara"])
    px = np.array(ETIQUETA, float)
    d = np.c_[(px - K[:2, 2]) / K[[0, 1], [0, 1]], np.ones(4)] @ T[:3, :3].T
    c, R = 1000 * T[:3, 3], RADIO + 0.12
    o = c[:2] - CENTRO
    a, b = (d[:, :2] ** 2).sum(1), d[:, :2] @ o
    P = c + d * ((-b - np.sqrt(b * b - a * (o @ o - R * R))) / a)[:, None]
    th, z = np.unwrap(np.arctan2(P[:, 1] - CENTRO[1], P[:, 0] - CENTRO[0])), P[:, 2]
    print(f"etiqueta: de {np.degrees(th).round(1).tolist()} grados y z = {z.round(1).tolist()} mm en sus esquinas")
    m, n = 40, 90
    v, u = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing="ij")
    f = lambda q: (1 - v) * ((1 - u) * q[0] + u * q[1]) + v * ((1 - u) * q[3] + u * q[2])  # noqa: E731
    X = [np.stack([CENTRO[0] + r * np.cos(f(th)), CENTRO[1] + r * np.sin(f(th)), f(z)], -1).reshape(-1, 3) for r in (R, R - 0.6)]
    i, k = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing="ij")
    a, b, c, e = (q.ravel() for q in (i * n + k, i * n + k + 1, (i + 1) * n + k + 1, (i + 1) * n + k))
    borde = np.r_[np.arange(n), np.arange(1, m) * n + n - 1, (m - 1) * n + np.arange(n - 2, -1, -1), np.arange(m - 2, 0, -1) * n]
    s = np.roll(borde, -1)
    F = np.r_[np.c_[a, b, c], np.c_[a, c, e], np.c_[a, c, b] + m * n, np.c_[a, e, c] + m * n, np.c_[borde, borde + m * n, s + m * n], np.c_[borde, s + m * n, s]]
    return superficie(np.concatenate(X), F)


def disco(c, n, L, m=72):
    """Pieza torneada chica: ``L`` son pares (altura sobre ``c`` hacia ``n``, radio)."""
    n = np.array(n, float) / np.linalg.norm(n)
    a = np.cross(n, [0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b, t, L = np.cross(n, a), np.linspace(0, 2 * np.pi, m, endpoint=False), np.array(L, float)
    X = np.array(c) + L[:, :1, None] * n + L[:, 1:, None] * (np.cos(t)[None, :, None] * a + np.sin(t)[None, :, None] * b)
    return superficie(np.r_[X.reshape(-1, 3), [np.array(c) + L[0, 0] * n, np.array(c) + L[-1, 0] * n]], reja(len(L), m))


def apoyada(m, p, hacia):
    """Dónde toca a la superficie ``m`` (mm) el rayo que sale de ``p`` hacia ``-hacia``, y su normal, promediada en 3 mm."""
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    h, (a, b) = np.array(hacia, float) / np.linalg.norm(hacia), (np.array([0.0, 1, 0]), None)
    a = np.cross(h, a if abs(h[1]) < 0.9 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(h, a)
    P = np.array([np.array(p) + 15 * h + 3 * (np.cos(t) * a + np.sin(t) * b) * (t > 0) for t in np.linspace(0, 2 * np.pi, 9)])
    q = P - h * s.cast_rays(o3d.core.Tensor(np.c_[P, np.broadcast_to(-h, P.shape)].astype(np.float32)))["t_hit"].numpy()[:, None]
    n = np.linalg.svd(q[1:] - q[1:].mean(0))[2][2]
    return q[0], n * np.sign(n @ h)


def torno(perfil, muescas=0, n=240):
    L = np.array(perfil, float)
    x = np.unique(np.concatenate([np.linspace(0, L[-1, 0], 90), L[:, 0], L[:, 0] + 0.15, np.maximum(L[:, 0] - 0.15, 0)]))
    x = x[x <= L[-1, 0]]
    R, t = np.interp(x, L[:, 0], L[:, 1]), np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.broadcast_to(R[:, None], (len(x), n)).copy()
    if muescas:
        k = np.clip(np.minimum(x - GRIPS[0], GRIPS[1] - x) / 1.2, 0, 1)[:, None]
        P -= 1.15 * k * np.clip((np.cos(muescas * t) - 0.05) / 0.35, 0, 1)[None]
    X = np.stack([np.broadcast_to(BOQUILLA["base"] - x[:, None], P.shape), BOQUILLA["y"] + P * np.cos(t), BOQUILLA["z"] + P * np.sin(t)], -1)
    V = np.r_[X.reshape(-1, 3), [[BOQUILLA["base"], BOQUILLA["y"], BOQUILLA["z"]], [BOQUILLA["base"] - x[-1], BOQUILLA["y"], BOQUILLA["z"]]]]
    return superficie(V, reja(len(x), n))


def aro():
    """El anillo cromado entre la boquilla y el cabezal."""
    return disco((BOQUILLA["base"], BOQUILLA["y"], BOQUILLA["z"]), (1, 0, 0), [(-0.2, 10.6), (0.2, 11.1), (2.0, 11.1), (2.4, 10.6), (8.0, 10.6)], 120)


# assemble_parts.py
MATERIAL = {"tanque": "verde", "cabezal": "plastico_negro", "cuerpo": "plastico_negro", "cilindro": "plastico_negro", "cuello": "plastico_negro", "etiqueta": "etiqueta", "boquilla": "plastico_negro", "aro": "cromado",
            "pantalla": "pantalla", "tapon": "negro", "lente": "lente", "marco_lente": "negro"}
# de las fotos solo se usan la marca, la etiqueta y el mango; en lo demás dejaban manchas de brillo
_giro = lambda X: np.degrees(np.arctan2(X[:, 1] - EJE[1], X[:, 0] - EJE[0]))  # noqa: E731
ZONAS = [("cuerpo", "plastico_liso", lambda X, N: (X[:, 0] > -20) | (X[:, 2] < 251)), ("cilindro", "plastico_liso", lambda X, N: X[:, 2] > 0),
         ("cuello", "plastico_liso", lambda X, N: X[:, 2] > 0), ("boquilla", "plastico_liso", lambda X, N: X[:, 2] > 0), ("tanque", "verde_liso", lambda X, N: X[:, 2] > 0),
         ("tanque", "nivel", lambda X, N: (np.abs(_giro(X) - 65) * np.pi / 180 * np.hypot(X[:, 0] - EJE[0], X[:, 1] - EJE[1]) < 2.0) & (X[:, 2] > 25))]


def main():
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    v3 = o3d.io.read_triangle_mesh(str(d / "refinado_v3" / "malla.ply"))
    t, c = tanque(v3), cabezal(v3)
    c.scale(1000, (0, 0, 0))
    p, n = apoyada(t, TAPON["c"], (-0.35, -0.6, 0.75))
    tapon = disco(p, n, [(-2.0, TAPON["r"]), (1.0, TAPON["r"]), (1.5, TAPON["r"] - 0.5), (1.4, 2.8), (0.5, 2.1), (0.4, 0.5)])
    p, n = LENTE["c"], (-1.0, 0.0, 0.0)
    marco = disco(p, n, [(-3.0, LENTE["r"] + 0.8), (0.3, LENTE["r"] + 0.8), (0.6, LENTE["r"] + 0.4), (0.5, LENTE["r"]), (0.1, LENTE["r"] - 0.2), (0.1, 0.5)])
    lente = disco(p, n, [(-2.0, LENTE["r"] - 0.3), *[(0.1 + 0.9 * np.sqrt(1 - q * q), (LENTE["r"] - 0.3) * q) for q in (1.0, 0.95, 0.85, 0.7, 0.5, 0.3, 0.1)]])
    for n, m in {"tanque": t, "cabezal": c, "cuerpo": cuerpo(), "cilindro": cilindro(), "cuello": cuello(),
                 "etiqueta": etiqueta(json.loads((d / "foto_telefono" / "camara.json").read_text())), "boquilla": torno(PERFIL, AGARRES), "aro": aro(), "pantalla": pantalla(), "tapon": tapon,
                 "lente": lente, "marco_lente": marco}.items():
        m.scale(0.001, (0, 0, 0))
        m.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out / f"{n}.ply"), m)
        q = 1000 * np.r_[m.get_min_bound(), m.get_max_bound()]
        print(json.dumps({"pieza": n, "caja_mm": q.round(1).tolist(), "caras": len(m.triangles)}), flush=True)


if __name__ == "__main__":
    main()
