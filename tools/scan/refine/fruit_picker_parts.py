#!/usr/bin/env python3
"""El recolector pieza por pieza: la jaula como dos medias cáscaras con las ventanas cortadas por planos, igual que en el molde, y las tuercas y tornillos de metal (2026-12-31).

    # una vez: el perfil, el relieve de los dientes y el borde de la boca, medidos en las fotos del escaneo
    python3 tools/scan/refine/lamina_jaula.py datasets/scans/recolector --modelo refinado_v2 --out /tmp/x.ply --campos datasets/scans/recolector/campos.npz
    docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/fruit_picker_parts.py \\
        datasets/scans/recolector/campos.npz datasets/scans/recolector SALIDA

Las ventanas que salían de votar foto por foto ondulaban medio milímetro, y las de adelante, con la otra mitad de la jaula de fondo, salían rotas. En la foto del teléfono y en los votos se ve que son
cortes rectos: las barras son planos paralelos al de simetría (se ven derechas hasta la cúpula) y los aros, planos perpendiculares al eje. Aquí cada ventana es un polígono en ese plano (y, s), en mm,
con las esquinas matadas. Los dientes de la boca no son planos: su borde sigue siendo el de los votos, alisado 1 mm.

Sale en el marco de ``recolector/refinado_v3``. ``solido.ply`` es para la forma de choque: el cuello de verdad es hueco.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from pruning_shears_parts import curva  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
C2 = np.eye(4)                                                                                # las dos caras ya están bien unidas
GIRO = np.radians(89.0)                                                                       # hacia dónde mira la boca (simetría medida por lamina_jaula.py)
VOXEL, ESPESOR, CANTO = 0.35, 2.4, 0.55                                                       # mm; el espesor, elegido con las fotos entre 2,2 y 2,6

# ventanas: |y| (mm desde el plano de simetría) y s (mm desde el punto de sujeción, a lo largo). Lecturas de la foto del teléfono y de los votos: coinciden a 0,5 mm
COLUMNAS = [(2.9, 11.9), (17.7, 26.4), (31.7, 38.2)]
CUPULA, ARO_A, ARO_B, ARO_C = 26.6, (54.5, 61.0), (95.9, 102.6), (138.4, 144.2)
COSTADO = 13.8                                                                                # las dos mitades se unen en una tira lisa a cada lado, hasta esta altura
BANDA = [(0, 107.6), (1.4, 107.2), (2.5, 105.8), (3.7, 102.1), (5.2, 96.9), (6.8, 91.4), (8.3, 85.9), (9.7, 82.2), (11.3, 80.4), (12.9, 79.9), (14.7, 80.5), (16.1, 82.4), (17.3, 86.2), (18.5, 91.2),
         (20.1, 96.0), (22.0, 99.7), (25.1, 102.9), (29.7, 105.1), (33.8, 106.1), (38.0, 106.9), (60, 107.0)]                        # el borde de adelante de la boca, en W
VENTANA_1 = [(2.9, 81.0), (3.9, 78.4), (5.4, 76.1), (6.8, 74.8), (9.5, 73.5), (11.9, 72.9)]                                        # las dos que terminan contra esa banda
VENTANA_2 = [(17.7, 73.9), (19.8, 76.2), (21.8, 79.2), (23.2, 82.9), (24.3, 86.9), (25.5, 91.4), (26.4, 94.5)]
VENTANA_3 = 98.6
ARCO = (143.0, 38.0)                                                                          # el aro inclinado de la boca, por atrás: un círculo en (y, s)
R_CUELLO, R_ARO, FONDO, TOPE = 11.7, 12.5, -19.0, 19.0
OREJAS, R_OREJA, Y_TORNILLO = (-11.4, 8.9), 4.9, 15.2
TUERCA, ALTO_TUERCA, R_ROSCA = 5.5, 2.4, 1.45                                                  # M3: entre caras, alto y radio del tornillo


def polis(frente):
    """Polígonos (|y|, s) de las ventanas de una mitad."""
    L = [[(a, CUPULA), (b, CUPULA), (b, ARO_A[0]), (a, ARO_A[0])] for a, b in COLUMNAS]
    if frente:
        L += [[(COLUMNAS[0][0], ARO_A[1])] + VENTANA_1 + [(COLUMNAS[0][1], ARO_A[1])], [(COLUMNAS[1][0], ARO_A[1])] + VENTANA_2 + [(COLUMNAS[1][1], ARO_A[1])]]
        a, b = COLUMNAS[2]
        return L + [[(a, ARO_A[1]), (b, ARO_A[1]), (b, VENTANA_3), (a, VENTANA_3)]]
    for a, b in COLUMNAS:
        L += [[(a, ARO_A[1]), (b, ARO_A[1]), (b, ARO_B[0]), (a, ARO_B[0])], [(a, ARO_B[1]), (b, ARO_B[1]), (b, ARO_C[0]), (a, ARO_C[0])]]
        y = np.linspace(a, b, 12)
        L.append([(a, ARO_C[1])] + [(q, max(ARO_C[1], ARCO[0] + np.sqrt(max(ARCO[1] ** 2 - q * q, 0)))) for q in y] + [(b, ARO_C[1])])
    return L


class Plano:
    """Distancia con signo (negativa adentro) a un conjunto de polígonos en el plano (|y|, s), en una imagen de 0,1 mm."""

    def __init__(self, polis, mata=0.6):
        self.lo, self.h = np.array([-10.0, -40.0]), 0.1
        n = (900, 2700)                                                        # |y| de -10 a 80, s de -40 a 230
        im = np.zeros(n, np.uint8)
        for P in polis:
            cv2.fillPoly(im, [np.round(((np.array(P, float) - self.lo) / self.h)[:, ::-1] * 16).astype(np.int32)], 1, shift=4)
        if mata:                                                               # esquinas redondeadas: achicar y agrandar
            r = int(mata / self.h)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
            im = cv2.dilate(cv2.erode(im, k), k)
        d = (cv2.distanceTransform(1 - im, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - cv2.distanceTransform(im, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)) * self.h
        self.d = torch.tensor(d, device=DEV)[None, None]
        self.n = n

    def __call__(self, y, s):
        u, v = ((y - self.lo[0]) / self.h) / (self.n[0] - 1) * 2 - 1, ((s - self.lo[1]) / self.h) / (self.n[1] - 1) * 2 - 1
        return torch.nn.functional.grid_sample(self.d, torch.stack([v, u], -1)[None, None].float(), align_corners=True, padding_mode="border")[0, 0, 0]


def redondo(a, b, r):
    """Intersección de dos distancias con el canto redondeado."""
    a, b = a + r, b + r
    return torch.minimum(torch.maximum(a, b), torch.zeros_like(a)) + torch.hypot(a.clamp(min=0), b.clamp(min=0)) - r


def suave_min(a, b, k):
    h = (0.5 + 0.5 * (b - a) / k).clamp(0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def caja(X, c, m, r):
    q = (X - torch.tensor(c, device=DEV, dtype=torch.float32)).abs() - torch.tensor(m, device=DEV, dtype=torch.float32) + r
    return q.clamp(min=0).norm(dim=1) + q.max(1).values.clamp(max=0) - r


def leer_campos(ruta):
    Q = np.load(ruta)
    return {k: Q[k] for k in Q.files}


def boca(Q):
    """El borde de la boca según los votos, sin las ventanas: distancia con signo en la lámina (mm, positiva en el plástico), alisada."""
    B, W = Q["B"].copy(), Q["B"].shape[1]
    lab, _ = nd.label(np.tile(B < 0, (1, 3)))
    cuenta = np.bincount(lab.ravel())
    cuenta[0] = 0
    abierto = (lab == cuenta.argmax())[:, W:2 * W]                             # la boca es el hueco grande; las ventanas las pone polis()
    u, j = np.indices(B.shape)
    frente = np.abs((j * 360.0 / W - np.degrees(GIRO) + 180) % 360 - 180) < 62
    abierto &= ~(frente & (Q["s"][u] < 109))                                   # la banda de adelante también es un corte recto
    abierto |= frente & (Q["s"][u] > 108) & (Q["s"][u] < 112)
    r = np.maximum(Q["r"], 6.0)
    a = np.tile(abierto, (1, 3))
    rad, L = np.array([6.0, 12.0, 20.0, 30.0, 41.0]), []
    for q in rad:
        sp = (float(Q["du"]), q * 2 * np.pi / W)
        L.append((nd.distance_transform_edt(~a, sampling=sp) - nd.distance_transform_edt(a, sampling=sp))[:, W:2 * W])
    x = np.interp(r, rad, np.arange(len(rad)))
    i = np.minimum(x.astype(int), len(rad) - 2)
    L = np.stack(L)
    d = L[i, np.arange(len(r))] * (1 - (x - i))[:, None] + L[i + 1, np.arange(len(r))] * (x - i)[:, None]
    d = np.clip(d, -8, 8)
    # las puntas de los dientes son finas y pocas fotos las ven: en la del teléfono llegan un poco más, y la de arriba 2,5 mm
    ang = np.abs((np.arange(W) * 360.0 / W - np.degrees(GIRO) + 180) % 360 - 180)
    k = np.exp(-(ang / 20.0) ** 6) * np.clip((Q["s"] - 160) / 10, 0, 1)[:, None]
    d = d * (1 - k) + np.roll(d, -int(round(2.5 / float(Q["du"]))), 0) * k       # en la lámina, la punta es el lado de u chico
    d += np.clip((Q["s"] - 109) / 4, 0, 1)[:, None] * 0.25
    d -= k * 1.9 * np.clip((384 - np.arange(len(d))) / 16, 0, 1)[:, None]        # y se afina derecha hasta la punta
    s = 1.0
    d = nd.gaussian_filter1d(d, s / float(Q["du"]), axis=0, mode="nearest")
    f = np.fft.rfft(d, axis=1)
    sig = np.minimum(s / r, 0.5)
    return np.fft.irfft(f * np.exp(-0.5 * (np.arange(f.shape[1])[None] * sig[:, None]) ** 2), W, axis=1)


def lamina(Q, X):
    """Para cada punto (mm, marco de la jaula): distancia a la cara de afuera de la cáscara, distancia al borde de la boca, y cuánto se inclina."""
    H, W = Q["B"].shape
    s, rho, th = X[:, 0], torch.hypot(X[:, 1], X[:, 2]), torch.atan2(X[:, 2], X[:, 1]) % (2 * np.pi)
    lo, hi = float(s.min()) - 1, float(s.max()) + 1
    gs, gr = np.arange(lo, hi, 0.3), np.arange(0, 90, 0.3)
    perfil, normal = (torch.tensor(np.stack(q, 1), dtype=torch.float32, device=DEV) for q in ((Q["s"], Q["r"]), (Q["ns"], Q["nr"])))
    G = torch.stack(torch.meshgrid(torch.tensor(gs), torch.tensor(gr), indexing="ij"), -1).reshape(-1, 2).float().to(DEV)
    cerca = torch.cat([torch.cdist(g, perfil).argmin(1) for g in G.split(60000)])
    ui = cerca[((s - gs[0]) / 0.3).round().long().clamp(0, len(gs) - 1) * len(gr) + (rho / 0.3).round().long().clamp(0, len(gr) - 1)]
    dq = torch.stack([s, rho], 1) - perfil[ui]
    n = (dq * normal[ui]).sum(1)
    lat = (dq - n[:, None] * normal[ui]).norm(dim=1)
    du = float(Q["du"])
    j, u = th / (2 * np.pi / W), ui + (dq[:, 0] * normal[ui][:, 1] - dq[:, 1] * normal[ui][:, 0]).clamp(-du, du) / du
    j0, f, i0 = j.floor().long() % W, j - j.floor(), u.floor().long().clamp(0, H - 2)
    g = (u - i0).clamp(0, 1)

    def leer(A):
        A = torch.tensor(A, dtype=torch.float32, device=DEV)
        fila = lambda i: A[i, j0] * (1 - f) + A[i, (j0 + 1) % W] * f  # noqa: E731
        return fila(i0) * (1 - g) + fila(i0 + 1) * g
    rueda = lambda z, e: nd.gaussian_filter(np.pad(z, ((0, 0), (60, 60)), "wrap"), e, mode="nearest")[:, 60:-60]  # noqa: E731
    k = np.clip((Q["s"] - 100) / 8, 0, 1)[:, None]                              # antes de la boca la cáscara es un cilindro liso; después, el relieve son los dientes
    D = rueda(Q["D"], (3, 3)) * k + rueda(Q["D"], (14, 26)) * (1 - k)
    r = np.maximum(Q["r"], 3.0)[:, None]
    gu = np.gradient(D, du, axis=0)
    gt = np.gradient(np.pad(D, ((0, 0), (2, 2)), "wrap"), axis=1)[:, 2:-2] / (2 * np.pi / W * np.maximum(r + D, 8.0))
    return n - leer(D), leer(boca(Q)) - lat, leer(1 / np.sqrt(1 + gu ** 2 + gt ** 2))


def gancho(X):
    """La varilla curva del costado, con las puntas redondas: línea leída en la foto (y, s) y a la altura que dio la profundidad."""
    P = curva([(43.0, 31.5), (37.3, 38.0), (32.6, 42.4), (23.9, 47.6), (15.2, 50.4), (7.6, 51.8)], 0.05, 0.5)              # (s, y); arranca dentro de la cúpula
    L = torch.tensor(np.c_[P, np.full(len(P), Z_GANCHO)], dtype=torch.float32, device=DEV)
    d = torch.full((len(X),), 99.0, device=DEV)
    k = (X[:, 1] > 26) & (X[:, 0] < 50)
    q = X[k]
    e = torch.cat([torch.cdist(p, L).min(1).values for p in q.split(200000)]) if len(q) else q[:, 0]
    d[k] = e - 2.6
    return d


Z_GANCHO = 0.0


def malla(F, n, lo, h, caras, alisa=0.25):
    from forma_por_fotos import malla_de
    A = F.reshape(*n).cpu().numpy().astype(np.float32)
    A = nd.gaussian_filter(A, alisa / h) if alisa else A
    m = malla_de(A, lo, h)
    if len(m.triangles) > caras:
        m = m.simplify_quadric_decimation(caras)
        m.remove_degenerate_triangles()
        m.remove_unreferenced_vertices()
    return m


def plastico(Q, lleno=False):
    lo, hi = np.array([-21.0, -46.0, -44.0]), np.array([187.0, 56.0, 42.0])
    n = np.ceil((hi - lo) / VOXEL).astype(int)
    ejes = [torch.arange(int(k), device=DEV) * VOXEL + float(a) for k, a in zip(n, lo)]
    trozos, paso = [], 60
    f, b = Plano(polis(True)), Plano(polis(False))
    P = np.array(BANDA)
    banda = Plano([[(-9, P[0, 1])] + [tuple(q) for q in np.r_[curva(P[:-1], 0.06), P[-1:]]] + [(60, 229), (-9, 229)]], mata=0)
    for i in range(0, int(n[0]), paso):                                        # por rebanadas: entra en 8 GB
        X = torch.stack(torch.meshgrid(ejes[0][i:i + paso], ejes[1], ejes[2], indexing="ij"), -1).reshape(-1, 3)
        s = X[:, 0]
        frente, y = X[:, 1] * np.cos(GIRO) + X[:, 2] * np.sin(GIRO), (X[:, 1] * np.sin(GIRO) - X[:, 2] * np.cos(GIRO)).abs()
        d, orilla, inc = lamina(Q, X)
        adelante = frente > 0
        rail = torch.where(adelante | (s < 104), torch.full_like(s, COSTADO), torch.full_like(s, COSTADO - 3.8)) - frente.abs()                                          # positiva en las tiras de los costados
        hueco = torch.where(adelante, torch.minimum(torch.maximum(f(y, s), rail), torch.where(s < 110.5, banda(y, s), torch.full_like(s, 9.0))), torch.maximum(b(y, s), rail))          # negativa en el aire
        lateral = torch.maximum(-orilla, -hueco)
        lateral = torch.where(s < 22, torch.maximum(lateral, 20.0 - s), lateral)                      # la cúpula empieza sobre el cuello
        losa = (d + ESPESOR / 2).abs() * inc - ESPESOR / 2
        F = redondo(lateral, losa, CANTO)
        # cuello: tubo con un aro abajo; se abre hacia la cúpula
        r = torch.hypot(X[:, 1], X[:, 2])
        radio = torch.where(s < FONDO + 3.0, torch.full_like(s, R_ARO), torch.full_like(s, R_CUELLO)) + 3.2 * ((s - 13.5) / 7.0).clamp(0, 1) ** 2
        tubo = redondo(r - radio, (s - (FONDO + TOPE + 4) / 2).abs() - (TOPE + 4 - FONDO) / 2, 0.6)
        # orejas: dos placas por lado, una de cada mitad, con la punta redonda
        for c in OREJAS:
            for lado in (1, -1):
                py = X[:, 1] * lado
                q = torch.where(py > Y_TORNILLO, torch.hypot(py - Y_TORNILLO, s - c), (s - c).abs()) - R_OREJA
                q = torch.maximum(q, 6.0 - py)
                placa = torch.minimum(redondo(q, (X[:, 2] - 1.9).abs() - 1.65, 0.5), redondo(q + 0.25, (X[:, 2] + 1.9).abs() - 1.65, 0.5))
                tubo = suave_min(tubo, placa, 0.8)
        if not lleno:                                                          # el hueco va después de las orejas: si no, asoman adentro
            tubo = torch.maximum(tubo, -torch.maximum(r - (R_CUELLO - 2.3), s - 16.0))
            tubo = torch.maximum(tubo, -torch.maximum(torch.hypot(s - 0.7, X[:, 1] - 1.2) - 1.35, 10.6 - X[:, 2]))                              # el agujerito de adelante
        F = suave_min(F, tubo, 1.2)
        F = suave_min(F, gancho(X), 1.0)
        # seguros de los costados: un marco de un lado y dos topes del otro
        py, ps = X[:, 1] - 40.0, (X[:, 0] - 103.0).abs()
        marco = torch.stack([ps - 9.3, py - 5.2, -py - 1.5, (ps + py - 10.2) * 0.707, (X[:, 2] + 1.0).abs() - 3.0]).max(0).values      # con las esquinas cortadas
        marco = torch.maximum(marco, -caja(X, (103.0, 42.6, -1.0), (5.0, 1.0, 6.0), 0.4))
        F = torch.minimum(F, marco)
        for c in (100.4, 59.9):
            F = torch.minimum(F, caja(X, (c, -41.0, -1.0), (5.0, 1.6, 2.6), 0.5))
        trozos.append(F.cpu())
    return malla(torch.cat(trozos), n.tolist(), lo, VOXEL, 60000 if not lleno else 90000)


def herrajes(adelante):
    """Tuercas con la punta del tornillo, adelante; cabezas redondas, atrás."""
    m = o3d.geometry.TriangleMesh()
    h = 0.12
    for k, (c, lado) in enumerate((c, lado) for c in OREJAS for lado in (1, -1)):
        lo = np.array([c - 4.4, lado * Y_TORNILLO - 4.4, 3.0 if adelante else -6.8])
        n = np.ceil(np.array([8.8, 8.8, 4.6 if adelante else 3.8]) / h).astype(int)
        X = torch.stack(torch.meshgrid(*[torch.arange(int(q), device=DEV) * h + float(a) for q, a in zip(n, lo)], indexing="ij"), -1).reshape(-1, 3)
        x, y, z = X[:, 0] - c, X[:, 1] - lado * Y_TORNILLO, X[:, 2]
        q = torch.hypot(x, y)
        if adelante:
            g = 0.35 + 0.6 * k
            hexa = torch.stack([(x * np.cos(t) + y * np.sin(t)).abs() for t in (g, g + np.pi / 3, g + 2 * np.pi / 3)]).max(0).values - TUERCA / 2
            hexa = torch.maximum(hexa, q + (z - (3.4 + ALTO_TUERCA)) * 1.6 - 3.0)                       # chaflán de arriba
            F = redondo(hexa, (z - (3.4 + ALTO_TUERCA / 2)).abs() - ALTO_TUERCA / 2, 0.15)
            F = torch.maximum(F, -torch.maximum(q - R_ROSCA - 0.12, 5.2 - z))
            F = torch.minimum(F, redondo(q - R_ROSCA, (z - 5.0).abs() - 1.55, 0.25))
        else:
            F = redondo(q - 2.75, (z + 4.6).abs() - 1.15, 0.7)
            ranura = torch.minimum(torch.maximum(x.abs() - 1.4, y.abs() - 0.42), torch.maximum(y.abs() - 1.4, x.abs() - 0.42))
            F = torch.maximum(F, -torch.maximum(ranura, z + 5.0))
        m += malla(F, n.tolist(), lo, h, 2200 if adelante else 1500, 0.08)
    return m


# assemble_parts.py
MATERIAL = {"jaula": "amarillo", "tuercas": "acero_claro", "tornillos": "acero_claro"}
CHOQUE = ("solido",)                                                                           # en vez de las piezas


def main():
    global Z_GANCHO
    campos, d, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    Q = leer_campos(campos)
    T2, T3 = (np.array(json.loads((d / f"refinado_v{k}" / "marcos.json").read_text())["T_herramienta_tableroA"]) for k in (2, 3))
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = Q["marco"] / 1000, Q["centro"]
    M = T3 @ np.linalg.inv(T2) @ M                                                             # mm de la jaula -> m de refinado_v3
    v3 = o3d.io.read_triangle_mesh(str(d / "refinado_v3" / "malla.ply"))
    V = (np.asarray(v3.vertices) - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T
    k = (V[:, 1] > 45) & (V[:, 0] < 30)
    Z_GANCHO = float(np.median(V[k, 2]))
    print(f"gancho a z = {Z_GANCHO:.1f} mm")
    for nombre, m in (("jaula", plastico(Q)), ("solido", plastico(Q, True)), ("tuercas", herrajes(True)), ("tornillos", herrajes(False))):
        m.transform(M)
        m.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out / f"{nombre}.ply"), m)
        c = 1000 * np.r_[m.get_min_bound(), m.get_max_bound()]
        print(json.dumps({"pieza": nombre, "caja_mm": c.round(1).tolist(), "caras": len(m.triangles), "cerrada": bool(m.is_edge_manifold(allow_boundary_edges=False))}), flush=True)


if __name__ == "__main__":
    main()
