#!/usr/bin/env python3
"""Fusión por caras: una TSDF por cara de la herramienta y el sólido es lo que queda entre las dos (el máximo de las dos distancias).

Con una sola TSDF para todo, en una hoja de 2–3 mm las tomas de un lado cancelan a las del otro y la hoja desaparece (tijera real, 2026-12-30). Aquí cada cara
promedia solo lo suyo; lo que una cara no ve por estar detrás de su superficie se da por lleno, y lo decide la otra. El taco se va solo: del otro lado hay aire.

Una herramienta parada sobre el tablero (rociador) tiene una sola pasada, vista de todos lados: ahí el sólido es todo lo que ninguna toma vio vacío, cortado a
``--piso-mm`` del tablero. Sale cerrado, con la base plana.

La grilla está en el marco de la primera pasada (z hacia abajo). Solo NumPy, OpenCV y PyTorch con GPU; la malla sale con *surface nets*, sin bibliotecas extra.
"""
import cv2
import numpy as np
import torch


class Grid:
    def __init__(self, lo, hi, voxel, dev="cuda"):
        self.lo, self.v, self.dev = np.asarray(lo, float), float(voxel), dev
        self.n = np.ceil((np.asarray(hi, float) - self.lo) / voxel).astype(int)
        ax = [torch.arange(n, device=dev, dtype=torch.float32) * self.v + float(a) for n, a in zip(self.n, self.lo)]
        self.X = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)


def prepare(z, K):
    """Profundidad (m) -> (profundidad suavizada, coseno entre la superficie y el rayo, peso). Peso bajo cerca de los saltos: ahí la D435i mezcla los dos lados."""
    near, far = cv2.erode(z, np.ones((3, 3), np.uint8)), cv2.dilate(z, np.ones((3, 3), np.uint8))
    ok = (z > 0) & (near > 0)
    edge = ok & (far - near > 0.006)
    s = np.where(ok, cv2.bilateralFilter(z, 5, 0.004, 2.0), 0).astype(np.float32)
    gy, gx = np.gradient(cv2.GaussianBlur(s, (5, 5), 1.2))
    d = np.maximum(s, 1e-3)
    zx, zy = gx * K[0, 0] / d, gy * K[1, 1] / d                              # pendiente respecto del plano de la imagen
    cos = 1 / np.sqrt(1 + zx ** 2 + zy ** 2)
    return s, np.where(edge, 0.5, np.clip(cos, 0.2, 1)).astype(np.float32), np.where(ok, np.where(edge, 0.08, np.clip(cos, 0.1, 1) ** 2), 0).astype(np.float32)


@torch.no_grad()
def fuse_face(views, grid, trunc=0.003):
    """``views``: (T_cam_grilla, profundidad m, K, máscara de píxeles que no valen o None). -> (distancia media en unidades de ``trunc``, peso)."""
    D = torch.zeros(len(grid.X), device=grid.dev)
    W = torch.zeros_like(D)
    for T, z, K, hide in views:
        s, cos, w = prepare(z, K)
        if hide is not None:
            w = np.where(hide, 0, w).astype(np.float32)
        im = torch.tensor(np.stack([s, cos, w]), device=grid.dev)
        T = torch.tensor(T, dtype=torch.float32, device=grid.dev)
        for a in range(0, len(grid.X), 6_000_000):
            q = grid.X[a:a + 6_000_000] @ T[:3, :3].T + T[:3, 3]
            u, v = torch.round(q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2]).long(), torch.round(q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]).long()
            ok = (u >= 0) & (v >= 0) & (u < s.shape[1]) & (v < s.shape[0])
            i = torch.nonzero(ok).ravel()
            m = im[:, v[i], u[i]]
            d = (m[0] - q[i, 2]) * m[1] / trunc
            k = (m[2] > 0) & (d > -1)
            i, d, w = i[k] + a, d[k].clamp(max=1), m[2][k]
            D[i] += d * w
            W[i] += w
    return torch.where(W > 0, D / W.clamp(min=1e-6), torch.full_like(D, -1)), W


def solid(faces, grid, w_min=1.5, floor=None):
    """Intersección de las caras. ``faces``: [(distancia, peso)]. Lo que nadie vio y lo que queda bajo ``floor`` (z de la grilla, hacia abajo) es aire."""
    F = torch.full((len(grid.X),), -1.0, device=grid.dev)
    seen = torch.zeros_like(F)
    for d, w in faces:
        F = torch.maximum(F, torch.where(w >= w_min, d, torch.full_like(d, -1)))
        seen += (w >= w_min).float()
    F = torch.where(seen == 0, torch.full_like(F, 1), F)
    F = F.reshape(*grid.n)
    F[[0, -1]] = 1
    F[:, [0, -1]] = 1
    F[:, :, [0, -1]] = 1
    return F.cpu().numpy()


def biggest(F):
    """Deja la pieza más grande (F < 0) y rellena las burbujas de adentro: aire que no llega al borde de la grilla."""
    from scipy.ndimage import label
    lab, n = label(F < 0)
    if n > 1:
        F = np.where((F < 0) & (lab != 1 + np.bincount(lab.ravel())[1:].argmax()), 1, F)
    lab, n = label(F >= 0)
    if n > 1:
        F = np.where((F >= 0) & (lab != lab[0, 0, 0]), -1, F)
    return F.astype(np.float32)


def surface_nets(F, lo, voxel):
    """Malla de F = 0 (negativo = adentro): un vértice por celda que cruza la superficie, en el promedio de sus cruces. -> (V, triángulos hacia afuera)."""
    s = F < 0
    c = np.zeros(tuple(np.array(F.shape) - 1), np.int8)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                c += s[i:F.shape[0] - 1 + i, j:F.shape[1] - 1 + j, k:F.shape[2] - 1 + k]
    cells = np.argwhere((c > 0) & (c < 8))
    ids = np.full(c.shape, -1, np.int64)
    ids[tuple(cells.T)] = np.arange(len(cells))
    S, N = np.zeros((len(cells), 3)), np.zeros(len(cells))
    corner = [np.array(x) for x in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))]
    for a in corner:
        for ax in range(3):
            if a[ax]:
                continue
            b = a.copy()
            b[ax] = 1
            fa, fb = F[tuple((cells + a).T)], F[tuple((cells + b).T)]
            k = (fa < 0) != (fb < 0)
            t = np.where(k, fa / np.where(k, fa - fb, 1), 0)
            S[k] += (a + t[:, None] * (b - a))[k]
            N += k
    V = (cells + S / N[:, None]) * voxel + lo
    tris = []
    for ax in range(3):                                                      # cada arista que cruza da un cuadrilátero con las 4 celdas que la rodean
        o1, o2 = [i for i in range(3) if i != ax]
        cut = [slice(1, -1)] * 3
        cut[ax] = slice(0, -1)
        nxt = list(cut)
        nxt[ax] = slice(1, None)
        A, B = s[tuple(cut)], s[tuple(nxt)]
        e = np.argwhere(A != B)
        base = e + np.array([0 if i == ax else 1 for i in range(3)])
        inside = A[tuple(e.T)]
        q = []
        for d1, d2 in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            p = base.copy()
            p[:, o1] += d1
            p[:, o2] += d2
            q.append(ids[tuple(p.T)])
        q = np.stack(q, 1)
        flip = inside if ax != 1 else ~inside
        q = np.where(flip[:, None], q, q[:, ::-1])
        tris += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return V, np.concatenate(tris)


def height(F, z, from_top):
    """Altura de la primera superficie de una cara en cada columna de la grilla (nan si no la hay). ``z``: coordenada de cada capa, hacia abajo."""
    f, zz = (F, z) if from_top else (F[:, :, ::-1], z[::-1])
    k = (f[:, :, :-1] > 0) & (f[:, :, 1:] <= 0) & (f[:, :, 1:] > -0.98)
    i, ok = k.argmax(2), k.any(2)
    I, J = np.indices(ok.shape)
    a, b = f[I, J, i], f[I, J, np.minimum(i + 1, len(z) - 1)]
    return np.where(ok, zz[i] + a / np.where(ok, a - b, 1) * (zz[1] - zz[0]), np.nan)


def without_block(M, cell):
    """Mapa de alturas de una pasada sin el taco: su cara de arriba es plana, ancha y redonda. Dentro de ese círculo queda solo lo que sobresale 2,5 mm o más."""
    from depth_color import block_top
    top = block_top(M)
    if top > -0.0145:
        return M                                                             # sin taco
    top = float(np.median(M[np.isfinite(M) & (np.abs(np.nan_to_num(M) - top) < 0.003)]))
    seen = np.isfinite(M).astype(np.uint8)
    cs, _ = cv2.findContours(cv2.morphologyEx(seen, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    P = np.concatenate(cs)[:, 0].astype(float)
    P = P[[np.abs(np.nan_to_num(M[max(0, y - 4):y + 5, max(0, x - 4):x + 5]) - top).min() < 0.003 for x, y in P.astype(int)]]      # bordes a la altura del taco
    if len(P) < 60:
        return M
    # el círculo que pasa por más puntos del borde: aunque la herramienta tape casi todo el taco, algún arco se ve
    q = P[np.random.default_rng(0).integers(0, len(P), (6000, 3))]
    a, b = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    d = 2 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    d = np.where(np.abs(d) < 1e-6, np.nan, d)
    a2, b2 = (a ** 2).sum(1), (b ** 2).sum(1)
    c = q[:, 0] + np.stack([b[:, 1] * a2 - a[:, 1] * b2, a[:, 0] * b2 - b[:, 0] * a2], 1) / d[:, None]
    r = np.linalg.norm(c - q[:, 0], axis=1)
    ok = np.isfinite(r) & (r * cell > 0.030) & (r * cell < 0.050)
    if not ok.any():
        return M
    c, r = c[ok], r[ok]
    votes = np.array([(np.abs(np.linalg.norm(P - k, axis=1) - h) < 0.0010 / cell).sum() for k, h in zip(c, r)])
    k = votes.argmax()
    circle = cv2.circle(np.zeros_like(seen), tuple(int(round(x)) for x in c[k]), int(np.ceil(r[k] + 0.003 / cell)), 1, -1)
    print(f"  taco: {-1000 * top:.1f} mm de alto, radio {1000 * r[k] * cell:.1f} mm ({votes[k]} de {len(P)} puntos del borde)", flush=True)
    return np.where((circle > 0) & (np.nan_to_num(M) > top - 0.0025), np.nan, M)


def clean_map(d, cell, tacos=None):
    """Mapa de alturas de una pasada sin los tacos. En la hoz la altura no alcanza (la hoja mide 2 mm y apoya en un rollo blanco; el mango, en uno negro más bajo): dentro del
    círculo del rollo blanco queda lo que no es blanco y sobresale 0,7 mm; dentro del negro, lo que sobresale 3,5 mm. ``tacos``: "blanco y negro" o None (un rollo, por altura)."""
    from depth_color import top_color, top_map
    M, cell = top_map(d, cell=cell)
    if not tacos:
        return without_block(M, cell), cell
    c, h = np.nan_to_num(top_color(d, M, cell, 40), nan=128), -np.nan_to_num(M)

    def disc(mask):
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
        big = np.isin(lab, [k for k in range(1, n) if st[k, 4] * cell ** 2 > 1.5e-4])
        if not big.any():
            return np.zeros(M.shape, bool), 0.0
        (x, y), r = cv2.minEnclosingCircle(np.argwhere(big)[:, ::-1].astype(np.float32))
        print(f"  rollo de {1000 * np.median(h[big]):.1f} mm de alto, radio {1000 * r * cell:.1f} mm", flush=True)
        return cv2.circle(np.zeros(M.shape, np.uint8), (int(round(x)), int(round(y))), int(np.ceil(r + 0.0015 / cell)), 1, -1) > 0, float(np.median(h[big]))
    seen = np.isfinite(M)
    W, hw = disc(seen & (c[..., 2] > 185) & (c[..., 1] < 60) & (h < 0.027))
    B, hb = disc(seen & (c[..., 2] < 75) & (h < 0.0235))
    keep = seen & ~(W & ((c[..., 2] > 185) | (h < hw + 0.0007))) & ~(B & (h < hb + 0.0035))
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(keep)
    keep = np.isin(lab, [k for k in range(1, n) if st[k, 4] * cell ** 2 > 3e-5]).astype(np.uint8)          # sin migajas del borde del rollo
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    return np.where((lab == 1 + st[1:, 4].argmax()) & (keep > 0), M, np.nan), cell


def median_height(passes, G, tacos=None):
    """Altura de una cara en cada columna de la grilla, con la mediana de las tomas de arriba (depth_color.top_map) en vez del promedio de la TSDF: en una hoja de 6 mm
    unas pocas tomas ven el tablero por el borde y el promedio la borra; la mediana no. ``passes``: [(carpeta, pose en la grilla)]."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "capture"))
    from depth_color import AREA
    P = []
    for d, T in passes:
        M, cell = clean_map(d, G.v, tacos)
        i, j = np.nonzero(np.isfinite(M))
        P.append(np.c_[AREA[0][0] + (i + 0.5) * cell, AREA[0][1] + (j + 0.5) * cell, M[i, j]] @ T[:3, :3].T + T[:3, 3])
    P = (np.concatenate(P) - G.lo) / G.v
    i, j = np.round(P[:, 0]).astype(int), np.round(P[:, 1]).astype(int)
    k = (i >= 0) & (j >= 0) & (i < G.n[0]) & (j < G.n[1])
    s, w = np.zeros(G.n[:2], np.float32), np.zeros(G.n[:2], np.float32)
    np.add.at(s, (i[k], j[k]), P[k, 2])
    np.add.at(w, (i[k], j[k]), 1)
    full = cv2.morphologyEx((w > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    s, w = cv2.GaussianBlur(s, (3, 3), 0.8), cv2.GaussianBlur(w, (3, 3), 0.8)
    return np.where(full & (w > 1e-3), s / np.maximum(w, 1e-6), np.nan) * G.v + G.lo[2]


def light_metal(passes, G, z, n=10):
    """Columnas de la grilla con metal claro (gancho y resorte de la tijera roja), según las ``n`` fotos más de arriba de una cara. ``z``: altura de la herramienta ahí."""
    import json
    i, j = np.nonzero(np.isfinite(z))
    P, S = np.c_[G.lo[0] + i * G.v, G.lo[1] + j * G.v, z[i, j]], []
    for d, T in passes:
        c = d / "correccion"
        l, paper = json.loads((c / "lente.json").read_text()), np.array(json.loads((d / "meta.json").read_text())["camara"].get("papel_bgr", [200] * 3), float)
        K, D, fr = np.array(l["K"]), np.array(l["D"]), [f for f in json.loads((c / "frames.json").read_text()) if f["error_px"] < 0.8]
        fr.sort(key=lambda f: np.linalg.norm((np.array(f["T_board_cam"])[:2, 3] - [0.162, 0.126])) / -f["T_board_cam"][2][3])
        for f in fr[:n]:
            M = np.linalg.inv(T @ np.array(f["T_board_cam"]))
            u = cv2.projectPoints(P.reshape(-1, 1, 3), cv2.Rodrigues(M[:3, :3])[0], M[:3, 3], K, D)[0].reshape(-1, 2)
            im = np.clip(cv2.imread(str(d / "color" / f"{f['i']:05d}.png")) * (200 / paper), 0, 255).astype(np.uint8)
            u = np.round(u).astype(int).clip(0, [im.shape[1] - 1, im.shape[0] - 1])
            S.append(cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2HSV)[u[:, 1], u[:, 0]])
    S, out = np.median(np.stack(S), 0), np.zeros(z.shape, np.uint8)
    out[i, j] = (S[:, 2] > 90) & (S[:, 1] < 90)
    return cv2.morphologyEx(cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0


def add_blades(F, za, zb, lo, voxel, thickness, trunc=0.003):
    """Agrega un espesor mínimo a lo delgado (hojas, resorte), alrededor del plano medio entre las dos caras.

    La D435i ve hundidas las piezas delgadas y oscuras: en la hoja negra de la tijera, 2–3 mm por lado, y las dos caras se cruzan. El corrimiento es parecido de los
    dos lados, así que el plano medio queda en su lugar. ``thickness``: espesor medido con el calibre (m), uno solo o uno por columna."""
    z, t = lo[2] + np.arange(F.shape[2]) * voxel, zb - za
    oval = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(mm / 1000 / voxel) | 1,) * 2)
    both = cv2.morphologyEx((np.nan_to_num(t, nan=-1) > -0.020).astype(np.uint8), cv2.MORPH_OPEN, oval(2.5))
    # puntas que ve una sola cara, lejos de lo grueso (ahí serían rebabas del borde)
    thick = cv2.dilate((np.nan_to_num(t) > 0.006).astype(np.uint8), oval(9))
    one = cv2.morphologyEx(((np.isfinite(za) | np.isfinite(zb)) & (thick == 0)).astype(np.uint8), cv2.MORPH_OPEN, oval(2.5))
    n, lab, st, _ = cv2.connectedComponentsWithStats(both | one)
    both = both.astype(np.float32)
    R = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)
    val = np.where(both > 0, (np.nan_to_num(za) + np.nan_to_num(zb)) / 2, 0).astype(np.float32)
    mid, w = np.zeros_like(val), np.zeros_like(val)
    for s, k in ((0.0012, 1.0), (0.004, 1e-3), (0.012, 1e-6)):                # donde falta una cara, el plano sigue el de alrededor
        mid += k * cv2.GaussianBlur(val, (0, 0), s / voxel)
        w += k * cv2.GaussianBlur(both, (0, 0), s / voxel)
    mid = mid / np.maximum(w, 1e-12)
    R = cv2.morphologyEx(R, cv2.MORPH_CLOSE, oval(3.5))
    edge = (cv2.distanceTransform(R, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - R, cv2.DIST_L2, 5)) * voxel                    # + adentro del contorno
    half = np.clip(0.0004 + 0.7 * edge, 0, thickness / 2)                    # canto afinado, como el de una hoja
    sheet = np.maximum(np.abs(z[None, None] - mid[..., None]) - half[..., None], -edge[..., None]) / trunc
    return np.minimum(F, np.clip(sheet, -1, 1)), t, R


def even_outline(F, G, thickness, sigma_mm=1.6, slim_mm=3.5):
    """Contorno parejo, como el de la hoz: la cámara mezcla la herramienta con el fondo en los bordes y los deja dentados, 1 mm para cada lado cada 3–5 mm.

    El borde en planta es el del sólido (las dos caras juntas), suavizado; lo angosto (puntas, a menos de ``slim_mm`` del borde) queda como está, porque
    se acortaría. Lo que sobra se corta y lo que falta se completa con una lámina en el plano medio."""
    signed = lambda m: (cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m.astype(np.uint8), cv2.DIST_L2, 5)) * G.v
    plan = cv2.morphologyEx((F < 0).any(2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    sd = signed(plan)
    core = cv2.dilate((cv2.distanceTransform(plan, cv2.DIST_L2, 5) * G.v > slim_mm / 1000).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.009 / G.v) + 1,) * 2))
    k = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 0.002 / G.v)
    even = k * cv2.GaussianBlur(sd.astype(np.float32), (0, 0), sigma_mm / 1000 / G.v) + (1 - k) * cv2.GaussianBlur(sd.astype(np.float32), (0, 0), 0.0006 / G.v)
    z = G.lo[2] + np.arange(F.shape[2]) * G.v
    inside = F < 0
    top, bot = z[inside.argmax(2)], z[len(z) - 1 - inside[:, :, ::-1].argmax(2)]
    val, w = np.where(plan > 0, (top + bot) / 2, 0).astype(np.float32), (plan > 0).astype(np.float32)
    mid = cv2.GaussianBlur(val, (0, 0), 0.0015 / G.v) / np.maximum(cv2.GaussianBlur(w, (0, 0), 0.0015 / G.v), 1e-6)
    t = np.where(plan > 0, bot - top, 0).astype(np.float32)
    t = np.clip(0.8 * cv2.GaussianBlur(t, (0, 0), 0.0015 / G.v) / np.maximum(cv2.GaussianBlur(w, (0, 0), 0.0015 / G.v), 1e-6), thickness if np.isscalar(thickness) else thickness, None)
    half = np.clip(0.0004 + 0.7 * even, 0, t / 2)
    sheet = np.maximum(np.abs(z[None, None] - mid[..., None]) - half[..., None], -even[..., None]) / 0.003
    miss = ((even > 0) & (sd < 0.0008))[..., None]                           # solo junto al borde
    F = np.where(miss, np.minimum(F, np.clip(sheet, -1, 1)), F)
    print(f"contorno: se corta {1e6 * G.v ** 2 * ((sd > 0) & (even < 0)).sum():.0f} mm² y se completan {1e6 * G.v ** 2 * ((sd < 0) & (even > 0)).sum():.0f}, de {1e6 * G.v ** 2 * plan.sum():.0f}", flush=True)
    return np.maximum(F, np.clip(-even[..., None] / 0.003, -1, 1)).astype(np.float32)


def load_views(d, T_A, max_px=0.9, max_adv=0.8, sunk=(0.0, 0.0), col=None):
    """Tomas de una pasada corregida para ``fuse_face``: pose de la cámara de profundidad en la grilla, profundidad con su escala, y la placa de la pieza tapada.

    ``sunk``: mm que la D435i hunde el material de color parejo (``col``) y el resto. Depende del material: 1,8 mm en el plástico rojo brillante y 0,8 en el metal
    (medido con los contornos y con detalles ubicados en las fotos, comprobar_puntos.py)."""
    import json
    if col and sunk[0] != sunk[1]:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "capture"))
        from depth_color import color_mask
        l, paper = json.loads((d / "correccion" / "lente.json").read_text()), np.array(json.loads((d / "meta.json").read_text())["camara"].get("papel_bgr", [200] * 3), float)
        Kc = np.array(l["K_fabrica"])
        remap = cv2.initUndistortRectifyMap(np.array(l["K"]), np.array(l["D"]), None, Kc, (l["w"], l["h"]), cv2.CV_32FC1)
    c, I = d / "correccion", json.loads((d / "intrinsics.json").read_text())
    e, X = json.loads((c / "informe.json").read_text())["escala_profundidad"], np.array(json.loads((c / "extrinseca.json").read_text())["T_color_profundidad"])
    k, plates = I["depth"], [np.array(v["T"]) for v in json.loads((c / "pieza.json").read_text()).values()]
    K, out = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]]), []
    h, z0, z1 = 0.0235, 0.002, -0.006
    box = np.array([[a, b, q] for a in (-h, h) for b in (-h, h) for q in (z0, z1)])
    for f in json.loads((c / "frames.json").read_text()):
        if f["error_px"] > max_px or f["avance_mm"] > max_adv:
            continue
        z = cv2.imread(str(d / "depth" / f"{f['i']:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * I["depth_units_m"]
        z, Tc = np.where(z > 0, (z - e["desplazamiento_m"]) / e["factor"], 0).astype(np.float32), np.array(f["T_board_cam"]) @ X
        if col and sunk[0] != sunk[1]:                                       # el color de cada píxel de profundidad, a la distancia media de la herramienta
            m = color_mask(cv2.remap(cv2.imread(str(d / "color" / f"{f['i']:05d}.png")), *remap, cv2.INTER_LINEAR), paper, col)
            Hm = Kc @ (X[:3, :3] + np.outer(X[:3, 3], [0, 0, 1]) / float(np.median(z[z > 0]))) @ np.linalg.inv(K)
            m = cv2.warpPerspective(m, Hm, (z.shape[1], z.shape[0]), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            z = np.where(z > 0, z - np.where(m > 0, *sunk) / 1000, 0).astype(np.float32)
        elif sunk[1]:
            z = np.where(z > 0, z - sunk[1] / 1000, 0).astype(np.float32)
        Ti, hide = np.linalg.inv(Tc), np.zeros(z.shape, np.uint8)
        for M in plates:
            q = (box @ M[:3, :3].T + M[:3, 3]) @ Ti[:3, :3].T + Ti[:3, 3]
            cv2.fillConvexPoly(hide, np.round(cv2.convexHull((q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(np.float32))).astype(np.int32), 1)
        out.append((np.linalg.inv(T_A @ Tc), z, K, hide > 0 if plates else None))
    return out


def write_ply(path, V, T):
    with open(path, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(T)}\n"
                "property list uchar int vertex_indices\nend_header\n".encode())
        f.write(V.astype("<f4").tobytes())
        r = np.empty(len(T), dtype=[("n", "u1"), ("i", "<i4", 3)])
        r["n"], r["i"] = 3, T
        f.write(r.tobytes())


def main():
    import argparse
    import json
    import time
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tool", type=Path)
    ap.add_argument("--union", type=Path, help="por defecto, <herramienta>/union.json")
    ap.add_argument("--voxel", type=float, default=0.0005)
    ap.add_argument("--trunc", type=float, default=0.003)
    ap.add_argument("--hoja-mm", type=float, nargs="+", help="espesor de lo delgado, con calibre: uno solo, o el de lo oscuro y el del metal claro; 0 = no tocarlo. "
                    "Por defecto, hoja_mm de herramientas.yaml")
    ap.add_argument("--piso-mm", type=float, default=4.0, help="herramienta parada: alto sobre el tablero que se da por base (la hoja y su ruido)")
    ap.add_argument("--borde-crudo", action="store_true", help="no emparejar el contorno")
    ap.add_argument("--hundido-mm", type=float, nargs=2, help="lo que la profundidad hunde el color parejo y el resto; por defecto, hundido_mm de herramientas.yaml")
    ap.add_argument("--margen", type=float, default=0.012, help="m que se dejan alrededor de la herramienta")
    ap.add_argument("--out", type=Path, help="malla PLY en el marco de la primera pasada; por defecto, <herramienta>/malla_caras.ply")
    a = ap.parse_args()
    t, un = time.time(), a.union or a.tool / "union.json"
    if not un.exists():                                                      # una sola pasada: parada sobre el tablero
        d = [p.parent.parent for p in a.tool.glob("*/correccion/informe.json")]
        assert len(d) == 1, "sin union.json hace falta que haya una sola pasada"
        views = load_views(d[0], np.eye(4))
        G = Grid((-0.06, -0.06, -0.38), (0.40, 0.33, 0.0), 0.004)
        D, W = fuse_face(views[::6], G, 0.012)
        F = biggest(torch.where((W >= 1.5) & (G.X[:, 2] < -0.012), D, torch.where(G.X[:, 2] < -0.012, -1.0, 1.0)).reshape(*G.n).cpu().numpy())
        i = np.argwhere(F < 0)
        lo, hi = G.lo + i.min(0) * G.v - a.margen, G.lo + (i.max(0) + 1) * G.v + a.margen
        G = Grid(lo, [hi[0], hi[1], 0.004], a.voxel)
        print(f"herramienta parada de {np.round(1000 * (hi - lo - 2 * a.margen)).tolist()} mm; grilla {G.n.tolist()} | {time.time() - t:.0f} s", flush=True)
        D, W = fuse_face(views, G, a.trunc)
        F, seen = torch.where(W >= 1.5, D, -1.0).reshape(*G.n), (W >= 1.5).reshape(*G.n)
        s, pool = (F < 0).float()[None, None], lambda x: torch.nn.functional.max_pool3d(x, 7, 1, 3)
        F = torch.where((s[0, 0] > 0) & ~seen & (pool(-pool(-s))[0, 0] <= 0), 1.0, F)                       # migajas de lo que nadie vio (debajo del pico o del mango)
        F = torch.where(G.X[:, 2].reshape(*G.n) > -a.piso_mm / 1000, 1.0, F).cpu().numpy()
        F[[0, -1]], F[:, [0, -1]], F[:, :, [0, -1]] = 1, 1, 1
        V, T = surface_nets(biggest(F), G.lo, a.voxel)
        V[:, 2] = np.where(V[:, 2] > -a.piso_mm / 1000 - 0.75 * a.voxel, 0.0, V[:, 2])                      # el corte baja hasta el tablero: base plana en z = 0
        out = a.out or a.tool / "malla_caras.ply"
        write_ply(out, V, T)
        (a.tool / "union.json").write_text(json.dumps({"metodo": "una sola pasada, herramienta parada", "T": {d[0].name: np.eye(4).tolist()}, "caras": [[d[0].name]], "error_mm": 0.0}, indent=1))
        print(f"{len(views)} tomas, {len(V)} vértices, {len(T)} triángulos | {time.time() - t:.0f} s\nescrito {out}", flush=True)
        return
    u = json.loads(un.read_text())
    if len(u["caras"]) == 1:
        raise SystemExit("una sola pasada: borra union.json para rehacerla")
    import yaml
    conf = yaml.safe_load((Path(__file__).resolve().parents[1] / "capture" / "herramientas.yaml").read_text()).get(a.tool.name, {})
    sunk = a.hundido_mm or conf.get("hundido_mm", (0.0, 0.0))
    faces = [[(n, load_views(a.tool / n, np.array(u["T"][n]), sunk=sunk, col=conf.get("contorno"))) for n in g] for g in u["caras"]]
    assert len(faces) == 2, "hacen falta las dos caras"
    # tamaño: donde las dos caras ven algo sobre el tablero, con una grilla gruesa
    G = Grid((-0.06, -0.06, -0.10), (0.40, 0.33, -0.008), 0.002)
    maps = [[(a.tool / n, np.array(u["T"][n])) for n, _ in g] for g in faces]
    H = [median_height(m, G, conf.get("tacos")) for m in maps]
    th = H[1] - H[0]
    n, lab, st, _ = cv2.connectedComponentsWithStats((np.isfinite(th) & (np.nan_to_num(th) > -0.022)).astype(np.uint8))
    R = lab == 1 + st[1:, 4].argmax()                                        # generoso: el recorte fino lo hace la grilla fina
    i, j = np.nonzero(R)
    zs = np.concatenate([H[0][R], H[1][R]])
    lo = np.array([G.lo[0] + i.min() * G.v, G.lo[1] + j.min() * G.v, np.nanpercentile(zs, 1)]) - a.margen
    hi = np.array([G.lo[0] + i.max() * G.v, G.lo[1] + j.max() * G.v, min(-0.008, np.nanpercentile(zs, 99) + a.margen)]) + [a.margen, a.margen, 0]
    G = Grid(lo, hi, a.voxel)
    print(f"herramienta de {1000 * (i.max() - i.min()) * 0.002:.0f} x {1000 * (j.max() - j.min()) * 0.002:.0f} mm; grilla {G.n.tolist()} | {time.time() - t:.0f} s", flush=True)
    D = [fuse_face([v for _, vs in g for v in vs], G, a.trunc) for g in faces]
    F = solid(D, G)
    hoja = a.hoja_mm or conf.get("hoja_mm", [0.0])
    if hoja[0]:
        za, zb = [median_height(m, G, conf.get("tacos")) for m in maps]
        t_mm = hoja[0]
        if len(hoja) > 1 and hoja[1] != hoja[0]:                             # una hoja oscura delgada y un gancho claro grueso: cada uno con lo suyo
            k = light_metal(maps[0], G, np.where(np.isfinite(za), za, zb)).astype(np.float32)
            t_mm = hoja[0] + (hoja[1] - hoja[0]) * cv2.GaussianBlur(k, (0, 0), 0.0008 / a.voxel)
            print(f"metal claro en el {100 * k.sum() / np.isfinite(np.fmax(za, zb)).sum():.0f} % de la planta, con {hoja[1]:g} mm; lo oscuro, con {hoja[0]:g}", flush=True)
        F, th, R = add_blades(F, za, zb, G.lo, a.voxel, t_mm / 1000, a.trunc)
        if not a.borde_crudo:
            F = even_outline(biggest(F), G, t_mm / 1000)
        F[[0, -1]], F[:, [0, -1]], F[:, :, [0, -1]] = 1, 1, 1
    V, T = surface_nets(biggest(F), G.lo, a.voxel)
    out = a.out or a.tool / "malla_caras.ply"
    write_ply(out, V, T)
    print(f"{sum(len(vs) for g in faces for _, vs in g)} tomas, {len(V)} vértices, {len(T)} triángulos | {time.time() - t:.0f} s\nescrito {out}", flush=True)


if __name__ == "__main__":
    main()
