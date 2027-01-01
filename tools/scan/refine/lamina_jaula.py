#!/usr/bin/env python3
"""Jaula del recolector como lo que es: una lámina de plástico de espesor constante con ventanas, y no el volumen astillado que deja el tallado por siluetas (casco.py).

    python3 tools/scan/refine/lamina_jaula.py datasets/scans/recolector --modelo refinado_v2 --out datasets/scans/recolector/malla_lamina.ply

Va después de casco.py. Todo sale de las mismas fotos:
  1. perfil de la jaula (cilindro y cúpula) y relieve sobre él (los dientes salen derechos), con un ajuste robusto y simétrico de la superficie que dejó casco.py;
  2. votos: qué fracción de las fotos ve cada punto de la lámina fuera de la silueta. Una ventana la ven muchas; un reflejo de las lámparas, pocas. Cada pasada manda en
     la mitad que tenía hacia arriba, y cada punto se promedia con su espejo (la pieza es simétrica: el plano se busca, no se supone);
  3. relieve afinado por paralaje: el que hace coincidir los bordes de barras y ventanas en todas las fotos;
  4. lámina con las ventanas recortadas, más el cuello, el gancho y el seguro lateral de la malla de casco.py. Espesor, radio y margen se eligen con fotos que
     construyen, y el parecido se informa con las que no (las mismas que apartó casco.py).
Sale en el tablero de la primera pasada, lista para ``refine.py --malla``.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
import yaml
from scipy import ndimage as ND
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
import casco as C  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DU, W = 0.5, 720                                                           # rejilla sobre la lámina: mm a lo largo y pasos por vuelta
CENTRO, CUELLO, FIN = 150.0, 4.0, 14.0                                     # mm desde el punto de sujeción, a lo largo: centro de la cúpula, dónde empieza la lámina y hasta dónde manda el cuello
CORTE = 0.07                                                               # fracción de fotos que la ven afuera desde la que es ventana


def rayos(sc, o, d):
    h = sc.cast_rays(o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32)))["t_hit"].numpy()
    return h


class Lamina:
    """Coordenadas de la lámina: ``u`` a lo largo del perfil (mm) y ángulo; el punto está a ``D`` mm del perfil, hacia afuera."""

    def __init__(self, sc):
        th = np.radians(np.arange(W) * 360.0 / W)
        abajo = np.radians(np.arange(200, 341, 2))                         # la mitad sin boca
        s = np.arange(CUELLO, CENTRO, 1.0)
        a, b = np.meshgrid(s, abajo, indexing="ij")
        r1 = 90 - rayos(sc, np.stack([a, 90 * np.cos(b), 90 * np.sin(b)], -1), np.stack([0 * a, -np.cos(b), -np.sin(b)], -1))
        lat = np.radians(np.arange(0, 91, 1.0))
        a, b = np.meshgrid(lat, abajo, indexing="ij")
        k = np.stack([np.sin(a), np.cos(a) * np.cos(b), np.cos(a) * np.sin(b)], -1)
        r2 = 90 - rayos(sc, np.array([CENTRO, 0, 0]) + 90 * k, -k)
        fila = lambda r, c: np.array([np.median(v[np.isfinite(v) & (v > c) & (v < 60)]) if (np.isfinite(v) & (v > c) & (v < 60)).sum() > 6 else np.nan for v in r])
        r1, r2 = fila(r1, 12.5), fila(r2, 25.0)
        for r in (r1, r2):
            i = np.arange(len(r))
            r[:] = ND.gaussian_filter1d(np.interp(i, i[np.isfinite(r)], r[np.isfinite(r)]), 3.0, mode="nearest")
        ps, pr = np.r_[s, CENTRO + r2 * np.sin(lat)], np.r_[r1, r2 * np.cos(lat)]
        ps, pr = ND.gaussian_filter1d(ps, 2.0, mode="nearest"), np.maximum(ND.gaussian_filter1d(pr, 2.0, mode="nearest"), 0)
        largo = np.r_[0, np.cumsum(np.hypot(np.diff(ps), np.diff(pr)))]
        self.u = np.arange(0, largo[-1], DU)
        self.s, self.r = np.interp(self.u, largo, ps), np.interp(self.u, largo, pr)
        ts, tr = ND.gaussian_filter1d(np.gradient(self.s), 2.0, mode="nearest"), ND.gaussian_filter1d(np.gradient(self.r), 2.0, mode="nearest")
        q = np.hypot(ts, tr)
        self.ns, self.nr, self.th, self.H = -tr / q, ts / q, th, len(self.u)
        self.i, self.j = np.meshgrid(np.arange(self.H), np.arange(W), indexing="ij")
        self.ct, self.st = np.cos(th)[self.j], np.sin(th)[self.j]
        self.radio = np.maximum(self.r, 3.0)[:, None]

    def puntos(self, n):
        ro = self.r[self.i] + n * self.nr[self.i]
        return np.stack([self.s[self.i] + n * self.ns[self.i], ro * self.ct, ro * self.st], -1)

    def suave(self, a, mm):
        """Promedio con peso gaussiano de ``mm`` milímetros, dando la vuelta en el ángulo (el paso del ángulo depende del radio)."""
        a = ND.gaussian_filter1d(a, mm / DU, axis=0, mode="nearest")
        F = np.fft.rfft(a, axis=1)
        sig = np.minimum(mm / self.radio[:, 0], 1.2)
        return np.fft.irfft(F * np.exp(-0.5 * (np.arange(F.shape[1])[None] * sig[:, None]) ** 2), W, axis=1)


def relieve(L, sc, espejo):
    """Distancia del perfil a la superficie de casco.py, sin sus astillas: ajuste cuadrático local y robusto por nodos, con cada punto y su espejo."""
    dr = -np.stack([L.ns[L.i], L.nr[L.i] * L.ct, L.nr[L.i] * L.st], -1)
    d = 22.0 - rayos(sc, L.puntos(22.0), dr)
    ok = np.isfinite(d) & (d > -4)
    base, v = L.puntos(0.0), np.stack([d, d[:, espejo]])
    w = np.stack([ok, ok[:, espejo]])
    paso = np.maximum(1, np.round(1.0 / (L.radio[:, 0] * 2 * np.pi / W)).astype(int))
    pick = (L.i % 2 == 0) & (L.j % paso[L.i] == 0)
    P = np.concatenate([base[pick & w[k]] for k in (0, 1)])
    y = np.concatenate([v[k][pick & w[k]] for k in (0, 1)])
    tree = cKDTree(P)
    iu, jt = np.arange(0, L.H, 8), np.arange(0, W, 8)
    out = np.full((len(iu), len(jt)), np.nan)
    for a, i in enumerate(iu):
        for b, j in enumerate(jt):
            idx = np.array(tree.query_ball_point(base[i, j], 11.0))
            if len(idx) < 50:
                continue
            q = (P[idx] - base[i, j]) / 11.0
            tu = np.array([L.nr[i], -L.ns[i] * L.ct[i, j], -L.ns[i] * L.st[i, j]])
            X, Y = q @ tu, q @ np.array([0, -L.st[i, j], L.ct[i, j]])
            A, w0 = np.stack([np.ones_like(X), X, Y, X * X, X * Y, Y * Y], 1), 1 - (q ** 2).sum(1)
            z, ww = y[idx], w0.copy()
            for _ in range(14):
                Aw = A * ww[:, None]
                x = np.linalg.solve(Aw.T @ A + np.diag([1e-6, 1e-3, 1e-3, 0.02, 0.02, 0.02]) * len(z), Aw.T @ z)
                e = np.abs(z - A @ x)
                ww = w0 * np.clip(1 - (e / (3.5 * max(1.4826 * np.median(e), 0.25))) ** 2, 0, 1) ** 2
            out[a, b] = x[0]
    n = out.shape[1]
    ancho = np.pad(np.pad(out, ((0, 0), (8, 8)), "wrap"), ((4, 4), (0, 0)), "edge")
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        med = ND.generic_filter(ancho, np.nanmedian, (5, 7))[4:-4, 8:-8]
    bad = np.isnan(out) | (np.abs(out - med) > 1.5)
    nodos = base[iu][:, jt]
    t2 = cKDTree(nodos[~bad])
    dist, k = t2.query(nodos[bad], k=6)
    p = 1 / np.maximum(dist, 1.0) ** 2
    out[bad] = (out[~bad][k] * p).sum(1) / p.sum(1)
    O = np.tile(out, (1, 3))
    D = ND.map_coordinates(O, np.stack(np.meshgrid(np.arange(L.H) / 8, n + np.arange(W) / 8, indexing="ij")), order=3, mode="nearest")
    D = L.suave(0.5 * (D + D[:, espejo]), 2.5)
    # la corona sigue desde el cilindro y se cierra de a poco: su punta queda 2 mm hacia adentro (medido en las fotos, corte por el plano de simetría). La malla de casco.py la
    # deforma, así que ahí el relieve es el del tramo anterior con esa curva
    a0, a1, lim = [int(np.argmin(abs(L.s[: L.H // 2 + 60] - x))) for x in (70, 86, 121)]
    g = np.clip((np.degrees(L.th) - 48) / 8, 0, 1) * np.clip((132 - np.degrees(L.th)) / 8, 0, 1)
    rr = np.interp(np.arange(L.H), [a1 - 6, a1 + 2, lim, lim + 10], [0, 1, 1, 0])[:, None] * g[None]
    corona = np.median(D[a0:a1], 0)[None] - 0.0055 * np.clip(L.s - 88, 0, 20)[:, None] ** 2
    return D * (1 - rr) + corona * rr, float(bad.mean())


class Votos:
    """Fracción de las fotos de cada pasada que ve cada punto de la lámina fuera de la silueta."""

    def __init__(self, L, pasadas, al_tablero, arriba):
        self.L, self.al, self.arriba = L, al_tablero, arriba
        self.v = {n: [(torch.tensor(np.array(T), dtype=torch.float32, device=DEV), torch.tensor(sd, device=DEV)[None, None], K, sd.shape) for T, sd, K in v] for n, v in pasadas.items()}

    def __call__(self, D, espejo, cada=1):
        X, tot = torch.tensor(self.al(self.L.puntos(D)), device=DEV), 0
        for n, v in self.v.items():
            f, k = torch.zeros(len(X), device=DEV), torch.zeros(len(X), device=DEV)
            for T, im, K, (h, w) in v[::cada]:
                q = X @ T[:3, :3].T + T[:3, 3]
                a, b = q[:, 0] / q[:, 2] * K[0, 0] + K[0, 2], q[:, 1] / q[:, 2] * K[1, 1] + K[1, 2]
                d = torch.nn.functional.grid_sample(im, torch.stack([(2 * a + 1) / w - 1, (2 * b + 1) / h - 1], -1)[None, None], align_corners=False, padding_mode="border")[0, 0, 0]
                ok = (a > 2) & (b > 2) & (a < w - 3) & (b < h - 3) & (d < 500)
                f += (ok & (d < -1.0)).float()
                k += ok.float()
            tot = tot + self.arriba[n] * (f / k.clamp(min=1)).reshape(self.L.H, W).cpu().numpy()
        return 0.5 * (tot + tot[:, espejo])


def material(L, V):
    """Dónde hay plástico, y la distancia con signo al borde (mm)."""
    V, u1 = L.suave(V, 0.35), int(np.argmin(abs(L.s[: L.H // 2] - 62)))
    # junto al cuello el dibujo se repite cada media vuelta; arriba se ve mal (de fondo está la propia jaula), así que se usan las cuatro copias
    V[:u1] = np.where(np.sin(L.th)[None] > 0, np.maximum(V, np.roll(V, W // 2, 1))[:u1], V[:u1])
    area = np.tile(DU * L.radio * 2 * np.pi / W, (1, 3 * W))

    def sin_chicos(m, minimo):
        a = np.pad(m, ((0, 0), (W, W)), "wrap")
        lab, n = ND.label(a)
        k = np.r_[0, ND.sum(area, lab, np.arange(1, n + 1))] if n else np.zeros(1)
        return (k[lab] >= minimo)[:, W:2 * W]
    M = ~sin_chicos(~sin_chicos(V < CORTE, 60.0), 10.0)
    a, B, rad = np.pad(M, ((0, 0), (180, 180)), "wrap"), [], np.array([4.0, 8.0, 15.0, 25.0, 40.0])
    for r in rad:
        sp = (DU, r * 2 * np.pi / W)
        B.append(np.where(a, ND.distance_transform_edt(a, sampling=sp) - 0.25, 0.25 - ND.distance_transform_edt(~a, sampling=sp))[:, 180:-180])
    x = np.interp(L.radio[:, 0], rad, np.arange(len(rad)))
    i = np.minimum(x.astype(int), len(rad) - 2)
    B = np.stack(B)
    B = B[i, np.arange(L.H)] * (1 - (x - i))[:, None] + B[i + 1, np.arange(L.H)] * (x - i)[:, None]
    return M, L.suave(np.clip(B, -6, 6), 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tool", type=Path)
    ap.add_argument("--modelo", default="refinado_v2", help="carpeta del modelo hecho con casco.py: de ahí salen el marco y el punto de sujeción")
    ap.add_argument("--casco", default="malla_caras.ply")
    ap.add_argument("--fotos", type=int, default=400)
    ap.add_argument("--voxel-mm", type=float, default=0.6)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--campos", type=Path, default=None, help="guarda el perfil, el relieve, el borde y el marco (.npz) y termina: con eso, fruit_picker_parts.py rehace la jaula con los cortes limpios")
    a = ap.parse_args()
    t0, u = time.time(), json.loads((a.tool / "union.json").read_text())
    col = yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text())[a.tool.name]["contorno"]
    train, test = {}, []
    for n, T in u["T"].items():                                            # el mismo reparto que casco.py: las de prueba no construyen
        v = list(C.views(a.tool / n, np.array(T), col))
        v = [v[i] for i in np.unique(np.linspace(0, len(v) - 1, min(a.fotos // len(u["T"]), len(v))).astype(int))]
        test += v[4::8]
        train[n] = [x for i, x in enumerate(v) if i % 8 != 4]
    print(f"{sum(map(len, train.values()))} fotos y {len(test)} aparte | {time.time() - t0:.0f} s", flush=True)
    # marco de la jaula: x a lo largo desde el punto de sujeción, z hacia la boca (mm)
    M = np.linalg.inv(np.array(json.loads((a.tool / a.modelo / "marcos.json").read_text())["T_herramienta_tableroA"]))
    c = np.array(json.loads((a.tool / a.modelo / "refinado.json").read_text())["punto_de_sujecion"]["centro"])
    k = np.array([0.99985, 0.0175, 0.0]) / np.linalg.norm([0.99985, 0.0175, 0.0])
    e2 = np.cross([0, 0, 1.0], k)
    R = np.stack([k, e2 / np.linalg.norm(e2), np.cross(k, e2 / np.linalg.norm(e2))], 1)
    al = lambda P: ((np.asarray(P).reshape(-1, 3) / 1000 @ R.T + c) @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
    casco = o3d.io.read_triangle_mesh(str(a.tool / a.casco))
    V = (((np.asarray(casco.vertices) - M[:3, 3]) @ M[:3, :3]) - c) @ R * 1000
    local = o3d.t.geometry.RaycastingScene()
    local.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(np.asarray(casco.triangles).astype(np.uint32)))
    L = Lamina(local)
    cam = {n: float(np.mean([((np.linalg.inv(np.r_[np.array(T)[:3, :4], [[0, 0, 0, 1.0]]])[:3, 3] - M[:3, 3]) @ M[:3, :3] - c) @ R[:, 2] for T, _, _ in v])) for n, v in train.items()}
    arriba = {n: 0.5 + 0.5 * np.sign(h) * np.sin(L.th)[None] for n, h in cam.items()}          # qué mitad miraba la cámara en cada pasada
    votos = Votos(L, train, al, arriba)
    # plano de simetría: el que hace coincidir los votos con su espejo, sin suponer nada
    liso, nada = np.zeros((L.H, W)), np.arange(W)
    v0 = L.suave(np.minimum(votos(liso, nada, 2), 0.3), 1.0)[int(60 / DU):]
    dif = [np.abs(v0 - v0[:, (q - nada) % W]).mean() for q in range(2 * W)]
    q = int(np.argmin(dif))
    espejo = (q - nada) % W
    print(f"simetría a {q * 180 / W % 180:.2f} grados: diferencia {dif[q]:.4f} (mediana de los demás ángulos {np.median(dif):.4f}) | {time.time() - t0:.0f} s", flush=True)
    D, rehechos = relieve(L, local, espejo)
    m, _ = material(L, votos(D - 1.3, espejo))
    print(f"relieve p1/50/99 {np.percentile(D, [1, 50, 99]).round(1).tolist()} mm, {100 * rehechos:.0f} % de los nodos desde sus vecinos | {time.time() - t0:.0f} s", flush=True)
    off = np.arange(-2.4, 2.41, 0.4)
    for sg in (7.0, 5.0):                                                  # paralaje: las barras se ven adentro y las ventanas afuera desde todos lados
        cost = []
        for x in off:
            v = np.minimum(votos(D + x - 1.3, espejo, 2), 0.3)
            cost.append(L.suave(np.where(m, v, -0.5 * v), sg))
        cost = np.stack(cost) + 0.0012 * off[:, None, None] ** 2
        i = cost.argmin(0).clip(1, len(off) - 2)
        p, b, n_ = [np.take_along_axis(cost, (i + s)[None], 0)[0] for s in (-1, 0, 1)]
        dx = L.suave(off[i] + 0.4 * np.clip(0.5 * (p - n_) / np.maximum(p - 2 * b + n_, 1e-9), -0.5, 0.5), 4.0)
        D = D + dx
        m, B = material(L, votos(D - 1.3, espejo))
        print(f"paralaje: corrige p5/50/95 {np.percentile(dx, [5, 50, 95]).round(2).tolist()} mm | {time.time() - t0:.0f} s", flush=True)

    if a.campos:
        np.savez_compressed(a.campos, s=L.s, r=L.r, ns=L.ns, nr=L.nr, th=L.th, D=D.astype(np.float32), B=B.astype(np.float32), espejo=espejo, marco=R, centro=c, du=DU)
        print(f"escrito {a.campos}", flush=True)
        return
    # volumen: lámina con ventanas, más lo que la lámina no describe
    h = a.voxel_mm
    lo, hi = V.min(0) - 4, V.max(0) + 4
    n = np.ceil((hi - lo) / h).astype(int)
    X = torch.stack(torch.meshgrid(*[torch.arange(int(k_), device=DEV) * h + float(l) for k_, l in zip(n, lo)], indexing="ij"), -1).reshape(-1, 3).float()
    s, rho, th = X[:, 0], torch.hypot(X[:, 1], X[:, 2]), torch.atan2(X[:, 2], X[:, 1]) % (2 * np.pi)
    gs, gr = np.arange(lo[0] - 1, hi[0] + 1, 0.3), np.arange(0, 90, 0.3)
    perfil, normal = [torch.tensor(np.stack(q_, 1), dtype=torch.float32, device=DEV) for q_ in ((L.s, L.r), (L.ns, L.nr))]
    G = torch.stack(torch.meshgrid(torch.tensor(gs), torch.tensor(gr), indexing="ij"), -1).reshape(-1, 2).float().to(DEV)
    cerca = torch.cat([torch.cdist(g, perfil).argmin(1) for g in G.split(60000)])
    ui = cerca[((s - gs[0]) / 0.3).round().long().clamp(0, len(gs) - 1) * len(gr) + (rho / 0.3).round().long().clamp(0, len(gr) - 1)]
    dq = torch.stack([s, rho], 1) - perfil[ui]
    nn = (dq * normal[ui]).sum(1)
    lat = (dq - nn[:, None] * normal[ui]).norm(dim=1)
    j, uc = th / (2 * np.pi / W), ui + (dq[:, 0] * normal[ui][:, 1] - dq[:, 1] * normal[ui][:, 0]).clamp(-DU, DU) / DU          # posición a lo largo, entre dos muestras del perfil
    j0, f, i0, g = j.floor().long() % W, j - j.floor(), uc.floor().long().clamp(0, L.H - 2), (uc - uc.floor().clamp(0, L.H - 2)).clamp(0, 1)

    def leer(A):
        A = torch.tensor(A, dtype=torch.float32, device=DEV)
        fila = lambda i: A[i, j0] * (1 - f) + A[i, (j0 + 1) % W] * f
        return fila(i0) * (1 - g) + fila(i0 + 1) * g
    gu = np.gradient(D, DU, axis=0)
    gt = np.gradient(np.pad(D, ((0, 0), (2, 2)), "wrap"), axis=1)[:, 2:-2] / (2 * np.pi / W * np.maximum(L.radio + D, 8.0))
    Dv, Bv, inc = leer(D), leer(B), leer(1 / np.sqrt(1 + gu ** 2 + gt ** 2))          # donde la lámina se inclina (dientes), el espesor se mide derecho
    XA = torch.tensor(al(X.cpu().numpy()), device=DEV)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(casco))
    old = torch.tensor(-1000 * sc.compute_signed_distance(o3d.core.Tensor(XA.cpu().numpy())).numpy(), device=DEV)
    nada = torch.full_like(old, -5.0)
    afuera = nn > Dv + 0.8
    seguro = (s > 90) & (s < 120) & (X[:, 2].abs() < 12)
    suelto, k_ = ND.label((afuera & ((s < 78) | seguro) & (old > 0)).reshape(*n.tolist()).cpu().numpy())
    vol = np.r_[0, np.bincount(suelto.ravel())[1:]] * h ** 3
    piezas = ND.binary_dilation(vol[suelto] > 150, iterations=3)             # el gancho y el seguro; lo demás son astillas pegadas a la jaula
    print(f"fuera de la lámina se conservan {(vol > 150).sum()} piezas de {np.sort(vol[vol > 150])[::-1].round().tolist()} mm3 y se descartan {k_ - (vol > 150).sum()} astillas", flush=True)
    extra = torch.maximum(torch.where(s < FIN, old, nada), torch.where(torch.tensor(piezas, device=DEV).reshape(-1) & (nn > Dv - 1.0), old, nada))

    def junta(dr, T, mb):
        p_ = (Dv + dr - nn) * inc
        return torch.maximum(torch.minimum(torch.minimum(p_, T - p_), Bv + mb) - lat, extra)
    antes = C.likeness(test, XA, old)
    eligen, res = [x for v in train.values() for x in v[::4]], {}
    for dr in (-0.3, 0.0, 0.3):
        for T in (1.8, 2.2, 2.6, 3.0):
            for mb in (0.0, 0.3):
                res[dr, T, mb] = C.likeness(eligen, XA, junta(dr, T, mb))[0]
    best = max(res, key=res.get)
    F = junta(*best)
    ahora = C.likeness(test, XA, F)
    print(f"elegido: radio {best[0]:+.1f}, espesor {best[1]:.1f}, margen {best[2]:+.1f} mm | parecido con las fotos aparte {100 * ahora[0]:.1f} % ({ahora[1]:+.2f} mm); "
          f"el de casco.py, {100 * antes[0]:.1f} % ({antes[1]:+.2f} mm) | {time.time() - t0:.0f} s", flush=True)
    P, tri = C.surface_nets(np.clip(-F.reshape(*n.tolist()).cpu().numpy(), -3, 3), lo, h)
    C.write_ply(a.out, al(P), tri)
    im = cv2.rotate(np.where(B > 0, 200, 20).astype(np.uint8), cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(str(a.out.with_suffix(".png")), cv2.resize(im, (1100, 1000), interpolation=cv2.INTER_NEAREST))
    print(f"escrito {a.out}: {len(tri)} triángulos | {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
