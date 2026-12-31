#!/usr/bin/env python3
"""La correa negra de la tijera de fruta: una cinta cerrada de ancho y espesor constantes, ajustada a las fotos de una sola pasada (la correa se movió entre las dos).

    docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B \
        tools/scan/refine/correa_lazo.py datasets/scans/tijera_fruta/refinado_v4 SALIDA

La profundidad no la ve (2 mm de goma negra) y el color solo no separa negro sobre negro. Se dibuja el tablero que tendría que verse detrás, con la pose de cada foto, y
cuentan solo los píxeles donde sería BLANCO: si se ve blanco, la cinta no puede taparlo; si se ve negro, tiene que taparlo. Con eso se ajusta, por descenso de gradiente, una
curva cerrada suave (armónicos), su inclinación y su ancho. El refuerzo cuadrado y el broche van donde se ven en las fotos.

Escribe ``correa.ply`` (cerrada, en el marco de ``refinado``: T_herramienta_tableroA), ``correa.json`` y ``correa.jpg`` (la cinta dibujada sobre cinco fotos).
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from refine import Pasada  # noqa: E402

DEV, LADO, ESPESOR, ARMONICOS = "cuda", 384, 0.0020, 5
PASADA, CENTRO = "2026-12-30_194032_01_cara1", np.array([-0.0765, 0.028, 0.0098])                  # cara 1: el lazo queda hacia arriba (+z), como en la celda
BROCHE = np.array([-0.0752, 0.0458, 0.0110])                                                      # triangulado con siete fotos: queda a 0,1–0,9 mm de cada rayo
t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)  # noqa: E731


def tablero():
    """Dónde el tablero impreso es blanco y dónde negro, sin los bordes (px por metro, relleno)."""
    b = yaml.safe_load((HERE.parents[2] / "visuomotor_bringup/config/realsense/charuco_board.yaml").read_text())["charuco_board"]
    ppm, nx, ny, sq = 8000, b["squares_x"], b["squares_y"], b["square_length_m"]
    im = cv2.aruco.CharucoBoard((nx, ny), sq, b["marker_length_m"], cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b["dictionary"]))).generateImage(
        (round(nx * sq * ppm), round(ny * sq * ppm)), marginSize=0, borderBits=1)
    pad = int(0.02 * ppm)
    return [cv2.copyMakeBorder(cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0) for m in (im > 128, im < 128)], ppm, pad


def clases(p, i, T_board_cam, patron):
    """Por píxel: 2 = tendría que verse papel blanco y se ve; 1 = tendría que verse blanco y se ve negro (algo lo tapa); 0 = no dice nada."""
    (blanco, negro), ppm, pad = patron
    k, im = p.Kc, p.color(i)
    L = cv2.GaussianBlur(im, (3, 3), 0).max(-1).astype(np.float32)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    naranja = cv2.dilate(((hsv[..., 0] < 20) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    u, v = np.meshgrid(np.arange(k["w"]), np.arange(k["h"]))
    d = np.stack([(u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"], np.ones_like(u, float)], -1) @ T_board_cam[:3, :3].T
    s = -T_board_cam[2, 3] / d[..., 2]
    mx, my = [((T_board_cam[j, 3] + s * d[..., j]) * ppm + pad).astype(np.float32) for j in (0, 1)]
    w, b = [cv2.remap(m, mx, my, cv2.INTER_NEAREST, borderValue=0) > 0 for m in (blanco, negro)]

    def nivel(m, q, B=96):                                                 # brillo del papel o de la tinta por zonas: la luz cambia mucho a lo largo de la mesa
        G = np.full((k["h"] // B + 1, k["w"] // B + 1), np.nan, np.float32)
        for a in range(G.shape[0]):
            for e in range(G.shape[1]):
                z = np.s_[a * B:(a + 1) * B, e * B:(e + 1) * B]
                if m[z].sum() > 400:
                    G[a, e] = np.percentile(L[z][m[z]], q)
        G = np.where(np.isnan(G), np.nanmedian(G), G)
        return cv2.resize(cv2.GaussianBlur(G, (3, 3), 0), (k["w"], k["h"]), interpolation=cv2.INTER_LINEAR)
    lw, lk = nivel(w, 65), nivel(b, 35)
    r = (L - lk) / np.maximum(lw - lk, 20)
    return np.where(w & (r > 0.60), 2, np.where(w & (r < 0.30) & ~naranja, 1, 0)).astype(np.uint8)


class Cinta:
    def __init__(self):
        self.P = {"c": t(CENTRO), "w": t([1.0, 0, 0]), "r": torch.zeros(2, ARMONICOS + 1, 2, device=DEV), "h": torch.zeros(ARMONICOS, 2, device=DEV), "W": t([0.012])}
        self.P["r"][0, 1, 0], self.P["r"][1, 1, 1] = 0.0185, 0.0127           # empieza como un óvalo de 37 x 25 mm
        for v in self.P.values():
            v.requires_grad_(True)

    def puntos(self, th, a_lo_ancho, afuera):
        """Puntos de la cinta: ángulo, posición a lo ancho (m) y distancia hacia afuera desde el centro del espesor (m)."""
        P = self.P
        w = P["w"] / P["w"].norm()
        a = torch.linalg.cross(t([0, 0, 1.0]), w)
        a = a / a.norm()
        b, k = torch.linalg.cross(w, a), torch.arange(ARMONICOS + 1, device=DEV)[:, None]
        C, S = torch.cos(k * th), torch.sin(k * th)
        xy = torch.stack([(P["r"][d, :, 0, None] * C + P["r"][d, :, 1, None] * S).sum(0) for d in (0, 1)], -1)
        dk = torch.stack([(P["r"][d, :, 0, None] * (-k * S) + P["r"][d, :, 1, None] * (k * C)).sum(0) for d in (0, 1)], -1)
        n = torch.stack([dk[:, 1], -dk[:, 0]], -1)
        n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        m = xy + n * afuera[:, None]
        h = (P["h"][:, 0, None] * C[1:] + P["h"][:, 1, None] * S[1:]).sum(0) + a_lo_ancho
        return P["c"] + m[:, :1] * a + m[:, 1:] * b + h[:, None] * w

    def malla(self, th, s, o):
        """Lo mismo sobre una grilla: th (n), y por columna su posición a lo ancho y hacia afuera (m). -> (n, m, 3)"""
        n, m = len(th), len(s)
        return self.puntos(th.repeat_interleave(m), s.repeat(n), o.repeat(n)).reshape(n, m, 3)


def ajustar(datos, vueltas=900):
    J = []
    for i, M, K, g in datos:
        if (g > 0).sum() < 300:
            continue
        e = LADO / g.shape[0]
        g = cv2.resize(g, (LADO, LADO), interpolation=cv2.INTER_NEAREST)
        y, x = np.nonzero(cv2.morphologyEx((g == 1).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        J.append((M, [K[0] * e, K[1] * e, (K[2] + 0.5) * e - 0.5, (K[3] + 0.5) * e - 0.5], e, np.minimum(cv2.distanceTransform((g == 2).astype(np.uint8), cv2.DIST_L2, 5) / e, 14), np.c_[x, y]))
    MM, KK, EE, DW = t([j[0] for j in J]), t([j[1] for j in J]), t([j[2] for j in J]), t(np.stack([j[3] for j in J]))[:, None]
    q, rng, th = Cinta(), np.random.default_rng(0), torch.linspace(0, 2 * np.pi, 181, device=DEV)[:-1]
    opt = torch.optim.Adam([{"params": [q.P[k] for k in ("c", "r", "h", "W")], "lr": 2e-4}, {"params": [q.P["w"]], "lr": 4e-3}])
    for it in range(vueltas):
        s = torch.linspace(-0.5, 0.5, 7, device=DEV) * q.P["W"]
        X = torch.cat([q.malla(th, s, torch.full((7,), o, device=DEV)).reshape(-1, 3) for o in (-ESPESOR / 2, ESPESOR / 2)])
        u = torch.einsum("jab,nb->jna", MM[:, :3, :3], X) + MM[:, None, :3, 3]
        u = u[..., :2] / u[..., 2:] * KK[:, None, :2] + KK[:, None, 2:]
        tapa = torch.nn.functional.grid_sample(DW, (u / (LADO - 1) * 2 - 1)[:, :, None], align_corners=True, padding_mode="zeros")[:, 0, :, 0]
        neg = t(np.stack([j[4][rng.integers(0, len(j[4]), 350)] if len(j[4]) > 40 else np.full((350, 2), -1e4) for j in J]))
        ok = neg[..., 0] > -1
        d = torch.cdist(neg, u[:, torch.randperm(u.shape[1], device=DEV)[:900]]).min(-1).values / EE[:, None]
        falta = (d.clamp(max=25.0) * ok).sum() / ok.sum()
        loss = (tapa ** 2).mean() + 0.6 * falta + 4e4 * ((q.P["r"][:, 2:] ** 2).sum() + (q.P["h"] ** 2).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it in (500, 750):
            for g in opt.param_groups:
                g["lr"] *= 0.35
    return q, len(J), float((tapa ** 2).mean())


def cerrar(anillos):
    """Une una secuencia cerrada de anillos (n, m, 3) en una malla cerrada."""
    n, m = anillos.shape[:2]
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    a, b, c, d = i * m + j, ((i + 1) % n) * m + j, ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m
    return anillos.reshape(-1, 3), np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def tapa(anillos, centro0, centro1):
    """Cuerpo entre dos tapas: anillos (n, m, 3) de abajo hacia arriba, con un punto que cierra cada extremo."""
    n, m = anillos.shape[:2]
    V = np.vstack([anillos.reshape(-1, 3), centro0, centro1])
    F = []
    for i in range(n - 1):
        for j in range(m):
            a, b, c, d = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
            F += [[a, b, c], [a, c, d]]
    F += [[n * m, (j + 1) % m, j] for j in range(m)] + [[n * m + 1, (n - 1) * m + j, (n - 1) * m + (j + 1) % m] for j in range(m)]
    return V, np.array(F)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("refinado", type=Path)
    ap.add_argument("salida", type=Path)
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    mar = json.loads((a.refinado / "marcos.json").read_text())
    p = Pasada(a.refinado.parent / PASADA, False)
    p.mapa_color = np.load(a.refinado / f"color_{PASADA}.npy").astype(np.float32)
    TB, k, patron, fotos = np.array(mar["T_herramienta_tableroA"]) @ np.array(mar[f"T_tableroA_{PASADA}"]), p.Kc, tablero(), []
    for f in p.frames:
        M = np.linalg.inv(TB @ np.array(f["T_board_cam"]))                   # herramienta -> cámara
        q = M[:3, :3] @ CENTRO + M[:3, 3]
        u = q[:2] / q[2] * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]
        if f["error_px"] < 0.8 and f["avance_mm"] < 0.6 and 40 < u[0] < k["w"] - 40 and 40 < u[1] < k["h"] - 40:
            fotos.append((f["i"], np.array(f["T_board_cam"]), M, u.astype(int), int(0.040 * k["fx"] / q[2])))

    def una(x):
        i, T, M, (cx, cy), h = x
        g = cv2.copyMakeBorder(clases(p, i, T, patron), h, h, h, h, cv2.BORDER_CONSTANT, value=0)[cy:cy + 2 * h, cx:cx + 2 * h]
        return i, M, (k["fx"], k["fy"], k["cx"] - cx + h, k["cy"] - cy + h), g
    with ThreadPoolExecutor(6) as ex:
        datos = list(ex.map(una, fotos))
    cinta, n, blanco = ajustar(datos)
    W = float(cinta.P["W"])

    def pix(X, M):
        q = np.asarray(X) @ M[:3, :3].T + M[:3, 3]
        return q[..., :2] / q[..., 2:] * [k["fx"], k["fy"]] + [k["cx"], k["cy"]]
    with torch.no_grad():
        # el broche, sobre la cara de afuera
        th, s = torch.linspace(0, 2 * np.pi, 721, device=DEV)[:-1], torch.linspace(-0.005, 0.005, 41, device=DEV)
        lejos = np.linalg.norm(cinta.malla(th, s, torch.full((41,), ESPESOR / 2, device=DEV)).cpu().numpy() - BROCHE, axis=-1)
        ib, jb = np.unravel_index(lejos.argmin(), lejos.shape)
        tb, sb = th[ib], s[jb]
        # cinta: rectángulo de esquinas redondeadas barrido por la curva
        e, c = ESPESOR / 2, 0.0005
        per = t([[-W / 2, -e + c], [-W / 2 + c, -e], [W / 2 - c, -e], [W / 2, -e + c], [W / 2, e - c], [W / 2 - c, e], [-W / 2 + c, e], [-W / 2, e - c]])
        piezas = [cerrar(cinta.malla(torch.linspace(0, 2 * np.pi, 241, device=DEV)[:-1], per[:, 0], per[:, 1]).cpu().numpy())]
        largo = float(torch.linalg.norm(cinta.malla(t([0.0, 0.01]) + tb, t([0.0]), t([e]))[1, 0] - cinta.malla(t([0.0]) + tb, t([0.0]), t([e]))[0, 0]) / 0.01)     # m por rad ahí
        # refuerzo de 13 x 12,5 mm (la cinta doblada sobre sí misma, hacia el mango) y broche redondo de 6,5 mm, los dos siguiendo la curva de la cinta
        f = torch.linspace(0, 2 * np.pi, 41, device=DEV)[:-1]
        sup = lambda r: torch.sign(r) * r.abs() ** 0.45                      # noqa: E731  cuadrado de esquinas redondeadas
        capa = lambda x, y, o: cinta.puntos(tb + x / largo, y, torch.full_like(x, o)).cpu().numpy()   # noqa: E731
        cero = t([0.0])
        A = np.stack([capa(0.0065 * z * sup(torch.cos(f)), 0.00625 * z * sup(torch.sin(f)) + sb * 0.3, o) for z, o in ((0.93, -e - 0.0010), (1.0, -e - 0.0006), (1.0, e + 0.0001), (0.93, e + 0.0005))])
        piezas.append(tapa(A, capa(cero, cero, -e - 0.0010), capa(cero, cero, e + 0.0005)))
        B = np.stack([capa(0.00325 * z * torch.cos(f), 0.00325 * z * torch.sin(f) + sb, e + o) for z, o in ((1.0, -0.0005), (1.0, 0.0010), (0.8, 0.0016), (0.45, 0.0019))])
        piezas.append(tapa(B, capa(cero, cero + sb, e - 0.0005), capa(cero, cero + sb, e + 0.0020)))
        bordes = [cinta.malla(torch.linspace(0, 2 * np.pi, 181, device=DEV)[:-1], t([x * W / 2]), t([e])).cpu().numpy()[:, 0] for x in (-1, 1)]
    import trimesh
    m = trimesh.util.concatenate([trimesh.Trimesh(V, F, process=False) for V, F in piezas])
    for q in m.split(only_watertight=False):
        assert q.is_watertight
    m = trimesh.util.concatenate([q if q.volume > 0 else trimesh.Trimesh(q.vertices, q.faces[:, ::-1], process=False) for q in m.split(only_watertight=False)])
    m.export(a.salida / "correa.ply")
    lim = (1000 * m.bounds).round(1).tolist()
    (a.salida / "correa.json").write_text(json.dumps({"pasada": PASADA, "fotos": n, "ancho_mm": round(1000 * W, 2), "espesor_mm": 1000 * ESPESOR, "caja_mm": lim, "papel_tapado_px2": round(blanco, 3),
                                                      "broche_a_la_cinta_mm": round(1000 * float(lejos.min()), 1), "marco": f"T_herramienta_tableroA de {a.refinado.name}"}, indent=1))
    filas = []
    ver = {f[0]: f for f in fotos}
    for i in [i for i in (119, 142, 353, 128, 64) if i in ver]:
        _, _, M, (cx, cy), _ = ver[i]
        h = int(0.036 * k["fx"] / (M[:3, :3] @ CENTRO + M[:3, 3])[2])
        im = cv2.resize(cv2.copyMakeBorder(p.color(i), h, h, h, h, cv2.BORDER_REPLICATE)[cy:cy + 2 * h, cx:cx + 2 * h], (480, 480), interpolation=cv2.INTER_CUBIC)
        im = np.clip(255 * (im / 255.0) ** 0.6, 0, 255).astype(np.uint8)
        z = im.copy()
        for X, col in ((bordes[0], (0, 255, 0)), (bordes[1], (0, 255, 0)), (A[2], (0, 200, 255)), (B[1], (255, 0, 255))):
            cv2.polylines(z, [((pix(X, M) - [cx - h, cy - h]) * 240 / h).round().astype(np.int32).reshape(-1, 1, 2)], True, col, 1, cv2.LINE_AA)
        filas.append(np.vstack([im, z]))
    cv2.imwrite(str(a.salida / "correa.jpg"), np.hstack(filas), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print((a.salida / "correa.json").read_text())


if __name__ == "__main__":
    main()
