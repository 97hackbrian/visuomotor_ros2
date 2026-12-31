#!/usr/bin/env python3
"""Corrige con las fotos la forma que salió de la profundidad: quita los flecos y lleva la superficie al contorno real (rociador, 2026-12-31).

    docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B \
        tools/scan/refine/forma_por_fotos.py datasets/scans/rociador/refinado_v2 --out datasets/scans/rociador/malla_fotos.ply

1. **Flecos.** La profundidad no ve debajo del pico ni el lado de adentro del mango, y ahí la fusión deja pedazos sueltos. Un punto por el que alguna foto ve el mantel, o la botella
   que está detrás, está vacío: se quita si lo dice más de ``--corte`` de las fotos. Las letras y los brillos no cuentan (solo zonas claras grandes). Después, lo que mide menos de
   ``--delgado-mm`` se borra.
2. **Contorno.** El plástico queda hundido entre 0,7 y 3 mm. ``contorno_fotos.py`` mide cuánto falta en cada borde, y cada vértice se corre por su normal con un campo suave; tres vueltas.
Las fotos 5, 15, 25… quedan fuera, para medir al final. La malla sale en el marco del tablero de la primera pasada, como la de caras.py: sigue ``refine.py --malla … --marco-de …``.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
import contorno_fotos as C  # noqa: E402
from caras import surface_nets  # noqa: E402
from refine import Pasada  # noqa: E402

DEV = "cuda"


def campo_de(mesh, lo, n, v, paso=5):
    """Distancia con signo a la malla (m, negativa adentro) en la grilla. Lejos de la superficie se interpola de una grilla ``paso`` veces más gruesa."""
    s, ax = C.escena(mesh), [lo[k] + v * np.arange(n[k], dtype=np.float32) for k in range(3)]
    dist = lambda X: s.compute_signed_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()  # noqa: E731
    g = [np.append(np.arange(0, m, paso), (m - 1) // paso * paso + paso) for m in n]
    G = dist(np.stack(np.meshgrid(*[lo[k] + v * g[k] for k in range(3)], indexing="ij"), -1))
    T = torch.tensor(G, device=DEV)[None, None]
    u = [torch.arange(m, device=DEV, dtype=torch.float32) / paso for m in n]
    out = np.empty(n, np.float32)
    for i in range(0, n[0], 32):
        q = torch.stack(torch.meshgrid(u[0][i:i + 32], u[1], u[2], indexing="ij"), -1) / (torch.tensor(G.shape, device=DEV) - 1) * 2 - 1
        out[i:i + 32] = torch.nn.functional.grid_sample(T, q.flip(-1)[None], align_corners=True)[0, 0].cpu().numpy()
    i = np.argwhere(np.abs(out) < 1.8 * paso * v)
    out[tuple(i.T)] = dist(np.stack([ax[k][i[:, k]] for k in range(3)], 1))
    return out


def malla_de(F, lo, v):
    """Superficie F = 0, solo la pieza más grande."""
    F = F.copy()
    F[[0, -1]], F[:, [0, -1]], F[:, :, [0, -1]] = 0.01, 0.01, 0.01
    lab, k = nd.label(F < 0)
    if k > 1:
        F[(F < 0) & (lab != 1 + np.bincount(lab.ravel())[1:].argmax())] = v
    lab, k = nd.label(F >= 0)
    if k > 1:                                                              # burbujas de adentro
        F[(F >= 0) & (lab != lab[0, 0, 0])] = -v
    V, T = surface_nets(F, np.asarray(lo, float), v)
    if np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() < 0:                  # caras hacia afuera
        T = T[:, ::-1]
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(np.ascontiguousarray(T, np.int32)))
    m.compute_vertex_normals()
    return m


def vacio(vistas, T_tool_A, mesh, X, caja_verde):
    """Fracción de las fotos que ven, a través de cada punto, una zona clara grande (mantel, papel) o la botella que está detrás."""
    s, ve, hay = C.escena(mesh), torch.zeros(len(X), device=DEV), torch.zeros(len(X), device=DEV)
    k21 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))

    def una(q):
        p, fr = q
        M = np.linalg.inv(T_tool_A @ p.T_A @ np.array(fr["T_board_cam"]))
        im, k = cv2.GaussianBlur(p.color(fr["i"]), (3, 3), 0), p.Kc
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        claro = cv2.morphologyEx(((hsv[..., 2] > 150) & (hsv[..., 1] < 70)).astype(np.uint8), cv2.MORPH_OPEN, k21)
        verde = cv2.morphologyEx(((hsv[..., 0] > 50) & (hsv[..., 0] < 95) & (hsv[..., 1] > 110) & (hsv[..., 2] > 60)).astype(np.uint8), cv2.MORPH_OPEN, k21)
        r = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]]) / [[4], [4], [1]]), o3d.core.Tensor(M),
                                                               k["w"] // 4, k["h"] // 4)
        th, r = s.cast_rays(r)["t_hit"].numpy(), r.numpy()
        P = r[..., :3] + np.where(np.isfinite(th), th, 0)[..., None] * r[..., 3:]
        z = np.where(np.isfinite(th) & (P[..., 2] < caja_verde[2]) & (P[..., 0] < caja_verde[0]), th * (r[..., 3:] @ M[2, :3]), 0.0)               # solo donde el modelo tiene botella
        return M, k, claro + 2 * verde, cv2.resize(z.astype(np.float32), (k["w"], k["h"]), interpolation=cv2.INTER_NEAREST)
    with ThreadPoolExecutor(4) as ex:
        for M, k, c, z in ex.map(una, vistas):
            t = torch.tensor(M, dtype=torch.float32, device=DEV)
            q = X @ t[:3, :3].T + t[:3, 3]
            a, b = torch.round(q[:, 0] / q[:, 2] * k["fx"] + k["cx"]).long(), torch.round(q[:, 1] / q[:, 2] * k["fy"] + k["cy"]).long()
            ok = (a >= 0) & (b >= 0) & (a < k["w"]) & (b < k["h"])
            c_, z_ = torch.zeros(len(X), dtype=torch.uint8, device=DEV), torch.zeros(len(X), device=DEV)
            c_[ok], z_[ok] = torch.tensor(c, device=DEV)[b[ok], a[ok]], torch.tensor(z, device=DEV)[b[ok], a[ok]]
            hay += ok
            ve += (c_ == 1) | ((c_ == 2) & (z_ > 0) & (q[:, 2] < z_ - 0.004))
    return ve / hay.clamp(min=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("refinado", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--voxel", type=float, default=0.0006)
    ap.add_argument("--corte", type=float, default=0.04)
    ap.add_argument("--delgado-mm", type=float, default=4.0)
    ap.add_argument("--vueltas", type=int, default=3)
    ap.add_argument("--flecos-en", type=float, nargs=6, action="append", metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"), help="cajas (m) donde se buscan los flecos. Por defecto, las del rociador: el "
                    "mango hasta debajo del botón y la boquilla. Fuera de ellas, un botón o un cartel claro pasaría por mantel")
    ap.add_argument("--sin-base", type=float, default=0.040, help="m: más abajo de esto el borde no se mide, porque la sombra de apoyo lo confunde")
    ap.add_argument("--suave", type=float, default=30.0, help="rigidez del campo que corrige el contorno")
    ap.add_argument("--quieto", type=float, nargs=4, action="append", default=[], metavar=("X", "Y", "Z", "R"), help="esfera (m) donde la forma no se toca")
    a = ap.parse_args()
    t0, R = time.time(), a.refinado
    mar, rep = json.loads((R / "marcos.json").read_text()), json.loads((R / "refinado.json").read_text())
    TA, vistas = np.array(mar["T_herramienta_tableroA"]), []
    for r in rep["rutas_pasadas"]:
        p = Pasada(R.parent / Path(r).name, False)
        p.T_A, p.mapa_color = np.array(mar[f"T_tableroA_{p.d.name}"]), np.load(R / f"color_{p.d.name}.npy").astype(np.float32)
        vistas += [(p, f) for f in p.frames if f["error_px"] < 0.8 and f["avance_mm"] < 0.6]
    aparte, uso = vistas[5::10], [q for i, q in enumerate(vistas) if i % 10 != 5]
    m0 = o3d.io.read_triangle_mesh(str(R / "malla.ply"))
    V, v = np.asarray(m0.vertices), a.voxel
    lo = V.min(0) - 0.008
    n = tuple(np.ceil((V.max(0) + 0.008 - lo) / v).astype(int).tolist())
    F = campo_de(m0, lo, n, v)
    print(f"{len(uso)} fotos y {len(aparte)} aparte; grilla {n} | {time.time() - t0:.0f} s", flush=True)

    # 1. flecos
    cajas = np.zeros(n, bool)
    for q in a.flecos_en or [(0.012, -0.05, 0.085, 0.125, 0.05, 0.212), (-0.18, -0.05, 0.165, -0.050, 0.05, 0.250)]:
        j = [np.clip(np.round((np.array([q[k], q[k + 3]]) - lo[k]) / v).astype(int), 0, n[k]) for k in range(3)]
        cajas[j[0][0]:j[0][1], j[1][0]:j[1][1], j[2][0]:j[2][1]] = True
    i = np.argwhere((F < 0) & cajas)
    X = torch.tensor(lo + v * i, dtype=torch.float32, device=DEV)
    e = vacio(uso[::2], TA, m0, X, (0.045, 0, 0.165)).cpu().numpy()
    E = np.zeros(n, np.float32)
    E[tuple(i.T)] = e
    lleno = (F < 0) & (E <= a.corte)
    r = a.delgado_mm / 2000 / v
    abierto = nd.distance_transform_edt(~(nd.distance_transform_edt(lleno) > r)) <= r                      # apertura con una bola de radio r: borra lo delgado
    lleno = np.where(cajas, lleno & abierto, lleno)
    lab, k = nd.label(lleno)
    lleno = lab == 1 + np.bincount(lab.ravel())[1:].argmax()
    quitado = (F < 0) & ~lleno
    D = v * (nd.distance_transform_edt(~lleno) - nd.distance_transform_edt(lleno))
    cerca = nd.binary_dilation(quitado, iterations=int(0.003 / v))
    F1 = np.where(cerca, nd.gaussian_filter(D, 1.2), F).astype(np.float32)
    m = malla_de(F1, lo, v)
    print(f"flecos: se quitan {1e6 * quitado.sum() * v ** 3:.2f} cm3; {len(m.vertices)} vértices | {time.time() - t0:.0f} s", flush=True)

    # 2. contorno
    def med(M, fotos=aparte):
        x = C.medir(M, fotos, TA)
        k = x["P"][:, 2] > a.sin_base
        return {q: y[k] for q, y in x.items()}
    antes, info = med(m0), []
    for vuelta in range(a.vueltas):
        q = m.simplify_quadric_decimation(160000)
        medida = med(q, uso[vuelta % 2::2])
        q, d, _ = C.desplazar(q, medida, suave=a.suave)
        info.append({"bordes": len(medida["mm"]), "falta_mediana_mm": round(float(np.median(medida["mm"])), 2), "corrido_p5_p95_mm": np.percentile(d, [5, 95]).round(2).tolist()})
        V2 = np.asarray(q.vertices)
        lo = np.minimum(lo, V2.min(0) - 0.004)
        n = tuple(np.ceil((V2.max(0) + 0.005 - lo) / v).astype(int).tolist())
        F2 = campo_de(q, lo, n, v)
        F2 = np.maximum(F2, np.broadcast_to((-lo[2] - v * np.arange(n[2]))[None, None], n)).astype(np.float32)              # la base sigue plana en z = 0
        for x, y, z, rad in a.quieto:
            g = np.stack(np.meshgrid(*[lo[k] + v * np.arange(n[k]) for k in range(3)], indexing="ij"), -1) - [x, y, z]
            w = np.clip((np.linalg.norm(g, axis=-1) - rad) / 0.006, 0, 1).astype(np.float32)
            if (w < 1).any():
                F2 = w * F2 + (1 - w) * campo_de(m0, lo, n, v)
        m = malla_de(nd.gaussian_filter(F2, 0.8), lo, v)
        print(f"vuelta {vuelta + 1}: {info[-1]} | {time.time() - t0:.0f} s", flush=True)
    despues = med(m)
    res = {q: {"bordes": len(x["mm"]), "falta_mediana_mm": round(float(np.median(x["mm"])), 2), "error_absoluto_mediana_p95_mm": np.percentile(np.abs(x["mm"]), [50, 95]).round(2).tolist()}
           for q, x in (("antes", antes), ("despues", despues))}
    m.transform(np.linalg.inv(TA))
    o3d.io.write_triangle_mesh(str(a.out), m)
    a.out.with_suffix(".json").write_text(json.dumps({"de": str(R), "fotos": len(uso), "fotos_aparte": len(aparte), "quitado_cm3": round(1e6 * float(quitado.sum()) * v ** 3, 2), "vueltas": info,
                                                      "contra_fotos_aparte": res}, indent=1, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False), f"| {time.time() - t0:.0f} s\nescrito {a.out}")


if __name__ == "__main__":
    main()
