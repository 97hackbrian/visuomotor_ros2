#!/usr/bin/env python3
"""Une las pasadas de una herramienta con su contorno en las fotos (coherencia de siluetas), sin depender de la pieza de unión.

    docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/scan/capture/join_silhouettes.py datasets/scans/tijera_poda

La pieza de unión va pegada con masilla y cede al dar vuelta la herramienta: en la tijera real giró 5 grados, 10 mm en la punta. El contorno no se mueve. Idea
(Hernández, Schmitt y Cipolla, 2007): por cada punto del borde de la silueta en una foto pasa un rayo que toca la herramienta; en algún lugar de ese rayo hay un
punto que cae dentro de la silueta en TODAS las demás fotos. Si una pasada está mal ubicada, para muchos bordes ese punto no existe. Se busca la posición de cada
pasada que lo cumple mejor. Usa la parte de color parejo de la herramienta (``contorno`` en herramientas.yaml: los mangos rojos de la tijera).

Necesita las pasadas corregidas (board_fit.py pass) y PyTorch con GPU. La pieza solo da el punto de partida. Escribe ``<herramienta>/union.json``, que refine.py
usa, y mide el error repitiendo el ajuste con la mitad de las fotos cada vez.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from depth_color import color_mask

HERE = Path(__file__).resolve().parent
S, NRAY, FAR = 0.5, 64, 30.0                                                 # escala de las siluetas, bordes por foto, "sin dato" (mm)


def load_pass(d: Path, col, max_px=0.9):
    """Siluetas de una pasada: distancia con signo al borde, bordes, profundidad y pose de cada foto, y puntos 3D sueltos de la parte de color."""
    c = d / "correccion"
    lens, info, intr = json.loads((c / "lente.json").read_text()), json.loads((c / "informe.json").read_text()), json.loads((d / "intrinsics.json").read_text())
    esc, K0, W, H = info["escala_profundidad"], np.array(lens["K_fabrica"]), int(lens["w"] * S), int(lens["h"] * S)
    K = np.array([[K0[0, 0] * S, 0, K0[0, 2] * S + S / 2 - 0.5], [0, K0[1, 1] * S, K0[1, 2] * S + S / 2 - 0.5], [0, 0, 1]])
    remap = cv2.initUndistortRectifyMap(np.array(lens["K"]), np.array(lens["D"]), None, K0, (lens["w"], lens["h"]), cv2.CV_32FC1)
    paper = np.array(json.loads((d / "meta.json").read_text())["camara"].get("papel_bgr", [200, 200, 200]), float)
    X = np.array(json.loads((c / "extrinseca.json").read_text())["T_color_profundidad"])
    plates = [np.array(v["T"]) for v in json.loads((c / "pieza.json").read_text()).values()]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    out = []
    for f in json.loads((c / "frames.json").read_text()):
        if f["error_px"] > max_px:
            continue
        im = cv2.resize(cv2.remap(cv2.imread(str(d / "color" / f"{f['i']:05d}.png")), *remap, cv2.INTER_LINEAR), (W, H), interpolation=cv2.INTER_AREA)
        z = cv2.imread(str(d / "depth" / f"{f['i']:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * intr["depth_units_m"]
        z = cv2.resize(np.where(z > 0, (z - esc["desplazamiento_m"]) / esc["factor"], 0).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        T = np.array(f["T_board_cam"])
        P = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1) @ (T @ X)[:3, :3].T + (T @ X)[:3, 3]
        above = ((z > 0) & (P[..., 2] < -0.012) & (P[..., 2] > -0.40) & (np.abs(P[..., 0] - 0.162) < 0.20) & (np.abs(P[..., 1] - 0.126) < 0.17)).astype(np.uint8)
        above = cv2.dilate(cv2.morphologyEx(above, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), np.ones((17, 17), np.uint8))                 # solo lo que sobresale del tablero
        if col.get("huecos"):                                                # la profundidad no ve bien una jaula: vale todo el volumen sobre el tablero
            lo, hi = col["alto_m"]
            q = (np.array([[a, b, -h] for a in (-0.01, 0.335) for b in (-0.03, 0.285) for h in (lo, hi)]) - T[:3, 3]) @ T[:3, :3]
            above = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(above, np.round(cv2.convexHull((q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(np.float32))).astype(np.int32), 1)
        m = color_mask(im, paper, col) & above
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        big = [j for j in range(1, n) if st[j, 4] > 600]
        if not big or any(st[j, 0] < 4 or st[j, 1] < 4 or st[j, 0] + st[j, 2] > W - 4 or st[j, 1] + st[j, 3] > H - 4 for j in big):
            continue                                                                                                              # se sale de la foto
        solid = np.isin(lab, big).astype(np.uint8)
        cs, _ = cv2.findContours(solid, cv2.RETR_CCOMP if col.get("huecos") else cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        m = solid if col.get("huecos") else cv2.drawContours(np.zeros((H, W), np.uint8), cs, -1, 1, -1)
        Ti = np.linalg.inv(T)
        hide = np.zeros((H, W), np.uint8)                                                                                         # la placa tapa: ahí no se sabe
        for M in plates:
            q = np.array([[a, b, e] for a in (-0.0225, 0.0225) for b in (-0.0225, 0.0225) for e in (0.002, -0.006)]) @ M[:3, :3].T + M[:3, 3]
            q = q @ Ti[:3, :3].T + Ti[:3, 3]
            cv2.fillConvexPoly(hide, np.round(cv2.convexHull((q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(np.float32))).astype(np.int32), 1)
        hide = cv2.dilate(hide, np.ones((7, 7), np.uint8))
        sd = np.where(m > 0, cv2.distanceTransform(m, cv2.DIST_L2, 5) - 0.5, 0.5 - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)).astype(np.float32)
        sd[hide > 0] = 60
        e = np.concatenate(cs)[:, 0]
        # borde útil: del lado de afuera está el tablero (más lejos). Donde el color termina en otra parte de la herramienta no es contorno de nada
        out_n = cv2.dilate(m, np.ones((9, 9), np.uint8)) - m
        far = (z > 0) & (P[..., 2] > -0.010)
        good = cv2.dilate((out_n & far).astype(np.uint8), np.ones((7, 7), np.uint8))
        e = e[((good[e[:, 1], e[:, 0]] > 0) | bool(col.get("huecos"))) & (hide[e[:, 1], e[:, 0]] == 0)]
        if len(e) < NRAY:
            continue
        w = T[:3, 3] - [0.162, 0.126, -0.05]
        q = P[(cv2.erode(m, np.ones((5, 5), np.uint8)) > 0) & (z > 0) & (P[..., 2] < -0.012)]
        out.append({"pts": q[:: max(1, len(q) // 150)], "i": f["i"], "el": float(np.degrees(np.arctan2(-w[2], np.hypot(*w[:2])))), "T": T, "sd": sd, "dep": np.where(z > 0, z, 9).astype(np.float32),
                    "c": e[np.linspace(0, len(e) - 1, NRAY).astype(int)].astype(np.float32)})
    return out, K, (W, H)


def rough(A, B):
    """Partidas para llevar la nube ``B`` a la ``A`` (parte de color de dos pasadas): con la herramienta igual y dada vuelta. Prueba todos los giros en la mesa."""
    from scipy.spatial import cKDTree
    rng, thin = np.random.default_rng(0), lambda P: P[np.random.default_rng(0).choice(len(P), min(1500, len(P)), replace=False)]
    A, B = thin(A), thin(B)
    tree, out = cKDTree(A), []
    for flip in (np.eye(3), np.diag([1.0, -1.0, -1.0])):
        best = None
        for yaw in range(0, 360, 15):
            c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ flip
            t = np.median(A, 0) - R @ np.median(B, 0)
            for _ in range(25):
                X = B @ R.T + t
                d, j = tree.query(X)
                k = d <= np.quantile(d, 0.8)                                 # las dos caras no ven lo mismo
                a, b = A[j[k]], X[k]
                U, _, Vt = np.linalg.svd((b - b.mean(0)).T @ (a - a.mean(0)))
                Q = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
                R, t = Q @ R, Q @ t + a.mean(0) - Q @ b.mean(0)
            e = float(np.sqrt(np.mean(d[k] ** 2)))
            if best is None or e < best[0]:
                best = (e, R, t)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = best[1], best[2]
        out.append(T)
    return out


class Solver:
    def __init__(self, passes, K, size, mid_z, half_z=0.030, dev="cuda"):
        self.dev, (self.W, self.H), self.mid, self.half, self.nt = dev, size, mid_z, half_z, max(48, int(half_z / 0.0006))
        t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)
        V = [(k, v) for k, p in enumerate(passes) for v in p]
        self.P = torch.tensor([k for k, _ in V], device=dev)
        self.own, self.sd, self.dep, self.c, self.K = t([v["T"] for _, v in V]), t([v["sd"] for _, v in V])[:, None], t([v["dep"] for _, v in V])[:, None], t([v["c"] for _, v in V]), t(K)

    @torch.no_grad()
    def coherence(self, T, use, blame=False, rays=None):
        """``T``: pose de cada pasada en el marco común. Para cada borde de las fotos ``rays`` (por defecto, ``use``), contra las siluetas de ``use``: lo más adentro (mm) que puede estar un punto de su rayo en todas las
        siluetas a la vez (se toleran las 2 peores fotos, o el 3 %). 0 = calza; negativo = no cabe. ``blame``: además, cuánto contradice cada foto a las demás."""
        dev, K, W, H = self.dev, self.K, self.W, self.H
        own = torch.stack([torch.tensor(x, dtype=torch.float32, device=dev) for x in T])[self.P] @ self.own
        inv, test, idx = torch.linalg.inv(own), torch.nonzero(use).ravel(), torch.nonzero(use if rays is None else rays).ravel()
        n, nv, c = len(idx), len(test), self.c[idx]
        r = torch.stack([(c[..., 0] - K[0, 2]) / K[0, 0], (c[..., 1] - K[1, 2]) / K[1, 1], torch.ones_like(c[..., 0])], -1)
        O = self.own[idx]
        rz = (r @ O[:, 2, :3, None])[..., 0]
        mid = self.mid[self.P[idx].cpu()].to(dev)[:, None]
        tc, half = ((mid - O[:, 2, 3, None]) / rz).reshape(-1), (self.half / rz.abs()).clamp(max=3 * self.half).reshape(-1)
        R = torch.einsum("vij,vkj->vki", own[idx][:, :3, :3], r).reshape(-1, 3)
        o = own[idx][:, None, :3, 3].expand(n, NRAY, 3).reshape(-1, 3)
        who, kk = idx[:, None].expand(n, NRAY).reshape(-1), max(3, round(0.03 * nv))

        def ev(t, full=False):
            m, low, every = t.shape[1], [], []
            X, w = (o[:, None] + R[:, None] * t[..., None]).reshape(-1, 3), who.repeat_interleave(t.shape[1])
            step = 24 if len(X) < 700_000 else 10
            for a in range(0, nv, step):
                V = test[a:a + step]
                q = torch.einsum("vij,nj->vni", inv[V][:, :3, :3], X) + inv[V][:, None, :3, 3]
                z = q[..., 2]
                u, v = q[..., 0] / z * K[0, 0] + K[0, 2], q[..., 1] / z * K[1, 1] + K[1, 2]
                g = torch.stack([(2 * u + 1) / W - 1, (2 * v + 1) / H - 1], -1)[:, None]
                d = torch.nn.functional.grid_sample(self.sd[V], g, align_corners=False, padding_mode="border")[:, 0, 0] * z / K[0, 0] * 1000
                dz = torch.nn.functional.grid_sample(self.dep[V], g, mode="nearest", align_corners=False)[:, 0, 0]
                blind = (u < 2) | (v < 2) | (u > W - 3) | (v > H - 3) | (dz < z - 0.012) | (V[:, None] == w[None])                # fuera de la foto, tapado o la misma foto
                d = torch.where(blind, torch.full_like(d, FAR), d)
                every.append(d if full else None)
                low.append(torch.topk(d, min(kk, len(V)), dim=0, largest=False)[0])
            if full:
                return torch.cat(every)
            return torch.kthvalue(torch.cat(low), kk, dim=0)[0].reshape(-1, m)

        t = tc[:, None] + half[:, None] * torch.linspace(-1, 1, self.nt, device=dev)
        b, j = ev(t).max(1)
        fine = t.gather(1, j[:, None]) + (2 * half / (self.nt - 1))[:, None] * torch.linspace(-1, 1, 7, device=dev)
        b2, j2 = ev(fine).max(1)
        r = torch.maximum(b, b2).cpu().numpy()
        if not blame:
            return r
        d = ev(fine.gather(1, j2[:, None]), True)                                                                                   # fotos x rayos
        return r, (-d - 1.0).clamp(0, 10).mean(1).cpu().numpy()

    def solve(self, T, k, use, ctr, it=30, log="", share=3):
        """Ajusta la pose de la pasada ``k`` (o de un grupo que se mueve junto) con las demás fijas: todos los bordes de la ``k`` y uno de cada ``share`` de las otras."""
        n, k = torch.arange(len(use), device=self.dev), [k] if np.isscalar(k) else list(k)
        rays = use & (torch.isin(self.P, torch.tensor(k, device=self.dev)) | (n % share == 0))
        h = np.r_[[0.003] * 3, [0.0004] * 3]

        def moved(x):
            D = np.eye(4)
            D[:3, :3] = cv2.Rodrigues(np.asarray(x[:3], float))[0]
            D[:3, 3] = np.asarray(x[3:6]) + ctr - D[:3, :3] @ ctr
            return [D @ t if i in k else t for i, t in enumerate(T)]
        for n in range(it):
            r = self.coherence(T, use, rays=rays)
            J = np.stack([(self.coherence(moved(e), use, rays=rays) - self.coherence(moved(-e), use, rays=rays)) / (2 * s) for s, e in zip(h, np.diag(h))], 1)
            b = np.median(r)
            sc = max(0.25, 1.4826 * np.median(np.abs(r - b)))
            w = (1 / (1 + ((r - b) / (1.5 * sc)) ** 2))
            x = -np.linalg.lstsq(np.c_[J, -np.ones(len(r))] * w[:, None], r * w, rcond=None)[0]
            x[:6] *= min(1.0, 2.0 / max(1e-9, np.degrees(np.linalg.norm(x[:3]))))                                                  # pasos de 2 grados como mucho
            T = moved(x)
            if log and n % 5 == 0:
                print(f"  {log} {n}: mediana {b:+.2f} mm, dispersión {sc:.2f} | paso {np.degrees(np.linalg.norm(x[:3])):.2f} grados {1000 * np.linalg.norm(x[3:6]):.2f} mm", flush=True)
            if np.linalg.norm(x[:3]) < 3e-4 and np.linalg.norm(x[3:6]) < 4e-5:
                break
        return T, r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tool", type=Path)
    ap.add_argument("--pasadas", nargs="*", help="por defecto, todas las corregidas; la primera es la referencia")
    ap.add_argument("--fotos", type=int, default=55, help="fotos por pasada: todas las bajas y un reparto del resto")
    ap.add_argument("--espesor-pieza-mm", type=float, default=4.0)
    ap.add_argument("--out", type=Path, help="por defecto, <herramienta>/union.json")
    a = ap.parse_args()
    t0, conf = time.time(), yaml.safe_load((HERE / "herramientas.yaml").read_text())
    col = (conf.get(a.tool.name) or {}).get("contorno")
    if not col:
        raise SystemExit(f"falta el color del contorno de {a.tool.name} en herramientas.yaml")
    import sys
    sys.path.insert(0, str(HERE))
    from join_faces import marker_poses, piece_T
    ds = [a.tool / p for p in a.pasadas] if a.pasadas else sorted(p.parent.parent for p in a.tool.glob("*/correccion/informe.json") if not (p.parent.parent / "partida.json").exists())
    passes, clouds = [], []
    for d in ds:
        v, K, size = load_pass(d, col)
        clouds.append(np.concatenate([x["pts"] for x in v]))
        v.sort(key=lambda x: x["el"])
        low, high = [x for x in v if x["el"] < 36], [x for x in v if x["el"] >= 36]
        room = max(12, a.fotos - len(low))
        passes.append(low[:a.fotos] + [high[i] for i in np.unique(np.linspace(0, len(high) - 1, min(room, len(high))).astype(int))] if high else low)
        print(f"{d.name}: {len(v)} siluetas útiles, uso {len(passes[-1])} ({len(low)} bajas) | {time.time() - t0:.0f} s", flush=True)
    lo, hi = col.get("alto_m", (conf[a.tool.name]["punto_de_mira_m"] - 0.048, conf[a.tool.name]["punto_de_mira_m"] + 0.012))
    mid = torch.tensor([-(lo + hi) / 2] * len(ds), dtype=torch.float32)
    s = Solver(passes, K, size, mid, (hi - lo) / 2)
    # fuera las fotos cuya silueta no concuerda con las de su propia pasada (reflejos, color mal separado)
    eye, good = [np.eye(4)] * len(ds), torch.ones(len(s.P), dtype=torch.bool, device=s.dev)
    for k in range(len(ds)):
        first = None
        for _ in range(6):
            use = good & (s.P == k)
            r, bad = s.coherence(eye, use, blame=True)
            first = np.median(r) if first is None else first
            out = bad > max(0.25, 4 * np.median(bad))
            if not out.any() or use.sum() < 20:
                break
            good[torch.nonzero(use).ravel()[torch.tensor(np.argsort(-bad)[:max(1, min(4, int(out.sum())))].copy(), device=s.dev)]] = False
        print(f"  {ds[k].name} consigo misma: mediana {first:+.2f} mm con todas; {np.median(r):+.2f} sin las {int(((s.P == k) & ~good).sum())} que contradicen a las demás", flush=True)
    from depth_color import align_maps, block_top, top_map
    mk, T, rep = [marker_poses(d) for d in ds], [np.eye(4)], {}
    ctr = np.array([0.162, 0.126, float(mid[0])])
    corners = np.array([[x, y, ctr[2], 1] for x in (0.08, 0.24) for y in (0.05, 0.21)]).T
    diff = lambda A, B: float(1000 * np.linalg.norm((np.linalg.inv(A) @ corners - np.linalg.inv(B) @ corners)[:3], axis=0).max())
    maps, face = {0: top_map(ds[0])}, [0]
    for k in range(1, len(ds)):
        starts = [T[j] @ mk[j][ia][0] @ piece_T(ia, ib, a.espesor_pieza_mm / 1000, 0) @ np.linalg.inv(mk[k][ib][0]) for j in range(k) for ia in mk[j] for ib in mk[k]][:1]
        starts += rough(clouds[0], clouds[k])                                # la forma, igual y dada vuelta, contra la primera pasada
        use, rest = good & (s.P <= k), [np.eye(4)] * (len(ds) - k - 1)
        quick = [s.solve(T + [x] + rest, k, use, ctr, it=8, share=1000) for x in starts]
        Y = max(quick, key=lambda q: np.median(q[1]))[0][k]
        face.append(int(Y[2, 2] < 0))                                        # la vertical dada vuelta: es la otra cara
        twin = next((j for j in range(k) if face[j] == face[k]), None)
        maps[k] = top_map(ds[k])
        if twin is None:
            T.append(Y)
            print(f"{ds[k].name}: la otra cara, por el contorno | {time.time() - t0:.0f} s", flush=True)
        else:                                                                # misma cara: la superficie completa ubica mucho mejor que el contorno
            M, med, frac = align_maps(maps[twin][0], maps[k][0], maps[k][1], np.linalg.inv(T[twin]) @ Y)
            T.append(T[twin] @ M)
            rep[ds[k].name] = {"misma_cara_que": ds[twin].name, "distancia_mm": round(med, 2), "celdas": round(frac, 2), "taco_mm": round(-1000 * block_top(maps[k][0]), 1), "cambio_respecto_del_contorno_mm": round(diff(T[k], Y), 2)}
            print(f"{ds[k].name}: {json.dumps(rep[ds[k].name], ensure_ascii=False)} | {time.time() - t0:.0f} s", flush=True)
    back = [k for k in range(len(ds)) if face[k]]
    if back:                                                                 # una cara contra la otra, como dos bloques, con todas las fotos
        q = torch.arange(len(good), device=s.dev)
        T, r = s.solve(T, back, good, ctr, share=1, log="caras")
        half = [s.solve(T, back, good & (q % 2 == h), ctr, it=10, share=1)[0][back[0]] for h in (0, 1)]
        rep["caras"] = {"mediana_mm": round(float(np.median(r)), 2), "entre_mitades_mm": round(diff(half[0], half[1]), 2)}
        print(f"una cara con la otra: {json.dumps(rep['caras'])} | {time.time() - t0:.0f} s", flush=True)
    out = a.out or a.tool / "union.json"
    out.write_text(json.dumps({"metodo": f"misma cara: superficie completa; una cara con otra: contorno ({col['nombre']}), coherencia de siluetas", "T": {d.name: x.tolist() for d, x in zip(ds, T)}, "pasadas": rep,
                               "caras": [[d.name for d, f in zip(ds, face) if f == c] for c in sorted(set(face))], "error_mm": rep.get("caras", {}).get("entre_mitades_mm", 0.0) / 2}, indent=1, ensure_ascii=False))
    print("escrito", out, flush=True)


if __name__ == "__main__":
    main()
