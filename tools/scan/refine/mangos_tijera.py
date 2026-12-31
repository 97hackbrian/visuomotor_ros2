#!/usr/bin/env python3
"""Los dos mangos de la tijera de fruta como tubos lisos, ajustados a su contorno naranja en las fotos (2026-12-31).

    docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/mangos_tijera.py \\
        datasets/scans/tijera_fruta BASE.ply UNION.json SALIDA

Son canales en U recubiertas de plástico: redondas por fuera y con una ranura del lado de adentro. La profundidad las deja con bordes ondulados y una lengüeta donde se juntan las
dos caras; tallarlas vóxel por vóxel, con escalones. Aquí la sección recorre una línea suave. En cada borde de cada foto, el rayo es tangente al mango: eso da la función de apoyo de
la sección, h(s, θ) = lo más lejos que llega en la dirección θ a la altura s del mango, y se ajusta con una spline en s y pocas armónicas en θ (mínimos cuadrados robustos). Arriba y
abajo, donde ninguna foto lo ve de canto, manda la profundidad.

``BASE.ply``: salida de caras.py con la misma unión (marco del tablero A). ``UNION.json``: pose de cada pasada. Una de cada cuatro fotos (k % 4 == 1) no se usa y mide el resultado.
Escribe ``mango_izq.ply`` y ``mango_der.ply``, y los mismos sin la ranura para la forma de choque (``_liso``), cerradas, en el marco de ``refinado_v4`` (z sin bajar) y ``mangos.json``.
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.interpolate import BSpline, UnivariateSpline

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
import contorno_fotos as C  # noqa: E402
from refine import Pasada  # noqa: E402

# leídos en la foto 389 (casi desde arriba), en planta y en metros: dónde empieza el plástico y dónde termina el mango. En el izquierdo, la correa tapa el tramo del medio: tres centros
EMPIEZA = {"izq": ((-0.0004, 0.0536), (-0.0035, 0.0400)), "der": ((0.0272, -0.0135), (0.0157, -0.0046))}
TERMINA = {"izq": (-0.0899, 0.0388), "der": (-0.0428, -0.0698)}
CENTROS = {"izq": [(-0.0675, 0.0409), (-0.0750, 0.0398), (-0.0815, 0.0389)], "der": []}
RANURA_ALTO, RANURA_HONDO, RANURA_FIN = 0.0078, 0.0040, 0.012               # la ranura: alto, hondo (cortes de la profundidad) y cuánto antes de la punta se cierra
ARMONICAS, NUDOS, NS, NP = 5, 8, 150, 120


class Mango:
    def __init__(self, base, lado):
        """Línea del mango: el centro de los cortes de ``base``, suavizado. n: hacia afuera (lejos del otro mango)."""
        V, e, f = np.asarray(base.vertices), np.mean(EMPIEZA[lado], 0), np.array(TERMINA[lado])
        d = (f - e) / np.linalg.norm(f - e)
        a, w = (V[:, :2] - e) @ d, (V[:, :2] - e) @ np.array([-d[1], d[0]])
        lim = min([np.linalg.norm(f - e) - 0.006] + [(np.array(q) - e) @ d - 0.004 for q in CENTROS[lado]])
        q = [e]
        for x in np.arange(0.004, lim, 0.004):
            k = (np.abs(a - x) < 0.002) & (np.abs(w) < 0.013)
            q.append((np.percentile(V[k, :2], 3, axis=0) + np.percentile(V[k, :2], 97, axis=0)) / 2)
        q = np.array(q + [np.array(r) for r in CENTROS[lado]] + [f])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        self.fx, self.fy = (UnivariateSpline(t, q[:, i], k=3, s=len(t) * 0.0007 ** 2) for i in (0, 1))
        self.lado, self.zc, self.s0, self.L = lado, 0.0112, 0.0, t[-1]
        g = np.linspace(-0.006, self.L + 0.006, 600)
        self.g, self.gc = g, np.c_[self.fx(g), self.fy(g)]
        self.k = np.r_[[self.s0] * 3, np.linspace(self.s0, self.L - 0.014, NUDOS), self.L - np.array([0.009, 0.005, 0.0]), [self.L] * 3]      # más nudos en la punta
        self.a = np.zeros(((len(self.k) - 4), 2 * ARMONICAS + 1))
        self.a[:, 0] = 0.0065

    def marco(self, s):
        c = np.c_[self.fx(s), self.fy(s)]
        t = np.c_[self.fx(s, 1), self.fy(s, 1)]
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        n = np.c_[-t[:, 1], t[:, 0]] * (-1 if self.lado == "izq" else 1)
        return c, t, n

    def estacion(self, P):
        i = np.linalg.norm(P[:, None, :2] - self.gc[None, ::4], axis=2).argmin(1) * 4
        s = self.g[i]
        c, t, _ = self.marco(s)
        return s + ((P[:, :2] - c) * t).sum(1)

    def bs(self, s):
        s = np.clip(s, self.s0 + 0.001, self.L - 0.0025)
        return BSpline.design_matrix(s, self.k, 3).toarray()

    @staticmethod
    def bt(th):
        return np.concatenate([np.ones((len(th), 1))] + [f(m * th)[:, None] for m in range(1, ARMONICAS + 1) for f in (np.cos, np.sin)], 1)

    def h(self, s, th):
        return ((self.bs(s) @ self.a) * self.bt(th)).sum(1)

    def ajustar(self, s, th, h, w, vueltas=12):
        """h(s, θ) por mínimos cuadrados robustos, penalizando armónicas altas y cambios bruscos a lo largo."""
        B, T = self.bs(s), self.bt(th)
        X = (B[:, :, None] * T[:, None, :]).reshape(len(s), -1)
        nb, nt = B.shape[1], T.shape[1]
        D = np.diff(np.eye(nb), 2, axis=0)
        orden = np.r_[0, np.repeat(np.arange(1, ARMONICAS + 1), 2)]
        reg = np.kron(D.T @ D, np.diag(1.0 + orden ** 2)) * 2.0 + np.kron(np.eye(nb), np.diag((orden / 3.0) ** 4)) * 0.4
        reg *= w.sum() / 4000
        r = w.copy()
        for _ in range(vueltas):
            a = np.linalg.solve((X * r[:, None]).T @ X + reg + 1e-9 * np.eye(nb * nt), (X * r[:, None]).T @ h)
            e = h - X @ a
            c = 1.5 * np.median(np.abs(e)) + 1e-5
            r = w / (1 + (e / c) ** 2)
        self.a = a.reshape(nb, nt)
        return float(np.median(np.abs(e[w >= 0.99]))) if (w >= 0.99).any() else None

    def malla(self, ranura=True):
        # estaciones más juntas en la punta, que es redonda
        punta = 0.0035
        s = np.unique(np.r_[np.linspace(self.s0, self.L - punta, NS), self.L - punta + punta * np.sin(np.linspace(0, np.pi / 2, 26))])
        s = np.r_[s[s < self.L - 1e-5], self.L - 1e-5]
        th, ps = np.linspace(0, 2 * np.pi, 180, endpoint=False), np.linspace(0, 2 * np.pi, NP, endpoint=False)
        H = self.bs(s) @ self.a @ self.bt(th).T                                # (ns, nθ)
        cs = np.cos(ps[:, None] - th[None])
        R = np.where(cs[None] > 0.08, H[:, None, :] / np.maximum(cs[None], 0.08), 9.0).min(2)          # la sección: lo que queda dentro de todas las tangentes
        k = np.sqrt(np.clip(1 - ((s - (self.L - punta)) / punta).clip(0, 1) ** 2, 0.0004, 1))
        u, v = R * np.cos(ps), R * np.sin(ps)
        for q in (u, v):                                                       # se cierra hacia el centro de la propia sección, no hacia la línea del mango
            m0 = (q.max(1, keepdims=True) + q.min(1, keepdims=True)) / 2
            q[:] = m0 + (q - m0) * k[:, None]
        if ranura:
            b = np.clip((self.L - RANURA_FIN - s) / 0.012, 0, 1)[:, None] * np.clip((s - 0.001) / 0.010, 0, 1)[:, None]
            vm = (v.max(1) + v.min(1))[:, None] / 2
            piso = u.min(1, keepdims=True) + RANURA_HONDO * b * np.exp(-(np.abs(v - vm) / (RANURA_ALTO / 2)) ** 4)
            u = np.where(u < 0, np.maximum(u, piso), u)
        c, t, n = self.marco(s)
        X = np.concatenate([c[:, None] + u[..., None] * n[:, None], (self.zc + v)[..., None]], 2)
        V, F, m = X.reshape(-1, 3), [], len(s)
        i, j = np.meshgrid(np.arange(m - 1), np.arange(NP), indexing="ij")
        i, j = i.ravel(), j.ravel()
        a, b_, c_, d = i * NP + j, i * NP + (j + 1) % NP, (i + 1) * NP + (j + 1) % NP, (i + 1) * NP + j
        V = np.r_[V, X[0].mean(0, keepdims=True), X[-1].mean(0, keepdims=True)]
        e = np.arange(NP)
        F = np.r_[np.c_[a, b_, c_], np.c_[a, c_, d], np.c_[np.full(NP, m * NP), (e + 1) % NP, e], np.c_[np.full(NP, m * NP + 1), (m - 1) * NP + e, (m - 1) * NP + (e + 1) % NP]]
        M = trimesh.Trimesh(V, F, process=False)
        if M.volume < 0:
            M.invert()
        return M


def o3(M):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(M.vertices), o3d.utility.Vector3iVector(M.faces))
    m.compute_vertex_normals()
    return m


def naranja(c):
    b, g, r = c[:, 0], c[:, 1], c[:, 2]
    return (r > 1.45 * g) & (r - b > 50)


def main():
    d, base, union, out = Path(sys.argv[1]), sys.argv[2], json.load(open(sys.argv[3]))["T"], Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    TA = np.array(json.loads((d / "refinado_v4" / "marcos.json").read_text())["T_herramienta_tableroA"])
    B = trimesh.load(base)
    B.apply_transform(TA)
    usar, aparte = [], []
    for n in union:
        p = Pasada(d / n, False)
        p.mapa_color, p.T_A = np.load(d / "refinado_v4" / f"color_{n}.npy").astype(np.float32), np.array(union[n])
        F = [(k, f) for k, f in enumerate(p.frames) if f["error_px"] < 0.7 and f["avance_mm"] < 0.5]
        L = [(p, f) for k, f in F if k % 4 != 1]
        usar += L[::max(1, len(L) // 70)]
        aparte.append((n, [(p, f) for k, f in F if k % 4 == 1]))
    M = {k: Mango(B, k) for k in ("izq", "der")}
    pts, idx = trimesh.sample.sample_surface(B, 200000, seed=0)
    nor = B.face_normals[idx]
    prof = {}
    for k, m in M.items():                                                     # la profundidad: apoyo de cada corte, solo arriba y abajo
        s = m.estacion(pts)
        c, t, n = m.marco(s)
        u, v, th = ((pts[:, :2] - c) * n).sum(1), pts[:, 2] - m.zc, np.arctan2(nor[:, 2], (nor[:, :2] * n).sum(1))
        q = (s > 0) & (s < m.L) & (np.abs(u) < 0.011) & (np.abs(np.sin(th)) > 0.80) & (np.abs(v) > 0.003) & (np.sign(v) == np.sign(np.sin(th)))
        if k == "izq":
            q &= s < 0.058                                                     # más allá está la correa
        prof[k] = (s[q], th[q], u[q] * np.cos(th[q]) + v[q] * np.sin(th[q]), np.full(q.sum(), 0.12))
        m.ajustar(*prof[k])
    rep = {"base": base, "fotos": len(usar), "vueltas": []}
    for vuelta in range(5):
        T = {k: m.malla(ranura=False) for k, m in M.items()}
        b = C.medir(o3(trimesh.util.concatenate(list(T.values()))), usar, TA, alcance=24 if vuelta < 2 else 16)
        q0 = naranja(b["color"]) & (np.abs(b["mm"]) < (6 if vuelta < 2 else 3))
        r = {}
        for k, m in M.items():
            q = q0 & ((b["P"][:, 1] > 0) == (k == "izq"))
            P, N, mm = b["P"][q], b["N"][q], b["mm"][q] / 1000
            s = m.estacion(P)
            c, t, n = m.marco(s)
            Nt, Nn, Nz = (N[:, :2] * t).sum(1), (N[:, :2] * n).sum(1), N[:, 2]
            f = (np.abs(Nt) < 0.80) & (s > 0.001) & (s < m.L - 0.001)            # la sección pasa por el borde con la normal proyectada, aunque el mango se afine
            X, w = P + N * mm[:, None], np.hypot(Nn, Nz)
            cn, sn = Nn / w, Nz / w
            hh = ((X[:, :2] - c) * n).sum(1) * cn + (X[:, 2] - m.zc) * sn
            e = m.ajustar(*(np.r_[x, y] for x, y in zip((s[f], np.arctan2(sn, cn)[f], hh[f], np.ones(f.sum())), prof[k])))
            r[k] = {"bordes": int(f.sum()), "falta_mediana_mm": round(1000 * float(np.median(mm[f])), 2), "abs_mediana_mm": round(1000 * float(np.median(np.abs(mm[f]))), 2),
                    "residuo_mm": round(1000 * e, 2), "largo_mm": round(1000 * m.L, 1)}
        rep["vueltas"].append(r)
        print(json.dumps(r), flush=True)
    S = trimesh.util.concatenate([m.malla() for m in M.values()])
    for k, m in M.items():
        m.malla().export(out / f"mango_{k}.ply")
        m.malla(ranura=False).export(out / f"mango_{k}_liso.ply")             # para el choque: los dedos son planos y no entran en la ranura
    med = o3(S)
    rep["aparte"] = {}
    for n, L in aparte:
        b = C.medir(med, L, TA)
        q = naranja(b["color"])
        rep["aparte"][n[-5:]] = {"fotos": len(L), "bordes": int(q.sum()), "mediana_mm": round(float(np.median(b["mm"][q])), 2), "abs_mediana_mm": round(float(np.median(np.abs(b["mm"][q]))), 2),
                                 "p95_mm": round(float(np.percentile(np.abs(b["mm"][q]), 95)), 2)}
    rep["caja_mm"] = (1000 * S.bounds).round(1).tolist()
    (out / "mangos.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({"aparte": rep["aparte"], "caja_mm": rep["caja_mm"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
