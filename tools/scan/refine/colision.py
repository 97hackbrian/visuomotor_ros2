#!/usr/bin/env python3
"""Forma de choque de una herramienta: envolventes convexas pequeñas que siguen la superficie, en vez de la descomposición automática del simulador.

Con ``convexDecomposition`` la garra se detenía entre 2 y 11 mm antes de tocar los mangos (la envolvente tapaba las partes cóncavas): apretaba una cuña que no existe
y la tijera roja resbalaba. Aquí la malla se corta por planos, cada vez donde más volumen sobra, hasta que ninguna envolvente se separe de la superficie más de
``tol_agarre_m`` cerca del punto de sujeción o ``tol_m`` en el resto.

    docker run --rm -u 1000:1000 -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 tools/scan/refine/colision.py datasets/scans/hoz/refinado_v2
Reescribe la colisión de ``modelo.usda`` (lo visual no cambia) y anota el resultado en ``refinado.json``. También la usa ``refine.py`` en los modelos nuevos.
"""
import argparse
import heapq
import json
from pathlib import Path

import numpy as np
import trimesh


def _hull(P):
    try:
        return trimesh.convex.convex_hull(P, qhull_options="QbB Pp Qt QJ")
    except Exception:  # noqa: BLE001 - puntos en un plano: sin volumen
        return None


def _gap(h, piece, cuts):
    """Cuánto se separa la envolvente de la superficie que encierra: rayos hacia adentro desde sus caras. Las tapas de los cortes no cuentan."""
    keep = np.ones(len(h.faces), bool)
    c, n = h.triangles_center, h.face_normals
    for q, m in cuts:
        keep &= ~((np.abs((c - q) @ m) < 2e-4) & (np.abs(n @ m) > 0.98))
    if not keep.any():
        return 0.0
    f = np.flatnonzero(keep)
    w = h.area_faces[f] / h.area_faces[f].sum()
    k = np.random.default_rng(0).choice(f, size=160, p=w)
    u = np.random.default_rng(1).dirichlet([1, 1, 1], size=160)
    p = (h.triangles[k] * u[:, :, None]).sum(1)
    return float(np.percentile(_near(piece, p), 97))


def _scene(meshes):
    import open3d as o3d
    s = o3d.t.geometry.RaycastingScene()
    for m in meshes:
        s.add_triangles(o3d.core.Tensor(m.vertices.astype(np.float32)), o3d.core.Tensor(m.faces.astype(np.uint32)))
    return s, o3d.core.Tensor


def _near(piece, p):
    s, T = _scene([piece])
    return s.compute_distance(T(p.astype(np.float32))).numpy()


def _clip(piece, q, n):
    """La parte de la malla del lado de ``n``: triángulos enteros y los cruzados, recortados por el plano."""
    V, F = piece.vertices, piece.faces
    d = (V - q) @ n
    ins = d[F] >= 0
    k = ins.sum(1)
    soup = [V[F[k == 3]]]
    for want in (1, 2):
        f, m = F[k == want], ins[k == want]
        if not len(f):
            continue
        a = np.argmax(m if want == 1 else ~m, 1)                             # el vértice que está solo de su lado
        r = np.arange(len(f))
        A, B, D = f[r, a], f[r, (a + 1) % 3], f[r, (a + 2) % 3]
        x = V[A] + (V[B] - V[A]) * (d[A] / (d[A] - d[B]))[:, None]
        y = V[A] + (V[D] - V[A]) * (d[A] / (d[A] - d[D]))[:, None]
        soup += [np.stack([V[A], x, y], 1)] if want == 1 else [np.stack([x, V[B], V[D]], 1), np.stack([x, V[D], y], 1)]
    t = np.concatenate(soup)
    if len(t) < 4:
        return None
    return trimesh.Trimesh(t.reshape(-1, 3), np.arange(3 * len(t)).reshape(-1, 3), process=True)


def _cut(piece, q, n):
    two = [_clip(piece, q, s * n) for s in (1, -1)]
    return None if any(m is None or len(m.faces) < 4 for m in two) else two


def partir(mesh, centro=None, tol_agarre=0.0006, tol=0.004, radio=0.035, minimo=0.004, maximo=120):
    """Lista de envolventes convexas (trimesh) que cubren ``mesh`` y cuánto sobra en la peor, en veces su tolerancia. Se corta siempre la peor."""
    heap, n = [], 0

    def add(piece, cuts):
        nonlocal n
        h = _hull(piece.vertices)
        if h is None or h.volume < 1e-10:
            return
        near = centro is not None and np.linalg.norm(piece.vertices - centro, axis=1).min() < radio
        bad = 0.0 if np.ptp(piece.vertices, axis=0).max() < minimo else _gap(h, piece, cuts) / (tol_agarre if near else tol)
        n += 1
        heapq.heappush(heap, (-bad * (3.0 if near else 1.0) if bad > 1 else 0.0, n, piece, cuts, h, bad))

    for m in [m for m in mesh.split(only_watertight=False) if len(m.faces) >= 8] or [mesh]:
        add(m, [])
    while heap[0][0] < 0 and len(heap) < maximo:
        _, _, piece, cuts, h, bad = heapq.heappop(heap)
        best = None
        for ax in np.linalg.svd(piece.vertices - piece.vertices.mean(0), full_matrices=False)[2]:
            t = piece.vertices @ ax
            for f in (0.3, 0.5, 0.7):
                q = ax * (t.min() + f * np.ptp(t))
                two = _cut(piece, q, ax)
                if two is None:
                    continue
                v = sum(x.volume for x in (_hull(m.vertices) for m in two) if x is not None)
                if best is None or v < best[0]:
                    best = (v, two, q, ax)
        if best is None:
            n += 1
            heapq.heappush(heap, (0.0, n, piece, cuts, h, bad))
            continue
        for m in best[1]:
            for x in [x for x in m.split(only_watertight=False) if len(x.faces) >= 4] or [m]:
                add(x, cuts + [(best[2], best[3])])
    return [k[4] for k in heap], max(k[5] for k in heap)


def escribir(usda, hulls):
    from pxr import Usd, UsdGeom, UsdPhysics, Vt
    st = Usd.Stage.Open(str(usda))
    root = f"{st.GetDefaultPrim().GetPath()}/colision"
    st.RemovePrim(root)
    g = UsdGeom.Xform.Define(st, root)
    g.CreatePurposeAttr(UsdGeom.Tokens.guide)
    for i, h in enumerate(hulls):
        c = UsdGeom.Mesh.Define(st, f"{root}/p{i:03d}")
        c.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(h.vertices.astype(np.float32)))
        c.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(h.faces), 3, np.int32)))
        c.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(h.faces.astype(np.int32).ravel()))
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(c.GetPrim()).CreateApproximationAttr("convexHull")
    st.GetRootLayer().Save()


def ancho_en(hulls, g, alto=0.008, largo=0.010):
    """Ancho entre los dedos según las envolventes y según la malla: rayos paralelos al cierre en la franja que cubren las yemas."""
    w, x, y, z = g["quat_wxyz"]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    c = np.array(g["centro"])

    o, v = (k.ravel() for k in np.meshgrid(np.linspace(-largo, largo, 15), np.linspace(-0.001, alto, 7)))

    def lados(meshes):
        s, T = _scene(meshes)
        out = 0.0
        for sg in (1, -1):
            org = c + np.stack([np.full_like(o, sg * 0.045), o, v], 1) @ R.T
            t = s.cast_rays(T(np.c_[org, np.tile(-sg * R[:, 0], (len(o), 1))].astype(np.float32)))["t_hit"].numpy()
            out += 0.045 - t[t < 0.09].min()
        return out
    return lados


def rehacer(carpeta, tol_mm=4.0, tol_agarre_mm=0.6, maximo=120, caras=16000, probar=False, base_plana_mm=None):
    """Calcula las envolventes de ``carpeta`` (salida de refine.py) y las deja en ``modelo.usda``. Sin punto de sujeción, la misma tolerancia en toda la pieza.

    ``base_plana_mm``: en una herramienta que se para sobre su base, lo que quede a menos de eso del piso va al piso (sin él, lo anotado en ``refinado.json``). Con 0,3 mm de
    desnivel el rociador se balanceaba solo: 1,7° y hasta 6 mm en el mango (2026-12-31)."""
    import open3d as o3d
    carpeta = Path(carpeta)
    rep = json.loads((carpeta / "refinado.json").read_text())
    g = rep.get("punto_de_sujecion")
    propia = carpeta / "malla_choque.ply"                                    # refine.py --malla-choque: lo blando (una correa) no choca
    m = o3d.io.read_triangle_mesh(str(propia if propia.exists() else carpeta / "malla.ply"))
    if len(m.triangles) > caras:
        m = m.simplify_quadric_decimation(caras)
    base = rep["fisica"].get("base_plana_mm", 0) if base_plana_mm is None else base_plana_mm
    V = np.array(m.vertices)
    V[V[:, 2] < base / 1000, 2] = 0.0
    mesh = trimesh.Trimesh(V, np.asarray(m.triangles), process=True)
    hulls, worst = partir(mesh, np.array(g["centro"]) if g else None, tol_agarre_mm / 1000, tol_mm / 1000, maximo=maximo)
    text = f"{carpeta}: {len(hulls)} envolventes; la peor sobra {worst:.1f} veces su tolerancia"
    if g:
        lados = ancho_en(hulls, g)
        text += f"; ancho entre los dedos {1000 * lados([mesh]):.1f} mm en la malla y {1000 * lados(hulls):.1f} en la colisión"
    print(text, flush=True)
    if probar:
        return
    escribir(carpeta / "modelo.usda", hulls)
    rep["fisica"]["colision"] = f"{len(hulls)} envolventes convexas (colision.py: {tol_agarre_mm} mm junto al punto de sujeción, {tol_mm} mm en el resto)"
    if base:
        rep["fisica"]["base_plana_mm"] = base
    (carpeta / "refinado.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("--tol-mm", type=float, default=4.0)
    ap.add_argument("--tol-agarre-mm", type=float, default=0.6)
    ap.add_argument("--maximo", type=int, default=120, help="envolventes por herramienta")
    ap.add_argument("--caras", type=int, default=16000)
    ap.add_argument("--base-plana-mm", type=float, default=None, help="las que se paran sobre su base: lo que quede a menos de esto del piso va al piso")
    ap.add_argument("--probar", action="store_true", help="solo mide: no escribe el USD")
    a = ap.parse_args()
    rehacer(a.carpeta, a.tol_mm, a.tol_agarre_mm, a.maximo, a.caras, a.probar, a.base_plana_mm)


if __name__ == "__main__":
    main()
