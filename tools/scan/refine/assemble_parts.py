#!/usr/bin/env python3
"""Arma una herramienta con sus piezas ya modeladas: textura, materiales, forma de choque y USD, con los mismos archivos que ``refine.py`` (2026-12-31).

    docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/assemble_parts.py \\
        datasets/scans/tijera_poda --piezas datasets/scans/tijera_poda/piezas --marco-de datasets/scans/tijera_poda/refinado_v9 --out datasets/scans/tijera_poda/refinado_v10

Las piezas (``pruning_shears_parts.py``) son mallas cerradas en el marco de ``--marco-de`` y se quedan sueltas: cada una conserva sus aristas y su material (``materials.py``). De las fotos sale solo el dibujo de
cada pieza (rayas, óxido, marcas): cada píxel dividido por el promedio de alrededor sin salirse de la pieza, así no arrastra la luz ni los brillos de ese día. Primero manda la foto de cerca del teléfono
(``<herramienta>/foto_telefono/``: ``foto.png`` y ``camara.json``), que ve una cara; donde no llega, las del escaneo. Lo que nadie ve queda del color de su material. Una tijera con bisagra
(``MITAD_A`` en el módulo de sus piezas) puede estar algo más abierta en la foto (``apertura_deg``), y termina en ``articular_tijera.py``, con su física de siempre. Con
``FISICA_DE`` en ese módulo, el choque, la masa y su centro son los de ese refinado, sin tocar: solo cambia lo que se ve.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from materials import MATERIALES, a_luz, a_srgb, normales_esquina  # noqa: E402


def dibujo(im, pieza, px_mm, mats, borde):
    """La foto (RGB) sin su luz: por pieza, cada píxel entre el promedio de alrededor. ``pieza``: número de la que toca cada píxel, o -1. -> (razón, dónde vale)."""
    I = a_luz(im.astype(np.float32) / 255)
    blanco = np.median(I[pieza < 0], 0)                                        # el mantel: la exposición y el tono de la luz
    out, vale = np.ones_like(I), np.zeros(pieza.shape, np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * borde + 1,) * 2)
    for i in np.unique(pieza[pieza >= 0]):
        m = (pieza == i).astype(np.uint8)
        if mats[i].get("foto"):
            out[m > 0], vale[m > 0] = np.clip(0.85 * I[m > 0] / blanco, 0, 1), 1
            continue
        x, y, w, h = cv2.boundingRect(m)
        s = max(2.0, mats[i]["mm"] * px_mm)
        g = int(3 * s)
        r = (slice(max(0, y - g), y + h + g), slice(max(0, x - g), x + w + g))
        m, J = m[r], I[r]
        n = cv2.erode(m, k)                                                    # el borde de la pieza mezcla dos colores: no cuenta
        n = (n * (J.max(-1) < 0.93)).astype(np.float32)                        # ni lo que la foto quemó
        if n.sum() < 30:
            continue
        e = 0.25                                                               # a un cuarto de tamaño: el promedio es ancho
        a = lambda q: cv2.resize(cv2.GaussianBlur(cv2.resize(q, None, fx=e, fy=e, interpolation=cv2.INTER_AREA), (0, 0), max(0.8, s * e)), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)  # noqa: E731
        medio = a(J * n[..., None]) / np.maximum(a(n), 1e-3)[..., None]
        q = np.clip((J + 0.004) / (medio + 0.004), 0.12, 60.0)
        # hasta el canto de la pieza, lo del borde sano más cercano
        cerca = lambda z: cv2.GaussianBlur(z, (0, 0), 1.5 * borde + 1)  # noqa: E731
        relleno = cerca(q * n[..., None]) / np.maximum(cerca(n), 1e-3)[..., None]
        q = np.where(n[..., None] > 0, q, np.where(cerca(n)[..., None] > 0.02, relleno, 1.0))
        out[r] = np.where(m[..., None] > 0, q, out[r])
        vale[r] = np.maximum(vale[r], m)
    return out, vale


def dibujo_de(d, X, falta):
    """El dibujo de un modelo de una sola piel ya pintado, llevado a los puntos ``X`` que lo piden. -> (cuáles, razón)."""
    import materials as M
    from articular_tijera import obj
    from refine import texeles
    from scipy.spatial import cKDTree
    im = cv2.imread(str(d / "textura.png"))[..., ::-1]
    V, UV, _, F = obj(d / "visual.obj")
    tx, ty, _, _, _, X2, _ = texeles(V.astype(np.float32), F, UV, im.shape[0])
    c = a_luz(im[ty, tx].astype(np.float32) / 255)
    clase = getattr(M, d.resolve().parent.name)(d, X2, c, json.loads((d / "refinado.json").read_text())).astype(str)
    r = np.ones_like(c)
    for k in np.unique(clase):
        q = clase == k
        r[q] = np.clip((c[q] + 0.004) / (M.promedio_cerca(X2[q], c[q], np.zeros(q.sum(), int), MATERIALES[k]["mm"] / 1000) + 0.004), 0.1, 60)
    n = np.flatnonzero(falta)
    dist, i = cKDTree(X2[::2]).query(X[n], distance_upper_bound=0.004, workers=-1)
    ok = np.isfinite(dist)
    return n[ok], r[::2][i[ok]]


def main():
    from refine import Pasada, centro_de_masa, cotas, desplegar, escribir_usd
    from unir_piezas import unir
    import trimesh
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("herramienta", type=Path)
    ap.add_argument("--piezas", type=Path, required=True)
    ap.add_argument("--marco-de", type=Path, required=True, help="refinado anterior: su marco, su punto de sujeción y sus correcciones de color")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--textura", type=int, default=4096)
    ap.add_argument("--fotos", type=int, default=8, help="fotos del escaneo que pintan lo que el teléfono no ve")
    ap.add_argument("--bajar-z", type=float, default=None, help="mm que se baja el modelo; por defecto, lo justo para que el punto más bajo quede en 0")
    a = ap.parse_args()
    t0 = time.time()
    import importlib
    P = importlib.import_module({"tijera_poda": "pruning_shears_parts", "recolector": "fruit_picker_parts", "tijera_fruta": "fruit_shears_parts", "hoz": "sickle_parts", "rociador": "sprayer_parts"}[a.herramienta.name])
    a.out.mkdir(parents=True)
    ref = json.loads((a.marco_de / "refinado.json").read_text())
    marcos = {k: np.array(v) for k, v in json.loads((a.marco_de / "marcos.json").read_text()).items()}
    TA = marcos["T_herramienta_tableroA"]
    C2 = np.array(P.C2)
    C2[:3, 3] /= 1000
    if (a.herramienta / "union.json").exists():                                # la unión vigente de las caras, que puede ser posterior a ese marco
        marcos |= {f"T_tableroA_{k}": np.array(v) for k, v in json.loads((a.herramienta / "union.json").read_text())["T"].items()}
    for k in marcos:                                                           # la cara 2, con su inclinación corregida
        if "cara2" in k:
            marcos[k] = np.linalg.inv(TA) @ C2 @ TA @ marcos[k]

    nombres = [n for n in P.MATERIAL if (a.piezas / f"{n}.ply").exists()]
    V, F, pid, nv = [], [], [], 0
    for i, n in enumerate(nombres):
        m = o3d.io.read_triangle_mesh(str(a.piezas / f"{n}.ply"))
        V.append(np.asarray(m.vertices))
        F.append(np.asarray(m.triangles) + nv)
        pid.append(np.full(len(m.triangles), i))
        nv += len(m.vertices)
    V, F, pid = np.concatenate(V), np.concatenate(F), np.concatenate(pid)
    a.bajar_z = 0.0 if hasattr(P, "FISICA_DE") else a.bajar_z
    baja = float(V[:, 2].min()) if a.bajar_z is None else a.bajar_z / 1000     # el punto más bajo, a la mesa
    mats = [dict(MATERIALES[P.MATERIAL[n]]) for n in nombres]
    print(f"[armar] {len(nombres)} piezas, {len(F)} caras; se sube {-1000 * baja:.2f} mm", flush=True)

    vmap, F2, UV, tx, ty, t, _, _, X, N = desplegar(V, F, a.textura)
    assert len(F2) == len(F)
    p = pid[t]
    print(f"[armar] {len(X) / 1e6:.1f} millones de texeles ({time.time() - t0:.0f} s)", flush=True)

    fotos, mitad = [], [nombres.index(n) for n in getattr(P, "MITAD_A", ())]
    d = a.herramienta / "foto_telefono"
    if d.exists():
        c = json.loads((d / "camara.json").read_text())
        fotos.append((cv2.imread(str(d / "foto.png"))[..., ::-1], np.array(c["K"]), np.array(c["T_herramienta_camara"]), 50.0, 3, np.radians(c.get("apertura_deg", 0.0))))
    L = []
    for k in marcos:
        if k.startswith("T_tableroA_"):
            q = Pasada(a.herramienta / k[11:], False)
            mapa = a.marco_de / f"color_{k[11:]}.npy"
            q.mapa_color = np.load(mapa).astype(np.float32) if mapa.exists() else None
            for f in q.frames:
                T = TA @ marcos[k] @ np.array(f["T_board_cam"])
                if f["error_px"] < 0.7 and f["avance_mm"] < 0.45:
                    L.append((q, f["i"], T))
    centro = V.mean(0)
    alto = lambda T: abs((T[:3, 3] - centro)[2]) / np.linalg.norm(T[:3, 3] - centro)  # noqa: E731
    vista = np.sign(fotos[0][2][2, 3] - centro[2]) if fotos else 0                               # la cara que ve el teléfono
    for lado in (1, -1):                                                       # las más altas, donde se ve toda la cara
        for q, i, T in sorted((z for z in L if np.sign(z[2][2, 3] - centro[2]) == lado), key=lambda z: -alto(z[2]))[: a.fotos if lado != vista else 3]:
            if hasattr(P, "TEXTURA_DE"):
                continue
            k = q.Kc
            fotos.append((q.color(i)[..., ::-1], np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]]), T, 1.0, 2, 0.0))

    def posar(Q, cuales, giro, centro=True):
        """Puntos (o normales) de la mitad que gira, girados alrededor del eje de la bisagra."""
        if not giro:
            return Q
        e = np.array([*P.PERNO, 0.0]) / 1000 if centro else np.zeros(3)
        co, se = np.cos(giro), np.sin(giro)
        Q = Q.copy()
        Q[cuales] = (Q[cuales] - e) @ np.array([[co, se, 0], [-se, co, 0], [0, 0, 1.0]]) + e
        return Q
    va = np.zeros(len(V), bool)
    va[F[np.isin(pid, mitad)].ravel()] = True
    xa = np.isin(p, mitad)

    suma, peso = np.zeros((len(X), 3), np.float32), np.zeros(len(X), np.float32)
    for im, K, T, fuerza, borde, giro in fotos:
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.core.Tensor(posar(V, va, giro).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        X_, N_ = posar(X, xa, giro), posar(N, xa, giro, False)
        H, W = im.shape[:2]
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        r = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ T[:3, :3].T.astype(np.float32)
        h = sc.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(T[:3, 3].astype(np.float32), r.shape), r], -1).astype(np.float32)))
        z, prim = h["t_hit"].numpy(), h["primitive_ids"].numpy()                # z: profundidad en la cámara (el rayo tiene z = 1)
        toca = np.isfinite(z)
        cual = np.where(toca, pid[np.where(toca, prim, 0)], -1)
        D, vale = dibujo(im, cual, K[0, 0] / float(np.median(z[toca])) / 1000, mats, borde)
        Q = (X_ - T[:3, 3]) @ T[:3, :3]
        x, y = Q[:, 0] / Q[:, 2] * K[0, 0] + K[0, 2], Q[:, 1] / Q[:, 2] * K[1, 1] + K[1, 2]
        ok = (x > 1) & (y > 1) & (x < W - 2) & (y < H - 2) & (Q[:, 2] > 0)
        i, j = np.round(y).clip(0, H - 1).astype(int), np.round(x).clip(0, W - 1).astype(int)
        ok &= (np.abs(np.where(toca, z, 9.0)[i, j] - Q[:, 2]) < 0.0006) | ((cual[i, j] == p) & (np.abs(np.where(toca, z, 9.0)[i, j] - Q[:, 2]) < 0.002))
        d_ = T[:3, 3] - X_
        cos = (N_ * d_).sum(1) / np.linalg.norm(d_, axis=1)
        ok &= cos > 0.28
        n = np.flatnonzero(ok)
        filas = lambda q: np.resize(q, (len(n) // 4096 + 1, 4096)).astype(np.float32)  # noqa: E731
        c = cv2.remap(D.astype(np.float32), filas(x[n]), filas(y[n]), cv2.INTER_LINEAR).reshape(-1, 3)[: len(n)]
        w = fuerza * np.clip((cos[n] - 0.28) / 0.3, 0.02, 1) * cos[n] ** 2
        suma[n] += w[:, None] * c
        peso[n] += w
        print(f"[armar] foto: pinta el {100 * len(n) / len(X):.0f} % de los texeles ({time.time() - t0:.0f} s)", flush=True)
    impresa = np.isin(p, [i for i, m in enumerate(mats) if m.get("foto")])
    if hasattr(P, "TEXTURA_DE"):                                               # donde el teléfono no ve, el dibujo de la textura de ese refinado (letras y botones de una sola foto)
        n, r = dibujo_de(a.herramienta / P.TEXTURA_DE, X, (peso < 12) & ~impresa)
        suma[n] += r
        peso[n] += 1.0
        print(f"[armar] del modelo anterior, el {100 * len(n) / len(X):.0f} % ({time.time() - t0:.0f} s)", flush=True)
    raz = np.where(peso[:, None] > 0, suma / np.maximum(peso, 1e-6)[:, None], 1.0)
    raz[impresa & (peso <= 0)] = 0.012                                         # el canto de una calcomanía, oscuro

    col, rug, met = np.zeros((len(X), 3), np.float32), np.zeros(len(X), np.float32), np.zeros(len(X), np.float32)
    clase = [P.MATERIAL[n] for n in nombres]
    quien = p.copy()
    for nombre, otro, zona in getattr(P, "ZONAS", ()):                          # una parte de una pieza con otro material
        k = (p == nombres.index(nombre)) & zona(1000 * X, N)
        clase.append(otro)
        quien[k] = len(clase) - 1
    for i, c in enumerate(clase):
        k, m = quien == i, MATERIALES[c]
        base = a_luz(np.array(m["color"], np.float32) / 255)
        g = raz[k] ** m["dibujo"]
        col[k] = np.clip(base * g, 0, 0.97)
        gris = raz[k].mean(1)
        rug[k] = np.clip(m["rug"] * np.clip(1 + 0.25 * m["dibujo"] * (1 - gris), 0.8, 1.35), 0.05, 1)
        met[k] = m["metal"]
    tex, orm, hay = np.zeros((a.textura, a.textura, 3), np.float32), np.zeros((a.textura, a.textura, 3), np.float32), np.zeros((a.textura, a.textura), np.uint8)
    tex[ty, tx], orm[ty, tx], hay[ty, tx] = a_srgb(col), np.stack([np.ones(len(X)), rug, met], 1), 1
    lab = cv2.distanceTransformWithLabels(1 - hay, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]     # el fondo, con lo pintado más cercano: visto de lejos se promedian vecinos
    for q in (tex, orm):
        fuente = np.zeros((lab.max() + 1, 3), np.float32)
        fuente[lab[hay > 0]] = q[hay > 0]
        q[hay == 0] = fuente[lab[hay == 0]]
    cv2.imwrite(str(a.out / "textura.png"), (255 * tex[..., ::-1] + 0.5).astype(np.uint8))
    cv2.imwrite(str(a.out / "orm.png"), (255 * orm[..., ::-1] + 0.5).astype(np.uint8))

    # choque: todo unido en un sólido
    choque = nombres[:1] if mitad or hasattr(P, "FISICA_DE") else getattr(P, "CHOQUE", nombres)            # otra pieza en vez de las que se ven: un cuello hueco, lleno. Con bisagra, lo pone articular_tijera.py
    mm = unir([trimesh.load(a.piezas / f"{n}.ply", process=True) for n in choque], 0.0004, 0.00024)
    mm.translate((0, 0, -baja))
    o3d.io.write_triangle_mesh(str(a.out / "malla_choque.ply"), mm)
    V = V - [0, 0, baja]
    todo = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))
    todo.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(a.out / "malla.ply"), todo)

    Nc = normales_esquina(V, F).reshape(-1, 3)
    V2 = V[vmap]
    with open(a.out / "visual.obj", "w") as f:
        f.write("mtllib visual.mtl\nusemtl escaneo\n")
        np.savetxt(f, V2, fmt="v %.6f %.6f %.6f")
        np.savetxt(f, UV, fmt="vt %.6f %.6f")
        np.savetxt(f, Nc, fmt="vn %.4f %.4f %.4f")
        e, k = F2.astype(np.int64) + 1, np.arange(3 * len(F2)).reshape(-1, 3) + 1
        np.savetxt(f, np.stack([e[:, 0], e[:, 0], k[:, 0], e[:, 1], e[:, 1], k[:, 1], e[:, 2], e[:, 2], k[:, 2]], 1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
    (a.out / "visual.mtl").write_text("newmtl escaneo\nKd 1 1 1\nmap_Kd textura.png\n")
    grasp = ref["punto_de_sujecion"]
    grasp["centro"] = [grasp["centro"][0], grasp["centro"][1], round(grasp["centro"][2] - baja, 5)]
    TA = TA.copy()
    TA[2, 3] -= baja
    json.dump({"T_herramienta_tableroA": TA.tolist(), **{k: v.tolist() for k, v in marcos.items() if k != "T_herramienta_tableroA"}}, open(a.out / "marcos.json", "w"), indent=1)
    for f in a.marco_de.glob("color_*.npy"):
        (a.out / f.name).write_bytes(f.read_bytes())
    col_m = mm.simplify_quadric_decimation(4000)
    com, metodo = (ref["fisica"]["centro_de_masa_m"], ref["fisica"]["metodo_centro"]) if hasattr(P, "FISICA_DE") else centro_de_masa(mm)
    masa = ref["fisica"]["masa_kg"]
    escribir_usd(a.out, V2, F2, UV, Nc, np.asarray(col_m.vertices), np.asarray(col_m.triangles), grasp, masa, com, a.herramienta.name, orm=True)
    rep = {k: ref[k] for k in ("pasadas", "rutas_pasadas", "solo_forma", "calibre_mm") if k in ref}
    rep |= {"piezas": dict(zip(nombres, clase)), "marco": f"el de {a.marco_de}", "bajado_z_mm": round(1000 * baja, 3), "cotas_mm": cotas(V), "punto_de_sujecion": grasp,
            "textura": {"px": a.textura, "caras": len(F2), "texeles_con_foto": round(float((peso > 0).mean()), 3), "materiales": sorted(set(clase))},
            "fisica": {"masa_kg": masa, "centro_de_masa_m": com, "metodo_centro": metodo, "colision": ""}, "minutos": round((time.time() - t0) / 60, 2)}
    (a.out / "refinado.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    if mitad:
        np.save(a.out / "mitades.npy", np.array([1 if n in P.MITAD_A else {"resorte": 2, "correa": 3}.get(n, 0) for n in nombres], np.int8)[pid])
        import subprocess
        subprocess.run([sys.executable, "-W", "ignore", "-B", str(HERE / "articular_tijera.py"), str(a.out), str(a.herramienta / "piezas")], check=True)
    elif hasattr(P, "FISICA_DE"):
        from pxr import Sdf, Usd
        vieja, st = Sdf.Layer.FindOrOpen(str(a.herramienta / P.FISICA_DE / "modelo.usda")), Usd.Stage.Open(str(a.out / "modelo.usda"))
        st.RemovePrim(f"/{a.herramienta.name}/colision")
        assert Sdf.CopySpec(vieja, f"/{a.herramienta.name}/colision", st.GetRootLayer(), f"/{a.herramienta.name}/colision")
        st.GetRootLayer().Save()
        rep["fisica"] = ref["fisica"]
        (a.out / "refinado.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        import shutil
        shutil.copy(a.herramienta / P.FISICA_DE / "malla.ply", a.out / "malla_choque.ply")
    else:
        from colision import rehacer
        rehacer(a.out)
    print("ARMADO " + json.dumps({k: rep[k] for k in ("cotas_mm", "bajado_z_mm", "textura", "minutos")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
