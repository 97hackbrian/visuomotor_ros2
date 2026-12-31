#!/usr/bin/env python3
"""Refinado de un escaneo real (escritorio, imagen visuomotor_scan:v2): de las pasadas de ``tools/scan/capture`` a la malla con
textura y al USD de la herramienta en metros.

    python3 tools/scan/refine/refine.py datasets/scans/rociador --out datasets/scans/rociador/refinado
    # elegir pasadas (por defecto, todas las carpetas con frames.json); las de solo forma (talco) no dan color:
    python3 tools/scan/refine/refine.py datasets/scans/hoz --pasadas <p1> <p2> <p3> --solo-forma <p3> --espesor-pieza-mm 3.4 --out ...
    # sintético: además mide contra la malla exacta (marco del tablero de la primera pasada)
    python3 tools/scan/refine/refine.py <dir> --out <o> --gt <captura_isaac_cara_a>

    # con la forma ya hecha por caras.py (tijeras: hojas finas) o casco.py (recolector: jaula), solo el marco, la textura y el USD:
    python3 tools/scan/refine/refine.py datasets/scans/tijera_poda --malla datasets/scans/tijera_poda/malla_caras.ply --out ...

Pasos:
1. Une las pasadas con la pieza de dos lados (``join_faces``): todas al marco del tablero de la primera.
2. En cada toma deja solo la profundidad que sobresale del tablero (> 1,5 mm), dentro del volumen de trabajo y fuera de la placa
   de la pieza, con la escala de profundidad de su pasada.
3. Funde todo en una TSDF de 0,6 mm (GPU).
4. Talla: quita lo que otras tomas ven como espacio libre (el taco, que cambia de lugar respecto de la herramienta al darla vuelta,
   y restos), la placa de la pieza y las islas sueltas.
5. Marco de la herramienta: z hacia arriba (cara 1), x a lo largo, origen en el centro de la caja con la base en z = 0.
6. Textura (UV de xatlas, 4096 px) proyectando las fotos con prueba de visibilidad; las pasadas de solo forma no aportan color.
7. Escribe ``malla.ply`` (colores por vértice), ``visual.obj`` + ``textura.png``, ``modelo.usda`` (visual, colisión y
   ``punto_de_sujecion``, sin cuerpo rígido: lo que referencia la celda) y ``herramienta.usda`` (modelo + cuerpo rígido, masa medida
   y centro de masa), más ``refinado.json`` con las cotas frente al calibre.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "capture"))
from depth_color import color_mask  # noqa: E402
from join_faces import marker_poses, piece_T  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def K_of(k):
    return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])


# ------------------------------------------------------------------------------------------------------------- pasadas


class Pasada:
    def __init__(self, d: Path, solo_forma: bool):
        self.d, self.solo_forma = d, solo_forma
        self.meta = json.loads((d / "meta.json").read_text())
        ip = d / "intrinsics.json"
        intr = json.loads(ip.read_text()) if ip.exists() else {"color": self.meta["intrinsecos_color"],
                                                                "depth": self.meta["intrinsecos_profundidad"]}
        self.Kc, self.Kd = intr["color"], intr["depth"]
        self.units = float(intr.get("depth_units_m", self.meta.get("unidades_profundidad_m", 0.001)))
        sc = self.meta.get("escala_profundidad", {})
        self.a, self.b = float(sc.get("factor", 1.0)), float(sc.get("desplazamiento_m", 0.0))
        c, self.remap = d / "correccion", None
        self.corregida = (c / "frames.json").exists()            # board_fit.py pass: poses, escala y lente reales
        if self.corregida:
            sc, l = json.loads((c / "informe.json").read_text())["escala_profundidad"], json.loads((c / "lente.json").read_text())
            self.a, self.b = float(sc["factor"]), float(sc["desplazamiento_m"])
            self.remap = cv2.initUndistortRectifyMap(np.array(l["K"]), np.array(l["D"]), None, np.array(l["K_fabrica"]), (l["w"], l["h"]), cv2.CV_32FC1)
        self.T_cd = np.eye(4)                                    # cámara de profundidad -> cámara de color (depth_color.py); la escala se midió junto con esto
        if (c / "extrinseca.json").exists():
            self.T_cd = np.array(json.loads((c / "extrinseca.json").read_text())["T_color_profundidad"])
        self.contorno = None                                     # herramienta de un solo color (contorno.huecos): solo esos píxeles pintan
        self.contorno_pieza = None                               # donde estuvo pegada la pieza de unión, solo pinta el color de la parte a la que iba pegada
        self.frames = json.loads(((c if self.corregida else d) / "frames.json").read_text())
        self.markers = marker_poses(d)
        self.T_A = np.eye(4)                                     # tablero de esta pasada -> tablero de la primera
        self.mapa_color = None                                   # ganancia RGB por píxel (color_cal), None = sin corregir

    def depth(self, i):
        u = cv2.imread(str(self.d / "depth" / f"{i:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * self.units
        z = (u - self.b) / self.a
        z[u <= 0] = 0
        return z

    def color_crudo(self, i):
        """La foto; en una pasada corregida, sin la distorsión del lente y con los intrínsecos de fábrica, que son los de la profundidad alineada."""
        c = cv2.imread(str(self.d / "color" / f"{i:05d}.png"))
        return c if self.remap is None else cv2.remap(c, *self.remap, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def color(self, i):
        """BGR con el tinte de la cámara corregido (papel del tablero = sRGB 207 neutro), si hay corrección."""
        c = self.color_crudo(i)
        if self.mapa_color is None:
            return c
        rgb = c[..., ::-1].astype(np.float32) * (207.0 / np.maximum(self.mapa_color, 1.0))
        return np.clip(rgb[..., ::-1] + 0.5, 0, 255).astype(np.uint8)


    def color_valido(self, i, pieza=False):
        """1 donde la foto puede pintar la herramienta (con ``pieza``, donde estuvo pegada la pieza de unión)."""
        c = self.color_crudo(i)
        if not (self.contorno or pieza):
            return np.ones(c.shape[:2], np.float32)
        paper = np.array(self.meta["camara"].get("papel_bgr", [200] * 3), float)
        return cv2.erode(color_mask(c, paper, self.contorno_pieza if pieza else self.contorno), np.ones((3, 3), np.uint8)).astype(np.float32)


def plate_box(T_board_marker, plate_mm, thick, margin):
    """Caja de la placa en el marco del marcador: |x|,|y| <= lado/2 + margen, z en [-espesor - margen, margen]."""
    h = plate_mm / 2000 + margin
    return np.linalg.inv(T_board_marker), np.array([-h, -h, -thick - margin]), np.array([h, h, margin])


def in_box(P, box):
    Tinv, lo, hi = box
    Q = P @ Tinv[:3, :3].T + Tinv[:3, 3]
    return np.all((Q > lo) & (Q < hi), axis=-1)


# ------------------------------------------------------------------------------------------------------------------ pasos


def unir(pasadas, thick, id_a, log):
    """Lleva cada pasada al tablero de la primera. Si la carpeta trae ``union.json`` (tools/scan/capture/join_silhouettes.py: contorno de la herramienta en las
    fotos), manda eso: la pieza de unión va pegada con masilla y puede ceder al dar vuelta la herramienta."""
    ref = pasadas[0]
    fixed = ref.d.parent / "union.json"
    if fixed.exists():
        u = json.loads(fixed.read_text())
        if all(p.d.name in u["T"] for p in pasadas):
            for p in pasadas:
                p.T_A = np.array(u["T"][p.d.name])
                log[p.d.name] = {"union": u["metodo"], "error_mm": u.get("error_mm")}
            return
    ia = max(ref.markers, key=lambda k: ref.markers[k][1])
    for p in pasadas[1:]:
        if not p.markers or not ref.markers:
            raise SystemExit(f"la pieza no se vio en {p.d.name if not p.markers else ref.d.name}: no se pueden unir")
        ib = max(p.markers, key=lambda k: p.markers[k][1])
        p.T_A = ref.markers[ia][0] @ piece_T(ia, ib, thick, id_a) @ np.linalg.inv(p.markers[ib][0])
        log[p.d.name] = {"marcador": ib, "tomas_con_pieza": p.markers[ib][1], "dispersion_mm": round(p.markers[ib][2], 2)}
    log[ref.d.name] = {"marcador": ia, "tomas_con_pieza": ref.markers[ia][1], "dispersion_mm": round(ref.markers[ia][2], 2),
                       "referencia": True}


def mask_depth(z, K, T_board_cam, roi, z_board_min, boxes):
    h, w = z.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    Pc = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    P = Pc @ T_board_cam[:3, :3].T + T_board_cam[:3, 3]
    ok = (z > 0) & np.all((P > roi[0]) & (P < roi[1]), -1) & (P[..., 2] < -z_board_min)
    for b in boxes:
        ok &= ~in_box(P, b)
    out = z.copy()
    out[~ok] = 0
    return out


def fundir(pasadas, views, a, boxes_by_pass, z_min):
    dev = o3d.core.Device("CUDA:0" if o3d.core.cuda.is_available() else "CPU:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight", "color"), (o3d.core.float32,) * 3, ((1), (1), (3)),
                                        voxel_size=a.voxel, block_resolution=16, block_count=a.block_count, device=dev)
    roi = (np.array(a.roi[:3]), np.array(a.roi[3:]))
    for p, fr in views:
        Kd = K_of(p.Kd)
        T = np.array(fr["T_board_cam"]) @ p.T_cd
        z = mask_depth(p.depth(fr["i"]), Kd, T, roi, z_min, boxes_by_pass[p.d.name])
        c = cv2.cvtColor(cv2.resize(p.color(fr["i"]), (p.Kd["w"], p.Kd["h"]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        if p.solo_forma:
            c[:] = 128
        if (z > 0).any():                                        # la foto, como la vería la cámara de profundidad a la distancia de la herramienta
            h = Kd @ (p.T_cd[:3, :3] + np.outer(p.T_cd[:3, 3], [0, 0, 1]) / float(np.median(z[z > 0]))) @ np.linalg.inv(Kd)
            c = cv2.warpPerspective(c, h, (c.shape[1], c.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        dt = o3d.t.geometry.Image(np.ascontiguousarray(z)).to(dev)
        ct = o3d.t.geometry.Image(np.ascontiguousarray(c.astype(np.float32) / 255)).to(dev)
        Kt = o3d.core.Tensor(Kd, o3d.core.float64)
        ext = o3d.core.Tensor(np.linalg.inv(p.T_A @ T), o3d.core.float64)
        blk = vbg.compute_unique_block_coordinates(dt, Kt, ext, 1.0, 0.8, 4.0)
        vbg.integrate(blk, dt, ct, Kt, Kt, ext, 1.0, 0.8, 4.0)
    mesh = vbg.extract_triangle_mesh(a.peso_min).to_legacy()
    del vbg
    if o3d.core.cuda.is_available():
        o3d.core.cuda.release_cache()                            # Open3D se guarda la memoria de la GPU y la textura (PyTorch) no entraba en 8 GB
    return mesh


def tallar(mesh, pasadas, views, a):
    """Votos de espacio libre: un vértice que muchas tomas ven ATRÁS (profundidad medida mucho mayor) no es de la herramienta. Se compara con la profundidad más
    chica a ``--borde-talla-px`` píxeles a la redonda: la cámara real corre los bordes 1–2 píxeles y, sin eso, las tomas de arriba borraban los costados."""
    V = torch.tensor(np.asarray(mesh.vertices), dtype=torch.float32, device=DEV)
    free = torch.zeros(len(V), device=DEV)
    seen = torch.zeros(len(V), device=DEV)
    for p, fr in views[:: max(1, len(views) // a.vistas_talla)]:
        T = torch.tensor(np.linalg.inv(p.T_A @ np.array(fr["T_board_cam"]) @ p.T_cd), dtype=torch.float32, device=DEV)
        Pc = V @ T[:3, :3].T + T[:3, 3]
        K = p.Kd
        z = Pc[:, 2]
        u = torch.round(Pc[:, 0] / z * K["fx"] + K["cx"]).long()
        v = torch.round(Pc[:, 1] / z * K["fy"] + K["cy"]).long()
        ok = (z > 0.05) & (u >= 0) & (u < K["w"]) & (v >= 0) & (v < K["h"])
        d = torch.tensor(p.depth(fr["i"]), device=DEV)
        if a.borde_talla_px:                                        # un hueco cerca (0) tampoco vota
            d = -torch.nn.functional.max_pool2d(-d[None, None], 2 * a.borde_talla_px + 1, 1, a.borde_talla_px)[0, 0]
        dm = torch.zeros_like(z)
        dm[ok] = d[v[ok], u[ok]]
        ok &= dm > 0
        tol = a.tol_talla_mm / 1000 + 0.01 * z
        free += (ok & (dm > z + tol)).float()
        seen += (ok & ((dm - z).abs() <= tol)).float()
    bad = (free >= a.votos_libres) & (free > a.razon_libre * (free + seen))
    return bad.cpu().numpy(), free.cpu().numpy(), seen.cpu().numpy()


def limpiar(mesh, remove_v, min_area_frac=0.05):
    mesh.remove_vertices_by_mask(remove_v)
    tri, cnt, area = mesh.cluster_connected_triangles()
    tri, area = np.asarray(tri), np.asarray(area)
    if len(area):
        mesh.remove_triangles_by_mask(~(area >= min_area_frac * area.max())[tri])
    mesh.remove_unreferenced_vertices()
    return mesh


def marco_herramienta(P, up_hint, max_desvio_deg=25.0):
    """T_tool_A: z = eje de menor varianza (hacia ``up_hint``), x = de mayor; origen en el centro de la caja, base en z = 0.

    Si el eje de menor varianza se aparta más de ``max_desvio_deg`` de la vertical de la primera cara, la herramienta estaba PARADA
    (el rociador): z es esa vertical, y x el eje de mayor varianza de los puntos proyectados en el plano horizontal. Lo mismo si los dos
    ejes menores tienen varianzas parecidas (sección casi cuadrada o redonda). Devuelve también qué caso se usó."""
    c = P.mean(0)
    w, U = np.linalg.eigh(np.cov((P - c).T))
    up = up_hint / np.linalg.norm(up_hint)
    parada = abs(U[:, 0] @ up) < math.cos(math.radians(max_desvio_deg))
    seccion_pareja = w[1] < 1.5 * w[0]                             # dos ejes menores parecidos (el recolector, 12 x 12 cm): el de menor
    if parada or seccion_pareja:                                   # varianza queda girado al azar alrededor del largo; vale la vertical
        z = up
        Q = (P - c) - np.outer((P - c) @ z, z)
        w2, U2 = np.linalg.eigh(np.cov(Q.T))
        x = U2[:, 2] - (U2[:, 2] @ z) * z
    else:
        z = U[:, 0] * np.sign(U[:, 0] @ up)
        x = U[:, 2] - (U[:, 2] @ z) * z
    x /= np.linalg.norm(x)
    q = (P - c) @ x
    if np.mean(q ** 3) < 0:                                      # signo de x estable: hacia la cola más larga
        x = -x
    y = np.cross(z, x)
    R = np.stack([x, y, z])                                      # filas: ejes de la herramienta en A
    Q = (P - c) @ R.T
    lo, hi = Q.min(0), Q.max(0)
    o = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ c - o
    return T, ("parada: z = vertical de la primera cara" if parada else
               "sección pareja: z = vertical de la primera cara" if seccion_pareja else "acostada: z = eje de menor varianza")


def _orejas(P2):
    """Triangula un polígono simple (n x 2, sin repetir el primero) cortando orejas. Índices en P2."""
    idx = list(range(len(P2)))
    if np.sum(P2[:, 0] * np.roll(P2[:, 1], -1) - np.roll(P2[:, 0], -1) * P2[:, 1]) < 0:
        idx.reverse()                                            # antihorario
    tris, guard = [], 0
    while len(idx) > 3 and guard < 4 * len(P2) ** 2:
        n, hecho = len(idx), False
        Q = P2[idx]
        for k in range(n):
            guard += 1
            a, b, c = Q[k - 1], Q[k], Q[(k + 1) % n]
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) <= 1e-14:
                continue                                         # vértice reflejo (o degenerado)
            R = np.delete(Q, [(k - 1) % n, k, (k + 1) % n], 0)
            d1 = (b[0] - a[0]) * (R[:, 1] - a[1]) - (b[1] - a[1]) * (R[:, 0] - a[0])
            d2 = (c[0] - b[0]) * (R[:, 1] - b[1]) - (c[1] - b[1]) * (R[:, 0] - b[0])
            d3 = (a[0] - c[0]) * (R[:, 1] - c[1]) - (a[1] - c[1]) * (R[:, 0] - c[0])
            if np.any((d1 >= 0) & (d2 >= 0) & (d3 >= 0)):
                continue                                         # otro vértice adentro: no es oreja
            tris.append([idx[k - 1], idx[k], idx[(k + 1) % n]])
            del idx[k]
            hecho = True
            break
        if not hecho:                                            # polígono que se cruza: se cierra en abanico lo que queda
            for k in range(1, len(idx) - 1):
                tris.append([idx[0], idx[k], idx[k + 1]])
            return tris
    if len(idx) == 3:
        tris.append(idx)
    return tris


def cerrar_base(mesh, z_borde=0.006, paso=0.002, z_piso=0.0):
    """Cierra la base con un plano en ``z_piso`` (marco de la herramienta): cada borde abierto que está entero por debajo de
    ``z_borde`` baja en vertical hasta ese plano y se tapa. Para una sola cara, apoyada en el tablero: la base no se ve nunca."""
    V, F = np.asarray(mesh.vertices).copy(), np.asarray(mesh.triangles)
    H = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]          # medias aristas dirigidas; de borde = sin la opuesta
    clave = H[:, 0].astype(np.int64) * len(V) + H[:, 1]
    opuesta = H[:, 1].astype(np.int64) * len(V) + H[:, 0]
    B = H[~np.isin(clave, opuesta)]
    sale = {}
    for a_, b_ in B:
        sale.setdefault(int(a_), []).append(int(b_))
    lazos = []
    for v0 in list(sale):
        while sale.get(v0):
            lazo, v = [v0], sale[v0].pop()
            while v != v0 and sale.get(v) and len(lazo) < len(B) + 1:
                lazo.append(v)
                v = sale[v].pop()
            if v == v0 and len(lazo) >= 8 and V[lazo, 2].max() < z_piso + z_borde:
                lazos.append(lazo)                               # mismo sentido que el borde: la pared nueva queda bien orientada
    nuevos_V, nuevos_F, n0, info, cerrados = [], [], len(V), [], []
    for lazo in lazos:
        L = np.array(lazo)
        largo = np.linalg.norm(np.diff(V[np.r_[L, L[:1]], :2], axis=0), axis=1)
        if largo.sum() < 0.03:                                   # agujeritos: no son la base
            continue
        piso = V[L].copy()
        piso[:, 2] = z_piso
        base_i = n0 + sum(len(x) for x in nuevos_V)
        nuevos_V.append(piso)
        cerrados.append(L)
        n = len(L)
        for k in range(n):                                       # pared vertical del borde al piso
            a, b = L[k], L[(k + 1) % n]
            nuevos_F += [[a, base_i + (k + 1) % n, b], [a, base_i + k, base_i + (k + 1) % n]]
        sel = np.unique(np.r_[0, np.searchsorted(np.cumsum(largo), np.arange(paso, largo.sum(), paso)), n - 1])
        sel = sel[sel < n]
        tapa = _orejas(piso[sel, :2])
        nuevos_F += [[base_i + sel[t[0]], base_i + sel[t[2]], base_i + sel[t[1]]] for t in tapa]   # normal hacia abajo
        info.append({"vertices_borde": n, "perimetro_mm": round(1000 * largo.sum(), 1), "z_borde_max_mm": round(1000 * V[L, 2].max(), 2)})
    if nuevos_V:
        V2 = np.vstack([V] + nuevos_V)
        F2 = np.vstack([F, np.array(nuevos_F)])
        C = np.asarray(mesh.vertex_colors).copy() if mesh.has_vertex_colors() else None   # reasignar los vértices borra los colores
        mesh.vertices = o3d.utility.Vector3dVector(V2)
        mesh.triangles = o3d.utility.Vector3iVector(F2.astype(np.int32))
        if C is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(np.vstack([C] + [C[L] for L in cerrados]))
        mesh.compute_vertex_normals()
    return info


def cotas(P):
    lo, hi = np.percentile(P, 0.05, 0), np.percentile(P, 99.95, 0)
    return dict(zip(("largo", "ancho", "espesor"), np.round(1000 * (hi - lo), 2).tolist()))


def centro_de_masa(mesh, pitch=0.001):
    import trimesh
    tm = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), process=True)
    if tm.is_watertight:
        return tm.center_mass.tolist(), "malla cerrada"
    try:
        vx = tm.voxelized(pitch).fill()
        if vx.filled_count > 0:
            return vx.points.mean(0).tolist(), f"vóxeles rellenos de {pitch * 1000:.0f} mm (malla abierta)"
    except Exception:
        pass
    return tm.convex_hull.center_mass.tolist(), "envolvente convexa (malla abierta)"


# ---------------------------------------------------------------------------------------------------------------- textura


def textura(mesh, views, T_tool_A, size, max_views, detalle_m=0.002, cajas=(), juntas=()):
    """UV y textura. El color parejo es el promedio de las fotos (sin costuras ni brillos de una sola); el detalle más fino que ``detalle_m`` sale de una foto por zona.
    ``cajas``: [(pasada, mínimo, máximo)]: dentro de esa caja (m) solo pintan las fotos de esa pasada; para una parte que se movió entre las dos caras.
    ``juntas``: [(mínimo, máximo)]: el detalle de toda esa caja sale de la misma foto (una pantalla de vidrio refleja distinto en cada una)."""
    import xatlas
    V = np.asarray(mesh.vertices).astype(np.float32)
    F = np.asarray(mesh.triangles).astype(np.uint32)
    atlas = xatlas.Atlas()
    atlas.add_mesh(V * 1000, F)                                  # en mm: xatlas descarta triángulos de área < 1e-7, y en metros eran la mitad de la malla
    po = xatlas.PackOptions()
    po.resolution, po.padding, po.bilinear = size, 4, True        # islas separadas 4 texeles: sin sangrado al filtrar
    atlas.generate(pack_options=po)
    vmap, F2, UV = atlas[0]
    V2 = V[vmap]
    # rasterizar el atlas en la GPU: cada texel cuyo centro cae en un triángulo (con un margen de medio texel, sin grietas)
    uvp = UV.astype(np.float64) * size - 0.5                      # centro del texel (x, y) en píxeles, y hacia arriba
    tri = torch.tensor(uvp[F2.astype(np.int64)], dtype=torch.float64, device=DEV)      # (T, 3, 2)
    mn = torch.floor(tri.min(1).values).long()
    ext = (torch.ceil(tri.max(1).values).long() - mn + 1).clamp(min=1)
    tid_img = torch.zeros(size * size, dtype=torch.long, device=DEV)
    area = 0.5 * ((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
                  - (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1])).abs()
    order = torch.nonzero(area > 0.05).ravel()                   # las astillas sin área en UV no pintan texeles
    order = order[torch.argsort(ext[order].max(1).values)]
    lado = ext[order].max(1).values.cpu().numpy().astype(np.int64)          # ordenado de menor a mayor
    tope = 20_000_000 if DEV == "cpu" or torch.cuda.mem_get_info()[0] > 10e9 else 4_000_000             # portátil de 8 GB con el escaneo abierto
    trozos, i0 = [], 0                                           # trozos de a lo más ~2e7 texeles candidatos (cabe en la GPU
    while i0 < len(order):                                       # también con triángulos grandes en UV; antes: 20000 fijos)
        n = int(np.searchsorted(np.arange(1, len(order) - i0 + 1) * lado[i0:] ** 2, tope, side="right"))
        n = max(1, min(n, 20000))
        trozos.append(order[i0:i0 + n])
        i0 += n
    for ch in trozos:
        G = int(ext[ch].max())
        gy, gx = torch.meshgrid(torch.arange(G, device=DEV), torch.arange(G, device=DEV), indexing="ij")
        px_ = mn[ch, 0, None, None] + gx                         # (c, G, G)
        py_ = mn[ch, 1, None, None] + gy
        a_, b_, c_ = tri[ch, 0], tri[ch, 1], tri[ch, 2]
        v0, v1 = b_ - a_, c_ - a_
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = torch.where(den.abs() < 1e-12, torch.full_like(den, 1e-12), den)
        qx, qy = px_ - a_[:, 0, None, None], py_ - a_[:, 1, None, None]
        l1 = (qx * v1[:, 1, None, None] - v1[:, 0, None, None] * qy) / den[:, None, None]
        l2 = (v0[:, 0, None, None] * qy - qx * v0[:, 1, None, None]) / den[:, None, None]
        el = 0.5 / (torch.linalg.norm(torch.stack([v0, v1], 1), dim=-1).max(1).values + 1e-9)   # ~medio texel
        e = el[:, None, None]
        ins = (l1 >= -e) & (l2 >= -e) & (l1 + l2 <= 1 + 2 * e) & (px_ >= 0) & (px_ < size) & (py_ >= 0) & (py_ < size)
        tids = (ch[:, None, None] + 1).expand_as(px_)
        tid_img[(py_ * size + px_)[ins]] = tids[ins]
    small = torch.nonzero(area <= 0.05).ravel()                  # astillas: al menos los texeles de sus vértices y su centro
    if len(small):
        pts = torch.cat([tri[small], tri[small].mean(1, keepdim=True)], 1)              # (s, 4, 2)
        q = torch.round(pts).long().clamp(0, size - 1)
        idx = (q[..., 1] * size + q[..., 0]).ravel()
        val = (small[:, None] + 1).expand(-1, 4).ravel()
        free_ = tid_img[idx] == 0
        tid_img[idx[free_]] = val[free_]
    tid_img = tid_img.cpu().numpy()
    k = np.nonzero(tid_img)[0]
    tyu, tx = k // size, k % size                                # tyu: fila con y hacia arriba
    ty = size - 1 - tyu                                          # fila de la imagen
    t = tid_img[k] - 1
    a_, b_, c_ = (uvp[F2[t, j]] for j in range(3))
    p = np.stack([tx, tyu], -1).astype(np.float64)
    v0, v1, v2 = b_ - a_, c_ - a_, p - a_
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den[np.abs(den) < 1e-12] = 1e-12
    l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    l1, l2 = np.clip(l1, 0, 1), np.clip(l2, 0, 1)
    s = np.maximum(l1 + l2, 1.0)
    l1, l2 = l1 / s, l2 / s
    X = (1 - l1 - l2)[:, None] * V2[F2[t, 0]] + l1[:, None] * V2[F2[t, 1]] + l2[:, None] * V2[F2[t, 2]]
    n = np.cross(V2[F2[t, 1]] - V2[F2[t, 0]], V2[F2[t, 2]] - V2[F2[t, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # proyectar las fotos (marco de la herramienta -> A -> cámara), con visibilidad por trazado de rayos sobre la malla
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    Xg = torch.tensor(X, dtype=torch.float32, device=DEV)
    Ng = torch.tensor(n, dtype=torch.float32, device=DEV)
    cvw = [(p, fr) for p, fr in views if not p.solo_forma]
    zona = np.zeros(len(X), bool)                                 # a menos de 14 mm de la placa de la pieza de unión: ahí hay cinta, masilla o su marca
    for p in {id(p): p for p, _ in cvw}.values():
        for T, _, _ in p.markers.values() if p.contorno_pieza else ():
            zona |= in_box(X, plate_box(T_tool_A @ p.T_A @ T, 47.0, 0.004, 0.014))
    zona_t = torch.tensor(zona, device=DEV)
    solo_en = [(nombre, torch.tensor(((X > lo) & (X < hi)).all(1), device=DEV)) for nombre, lo, hi in cajas]

    def preparar(q):
        """Lo que se calcula en el procesador para una foto: qué toca cada píxel, el color parejo (sin detalle), el detalle fino y qué tan nítida es."""
        p, fr = q
        T_cam_tool = np.linalg.inv(T_tool_A @ p.T_A @ np.array(fr["T_board_cam"]))
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K_of(p.Kd)), o3d.core.Tensor(T_cam_tool), p.Kd["w"], p.Kd["h"])
        th = scene.cast_rays(rays)["t_hit"].numpy()
        r = rays.numpy()
        toca = np.isfinite(th)
        hit = r[..., :3] + np.where(toca, th, 0)[..., None] * r[..., 3:]                          # punto tocado (marco de la herramienta)
        zc = hit @ T_cam_tool[2, :3] + T_cam_tool[2, 3]             # su profundidad en la cámara
        zf = np.where(toca, zc, 10.0).astype(np.float32)
        k5 = np.ones((5, 5), np.uint8)                            # bordes de la silueta y saltos de profundidad: fuera
        edge = (cv2.dilate(zf, k5) - cv2.erode(zf, k5)) > 0.002   # (una pose 0,3 mm corrida toma ahí el fondo)
        Kc, valido = p.Kc, p.color_valido(fr["i"])
        rgb = cv2.cvtColor(p.color(fr["i"]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        m = cv2.resize((toca & ~edge).astype(np.float32), (Kc["w"], Kc["h"]), interpolation=cv2.INTER_NEAREST) * valido
        lado = max(3, int(6 * detalle_m * Kc["fx"] / float(np.median(zc[toca])))) if toca.any() else 3                      # tres cajas de medio lado hacen una gaussiana de ese ancho
        peso, parejo = m, rgb * m[..., None]
        for _ in range(3):                                        # tres promedios en caja: casi una gaussiana, y mucho más rápido
            peso, parejo = cv2.blur(peso, (lado // 2 | 1,) * 2), cv2.blur(parejo, (lado // 2 | 1,) * 2)
        parejo = np.where(peso[..., None] > 0.02, parejo / np.maximum(peso, 1e-3)[..., None], rgb)                          # solo con píxeles de la herramienta: el fondo no se cuela
        gris = cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_32F)[cv2.erode(m, np.ones((7, 7), np.uint8)) > 0]
        v2 = p.color_valido(fr["i"], pieza=True) if zona.any() else np.ones(rgb.shape[:2], np.float32)
        return p, T_cam_tool, np.where(toca & ~edge, zc, np.inf).astype(np.float32), np.dstack([parejo, rgb - parejo, valido, v2]), float(gris.std()) if gris.size > 500 else 0.0

    def alinear(foto, u, v, ref):
        """Cuánto está corrida la foto respecto de ``ref`` (el color de cada texel, promedio de todas): flujo óptico suave, solo donde hay dibujo. Sin esto, una letra salía repetida."""
        h, w = foto.shape[:2]
        i = torch.round(v).long().clamp(0, h - 1) * w + torch.round(u).long().clamp(0, w - 1)
        suma, n_ = torch.zeros(h * w, device=DEV).index_add_(0, i, ref.mean(1)), torch.zeros(h * w, device=DEV).index_add_(0, i, torch.ones(len(i), device=DEV))
        a = (suma / n_.clamp(min=1)).reshape(h, w).cpu().numpy()
        m = cv2.erode(cv2.morphologyEx((n_ > 0).reshape(h, w).cpu().numpy().astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), np.ones((5, 5), np.uint8)).astype(np.float32)
        def dibujo(x):                                            # sin el nivel ni la luz de cada foto
            base = cv2.GaussianBlur(x * m, (0, 0), 12) / np.maximum(cv2.GaussianBlur(m, (0, 0), 12), 1e-3)
            return (x - base) * m
        a, b = dibujo(a), dibujo(foto.mean(-1))
        k = 40.0 / max(float(np.std(a[m > 0])), 1e-3) if m.any() else 0.0
        a8, b8 = [np.clip(128 + x * k, 0, 255).astype(np.uint8) for x in (a, b)]
        flujo = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a8, b8, None)
        g = lambda x: cv2.Sobel(x, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(x, cv2.CV_32F, 0, 1) ** 2  # noqa: E731
        e = np.minimum(cv2.GaussianBlur(g(a8), (0, 0), 4), cv2.GaussianBlur(g(b8), (0, 0), 4))
        q = (e / (e + 400.0) * m * (np.abs(flujo).max(-1) < 16)).astype(np.float32)
        den = cv2.GaussianBlur(q, (0, 0), 20)
        f = cv2.GaussianBlur(flujo * q[..., None], (0, 0), 20) / (den + 0.03)[..., None]
        grid = torch.stack([u / (w - 1) * 2 - 1, v / (h - 1) * 2 - 1], -1)[None, None]
        return torch.nn.functional.grid_sample(torch.tensor(f, device=DEV).permute(2, 0, 1)[None], grid, align_corners=True)[0, :, 0].T, float(np.percentile(np.abs(f).max(-1)[q > 0.3], 90)) if (q > 0.3).any() else 0.0

    def mirar(p, T_cam_tool, zbuf, img, nitida, ref=None):
        """Esa foto vista desde cada texel: cuáles la ven bien, con qué coseno y a qué distancia, y los dos colores. Con ``ref``, antes se alinea con ese color."""
        zbuf, T = torch.tensor(zbuf, device=DEV), torch.tensor(T_cam_tool, dtype=torch.float32, device=DEV)
        Pc = Xg @ T[:3, :3].T + T[:3, 3]
        z = Pc[:, 2]
        Kc = p.Kc
        uc, vc = Pc[:, 0] / z * Kc["fx"] + Kc["cx"], Pc[:, 1] / z * Kc["fy"] + Kc["cy"]
        sx, sy = p.Kd["w"] / Kc["w"], p.Kd["h"] / Kc["h"]
        ud, vd = torch.round((uc + 0.5) * sx - 0.5).long(), torch.round((vc + 0.5) * sy - 0.5).long()
        ok = (z > 0.05) & (ud >= 0) & (ud < p.Kd["w"]) & (vd >= 0) & (vd < p.Kd["h"])
        zb = torch.full_like(z, float("inf"))
        zb[ok] = zbuf[vd[ok], ud[ok]]
        ok &= (z - zb).abs() < 0.0015
        view = -Pc / Pc.norm(dim=1, keepdim=True)
        cosang = ((Ng @ T[:3, :3].T) * view).sum(1).abs()
        ok &= cosang > 0.3
        if ref is not None and ok.any():
            corre, cuanto = alinear(img[..., :3] + img[..., 3:6], uc[ok], vc[ok], ref[ok])
            uc, vc = uc.clone(), vc.clone()
            uc[ok] += corre[:, 0]
            vc[ok] += corre[:, 1]
            corridas.append(cuanto)
        img = torch.tensor(img, device=DEV).permute(2, 0, 1)[None]
        grid = torch.stack([uc / (Kc["w"] - 1) * 2 - 1, vc / (Kc["h"] - 1) * 2 - 1], -1)[None, None]
        col = torch.nn.functional.grid_sample(img, grid, align_corners=True)[0, :, 0].T
        ok &= (col[:, 6] > 0.99) & (~zona_t | (col[:, 7] > 0.99))
        for nombre, dentro in solo_en:
            if p.d.name != nombre:
                ok &= ~dentro
        return ok, cosang, z, col[:, :3], col[:, 3:6], nitida

    def fotos(lista, n=6, ref=None):
        """Las prepara en paralelo, sin tener más de ``n`` en memoria."""
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(n) as ex:
            cola, it = deque(), iter(lista)
            for q in it:
                cola.append(ex.submit(preparar, q))
                if len(cola) >= n:
                    yield mirar(*cola.popleft().result(), ref)
            while cola:
                yield mirar(*cola.popleft().result(), ref)

    # 1. La base: promedio de todas las fotos, sin el detalle más fino que ``detalle_m`` (promediarlo lo borronea: cada foto cae corrida uno o dos píxeles).
    # De paso, cuánto vale cada foto en cada zona de 8 mm
    elegidas = cvw[:: max(1, len(cvw) // max_views)]
    llave = np.concatenate([np.floor(X / 0.008), np.round(n)], 1).astype(np.int64)
    _, zonas = np.unique(llave @ np.array([1, 4096, 4096 ** 2, 4096 ** 3, 4 * 4096 ** 3, 16 * 4096 ** 3]), return_inverse=True)
    nz = int(zonas.max()) + 1
    zt = torch.tensor(zonas, device=DEV)
    cuenta = torch.bincount(zt, minlength=nz).clamp(min=1)
    acc, todo, wsum, corridas = torch.zeros(len(X), 3, device=DEV), torch.zeros(len(X), 3, device=DEV), torch.zeros(len(X), device=DEV), []
    vale, nitidez = np.zeros((len(elegidas), nz), np.float32), np.zeros(len(elegidas))
    for q, (ok, cosang, z, parejo, detalle, nitidez[q]) in enumerate(fotos(elegidas)):
        w = torch.where(ok, cosang ** 4 / z ** 2, torch.zeros_like(z))
        acc += w[:, None] * parejo
        todo += w[:, None] * (parejo + detalle)
        wsum += w
        vale[q] = (torch.bincount(zt, weights=torch.where(ok, cosang ** 2 / z ** 2, torch.zeros_like(z)).double(), minlength=nz) / cuenta).cpu().numpy()
    # 2. El detalle: una sola foto por zona, la más nítida, de cerca y de frente. Pocas fotos y zonas vecinas con la misma, para que una letra no quede cortada entre dos
    vale *= (np.clip(nitidez / max(np.median(nitidez), 1e-9), 0.5, 2.0) ** 2)[:, None]
    centro = np.stack([np.bincount(zonas, X[:, a], nz) for a in range(3)] + [0.02 * np.bincount(zonas, n[:, a], nz) for a in range(3)], 1) / cuenta.cpu().numpy()[:, None]
    from scipy.spatial import cKDTree
    d, vec = cKDTree(centro).query(centro, k=min(120, nz), workers=-1)
    g = np.exp(-0.5 * (d / 0.022) ** 2)
    liso = np.einsum("vzk,zk->vz", vale[:, vec], g / g.sum(1, keepdims=True))
    for lo, hi in juntas:
        k = ((centro[:, :3] > lo) & (centro[:, :3] < hi)).all(1)
        if k.any():
            liso[:, k] = (liso[:, k] * cuenta.cpu().numpy()[k]).sum(1, keepdims=True) / cuenta.cpu().numpy()[k].sum()
    tam, quedan, mejor = cuenta.cpu().numpy(), [], np.zeros(nz)
    for _ in range(min(28, len(elegidas))):                        # las que más suman, de a una
        gana = (np.maximum(liso - mejor, 0) * tam).sum(1)
        if quedan and gana.max() < 0.002 * (mejor * tam).sum():
            break
        quedan.append(int(gana.argmax()))
        mejor = np.maximum(mejor, liso[quedan[-1]])
    dueña = torch.tensor(np.array(quedan)[liso[quedan].argmax(0)], device=DEV)[zt]
    fino, puntaje = torch.zeros(len(X), 3, device=DEV), torch.zeros(len(X), device=DEV)
    for q, (ok, cosang, z, _, detalle, _) in zip(quedan, fotos([elegidas[q] for q in quedan], ref=todo / wsum.clamp(min=1e-9)[:, None])):
        w = torch.where(ok, cosang ** 2 / z ** 2 * (1.0 + 99.0 * (dueña == q)), torch.zeros_like(z))
        va = w > puntaje
        fino[va], puntaje[va] = detalle[va], w[va]
    acc += fino * wsum[:, None]
    print(f"[refinado] detalle fino de {len(quedan)} fotos de {len(elegidas)}; alineadas {np.median(corridas):.1f} px (la que más, {max(corridas):.1f})", flush=True)
    tex = np.zeros((size, size, 3), np.float32)
    have = (wsum > 0).cpu().numpy()
    tex[ty[have], tx[have]] = (acc[wsum > 0] / wsum[wsum > 0, None]).cpu().numpy()
    filled = np.zeros((size, size), np.float32)
    filled[ty[have], tx[have]] = 1
    for _ in range(12):            # texeles sin foto buena y margen de las islas: promedio de los vecinos pintados
        num = cv2.boxFilter(tex * filled[..., None], -1, (3, 3), normalize=False)
        den = cv2.boxFilter(filled, -1, (3, 3), normalize=False)
        grow = (den > 0) & (filled == 0)
        tex[grow] = num[grow] / den[grow, None]
        filled[grow] = 1
    left = filled[ty, tx] == 0                                     # lo que quede lejos de todo: color de la TSDF o, sin él, el del punto pintado más cercano
    if left.any() and mesh.has_vertex_colors():
        Cv = np.asarray(mesh.vertex_colors)[vmap]
        bc = np.stack([1 - l1 - l2, l1, l2], 1)[left]
        tex[ty[left], tx[left]] = (bc[:, :, None] * Cv[F2[t[left]]]).sum(1)
    elif left.any() and have.any():
        from scipy.spatial import cKDTree
        src = np.nonzero(have)[0][:: max(1, int(have.sum()) // 400000)]
        near = src[cKDTree(X[src]).query(X[left], workers=6)[1]]
        tex[ty[left], tx[left]] = tex[ty[near], tx[near]]
    # todo lo demás, con el color pintado más cercano: visto de lejos, el simulador promedia texeles vecinos y el fondo negro dejaba líneas oscuras entre parches
    filled[ty, tx] = 1
    lab = cv2.distanceTransformWithLabels((filled == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    fuente = np.zeros((lab.max() + 1, 3), np.float32)
    fuente[lab[filled > 0]] = tex[filled > 0]
    tex = np.where(filled[..., None] > 0, tex, fuente[lab])
    tex8 = (np.clip(tex, 0, 1) * 255).astype(np.uint8)
    have = (wsum > 0).cpu().numpy()
    cobertura = float(have.mean())
    return V2, F2, UV, tex8, cobertura


# ---------------------------------------------------------------------------------------------------------------- salida


def escribir_usd(out, Vv, Fv, UV, Nv, Vc, Fc, grasp, masa_kg, com, nombre):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    st = Usd.Stage.CreateNew(str(out / "modelo.usda"))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, f"/{nombre}")
    st.SetDefaultPrim(root.GetPrim())
    m = UsdGeom.Mesh.Define(st, f"/{nombre}/visual")
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Vv.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(Fv), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(Fv.astype(np.int32).ravel()))
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(Nv.astype(np.float32)))
    m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec2fArray.FromNumpy(UV.astype(np.float32)))
    mat = UsdShade.Material.Define(st, f"/{nombre}/materiales/escaneo")
    sh = UsdShade.Shader.Define(st, f"/{nombre}/materiales/escaneo/superficie")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.2)       # F0 0,8 % (1,5 daría 4 %): la foto ya trae el reflejo
    tx = UsdShade.Shader.Define(st, f"/{nombre}/materiales/escaneo/textura")
    tx.CreateIdAttr("UsdUVTexture")
    tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./textura.png")
    tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    rd = UsdShade.Shader.Define(st, f"/{nombre}/materiales/escaneo/uv")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
    tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    c = UsdGeom.Mesh.Define(st, f"/{nombre}/colision")
    c.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(Vc.astype(np.float32)))
    c.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(Fc), 3, np.int32)))
    c.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(Fc.astype(np.int32).ravel()))
    c.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(c.GetPrim()).CreateApproximationAttr("convexDecomposition")
    if grasp is not None:
        g = UsdGeom.Xform.Define(st, f"/{nombre}/punto_de_sujecion")
        g.AddTranslateOp().Set(Gf.Vec3d(*map(float, grasp["centro"])))
        q = grasp["quat_wxyz"]
        g.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        g.GetPrim().SetCustomDataByKey("ancho_m", float(grasp["ancho_m"]))
        g.GetPrim().SetCustomDataByKey("ejes", "x = cierre de los dedos, y = eje de la parte que se toma, z = hacia donde se retira la garra")
    st.GetRootLayer().Save()
    # herramienta.usda: el modelo como cuerpo rígido con la masa medida
    s2 = Usd.Stage.CreateNew(str(out / "herramienta.usda"))
    UsdGeom.SetStageMetersPerUnit(s2, 1.0)
    UsdGeom.SetStageUpAxis(s2, UsdGeom.Tokens.z)
    r2 = UsdGeom.Xform.Define(s2, f"/{nombre}")
    s2.SetDefaultPrim(r2.GetPrim())
    r2.GetPrim().GetReferences().AddReference("./modelo.usda")
    UsdPhysics.RigidBodyAPI.Apply(r2.GetPrim())
    ma = UsdPhysics.MassAPI.Apply(r2.GetPrim())
    if masa_kg:
        ma.CreateMassAttr(float(masa_kg))
    ma.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
    s2.GetRootLayer().Save()


def quat_wxyz(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


# ------------------------------------------------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tool_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pasadas", nargs="*", default=None, help="carpetas de pasada (por defecto, las de union.json o, si no hay, todas las de tool_dir)")
    ap.add_argument("--malla", default=None, help="forma ya hecha (caras.py, casco.py), en el tablero de la primera pasada: no se funde ni se talla")
    ap.add_argument("--malla-choque", default=None, help="otra forma para el choque, en el mismo marco que --malla: p. ej. sin la correa, que es blanda y no sostiene la herramienta")
    ap.add_argument("--solo-forma", nargs="*", default=[], help="pasadas que no dan color (p. ej. con talco)")
    ap.add_argument("--espesor-pieza-mm", type=float, default=None, help="calibre de la pieza (por defecto, el de meta.json)")
    ap.add_argument("--margen-pieza-mm", type=float, default=1.0,
                    help="margen alrededor de la placa. La placa va pegada al costado de la herramienta: con 4 mm le quitaba al mango "
                         "una franja de 3-5 mm de hondo; con 0,5 mm quedan restos de la placa (ensayo de la tijera de poda, 2026-12-30)")
    ap.add_argument("--voxel", type=float, default=0.0006)
    ap.add_argument("--block-count", type=int, default=25000, help="bloques reservados en la GPU (82 kB cada uno: 2 GB); crece solo si hace falta")
    ap.add_argument("--peso-min", type=float, default=3.0, help="peso mínimo de la TSDF para la superficie")
    ap.add_argument("--roi", type=float, nargs=6, default=None,
                    help="volumen de trabajo en el marco de cada tablero (m); por defecto -0.06 -0.06 -h 0.40 0.32 0, con h la altura_max_m "
                         "de la herramienta en tools/scan/capture/herramientas.yaml más 2 cm (mínimo 0.25)")
    ap.add_argument("--cerrar-base", choices=("auto", "si", "no"), default="auto",
                    help="tapar la base con un plano en z = 0; auto = cuando hay una sola pasada con color (parada, sin segunda cara)")
    ap.add_argument("--z-tablero-mm", type=float, default=None, help="alto sobre el tablero que se descarta. Por defecto, 1.5; con la cámara real y la herramienta "
                    "sobre el taco, 12: la hoja se ondula y la profundidad tiene ~1 mm de ruido (sin eso, el tablero entero quedaba en el modelo)")
    ap.add_argument("--vistas-talla", type=int, default=150)
    ap.add_argument("--tol-talla-mm", type=float, default=4.0)
    ap.add_argument("--votos-libres", type=int, default=3)
    ap.add_argument("--borde-talla-px", type=int, default=2, help="píxeles alrededor en que se busca la profundidad más chica al tallar")
    ap.add_argument("--razon-libre", type=float, default=0.5)
    ap.add_argument("--caras-visual", type=int, default=60000, help="triángulos de la malla visual: con 60 mil queda a 0,15 mm de la original y xatlas hace pocos parches")
    ap.add_argument("--caras-colision", type=int, default=4000)
    ap.add_argument("--textura", type=int, default=4096)
    ap.add_argument("--suavizado", type=int, default=10, help="iteraciones de Taubin en la malla visual (0 = ninguna)")
    ap.add_argument("--vistas-textura", type=int, default=120)
    ap.add_argument("--marco-de", type=Path, default=None, help="refinado anterior: conserva su T_herramienta_tableroA y su punto de sujeción, sin recalcular el marco")
    ap.add_argument("--bajar-z", default=None, help="mm que se baja el modelo dentro de su marco, o «auto» para que el punto más bajo quede en 0; mueve igual el punto de sujeción")
    ap.add_argument("--solo-pasada-en", nargs=7, action="append", default=[], metavar=("PASADA", "X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="dentro de esa caja (mm, en el marco de la herramienta antes de --bajar-z) solo pintan las fotos de esa pasada: una correa que se movió al dar vuelta la herramienta")
    ap.add_argument("--detalle-mm", type=float, default=2.0, help="el color más grueso que esto es el promedio de las fotos; el más fino sale de una sola foto por zona")
    ap.add_argument("--nombre", default=None, help="nombre del prim raíz (por defecto, el de la herramienta)")
    ap.add_argument("--sin-correccion-color", action="store_true", help="usar las fotos tal cual (sin el tinte de la cámara)")
    ap.add_argument("--gt", default="", help="sintético: captura de Isaac de la primera cara (gt_mesh.ply en su tablero)")
    a = ap.parse_args()
    t0 = time.time()
    tool = Path(a.tool_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    dirs = [Path(p) for p in a.pasadas] if a.pasadas else sorted(p.parent for p in tool.glob("*/frames.json") if not (p.parent / "partida.json").exists())
    if not a.pasadas and (tool / "union.json").exists():
        dirs = [tool / n for n in json.loads((tool / "union.json").read_text())["T"]]
    solo = {Path(p).name for p in a.solo_forma}
    pasadas = [Pasada(d, d.name in solo) for d in dirs]
    meta0 = pasadas[0].meta
    pz = meta0["pieza_union"]
    thick = a.espesor_pieza_mm / 1000 if a.espesor_pieza_mm is not None else pz["thickness"]
    import yaml
    presets = yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text())
    ajustes = presets.get(meta0.get("herramienta"), presets["otra"])
    if a.roi is None:
        a.roi = (-0.06, -0.06, -max(0.25, ajustes["altura_max_m"] + 0.02), 0.40, 0.32, 0.0)
    if a.z_tablero_mm is None:
        a.z_tablero_mm = 1.5 if not pasadas[0].corregida else 5.0 if ajustes.get("sin_taco") else 12.0
    # cámara real y herramienta parada en el tablero: se funde también la hoja y se recorta la malla; recortando cada toma, la cola del ruido (> 5 mm) la dejaba entera
    recorte = a.z_tablero_mm / 1000 if pasadas[0].corregida and ajustes.get("sin_taco") else None
    if recorte:
        a.roi = (*a.roi[:5], 0.02)
    for p in pasadas:
        p.contorno = ajustes["contorno"] if ajustes.get("contorno", {}).get("huecos") else None
        p.contorno_pieza = ajustes.get("contorno")
    rep = {"pasadas": [p.d.name for p in pasadas], "rutas_pasadas": [str(p.d) for p in pasadas], "solo_forma": sorted(solo), "espesor_pieza_mm": thick * 1000,
           "volumen_trabajo_m": [round(float(v), 3) for v in a.roi], "z_tablero_mm": a.z_tablero_mm}
    print(f"[refinado] {len(pasadas)} pasadas: {rep['pasadas']}", flush=True)

    rep["color"] = {}
    if not a.sin_correccion_color:
        from concurrent.futures import ThreadPoolExecutor

        from color_cal import CorreccionColor
        con_color = [p for p in pasadas if not p.solo_forma]
        with ThreadPoolExecutor(4) as ex:
            ccs = list(ex.map(CorreccionColor, con_color))
        for p, cc in zip(con_color, ccs):
            rep["color"][p.d.name] = cc.informe
            if cc.mapa is not None:
                p.mapa_color = cc.mapa
                np.save(out / f"color_{p.d.name}.npy", cc.mapa.astype(np.float16))
            print(f"[refinado] color {p.d.name}: {json.dumps(cc.informe, ensure_ascii=False)[:300]}", flush=True)
    rep["union"] = {}
    if len(pasadas) > 1:
        unir(pasadas, thick, pz["id_a"], rep["union"])
    margin = a.margen_pieza_mm / 1000
    boxes = {p.d.name: [plate_box(T, pz.get("size", 0.03) * 1000 + 10, thick, margin) for T, _, _ in p.markers.values()]
             for p in pasadas}
    views = [(p, fr) for p in pasadas for fr in p.frames]
    rep["tomas"] = len(views)

    if a.malla:
        mesh = o3d.io.read_triangle_mesh(a.malla)
        rep["malla"] = {"archivo": a.malla, "vertices": len(mesh.vertices)}
        mesh = limpiar(mesh, np.zeros(len(mesh.vertices), bool))
    else:
        mesh = fundir(pasadas, views, a, boxes, z_min=-0.02 if recorte else a.z_tablero_mm / 1000)
        n0 = len(mesh.vertices)
        print(f"[refinado] TSDF: {n0} vértices ({time.time() - t0:.0f} s)", flush=True)
        bad, free, seen = tallar(mesh, pasadas, views, a)
        V = np.asarray(mesh.vertices)
        in_plate = np.zeros(len(V), bool)
        for p in pasadas:                                          # placa, en el marco A
            for T, _, _ in p.markers.values():
                in_plate |= in_box(V, plate_box(p.T_A @ T, pz.get("size", 0.03) * 1000 + 10, thick, margin))
        rep["talla"] = {"vertices": n0, "libres": int(bad.sum()), "placa": int(in_plate.sum())}
        low = V[:, 2] > -recorte if recorte else np.zeros(len(V), bool)
        mesh = limpiar(mesh, bad | in_plate | low)
    mesh.compute_vertex_normals()
    print(f"[refinado] tallada: quedan {len(mesh.vertices)} vértices ({time.time() - t0:.0f} s)", flush=True)

    up = -pasadas[0].T_A[:3, 2]                                    # arriba de la primera pasada = -z de su tablero
    if a.marco_de:
        T_tool_A, rep["marco"] = np.array(json.loads((a.marco_de / "marcos.json").read_text())["T_herramienta_tableroA"]), f"el de {a.marco_de}"
    else:
        T_tool_A, rep["marco"] = marco_herramienta(np.asarray(mesh.vertices), up)
    mesh.transform(T_tool_A)
    baja = 0.0
    if a.bajar_z:
        baja = float(np.asarray(mesh.vertices)[:, 2].min()) if a.bajar_z == "auto" else float(a.bajar_z) / 1000
        mesh.translate((0, 0, -baja))
        T_tool_A[2, 3] -= baja
        rep["bajado_z_mm"] = round(1000 * baja, 3)
    cerrar = a.cerrar_base == "si" or (a.cerrar_base == "auto" and sum(not p.solo_forma for p in pasadas) == 1)
    if cerrar:
        # parada y sin taco, la base está en el tablero de la primera cara (z = 0 de A), un poco debajo del borde medido, que el
        # recorte del tablero (--z-tablero-mm) deja más arriba; con taco o acostada, en el punto más bajo medido
        z_tab = float(T_tool_A[2, 3]) if rep["marco"].startswith("parada") else 0.0
        z_piso = z_tab if -0.006 - a.z_tablero_mm / 1000 < z_tab < 0.0 else 0.0
        rep["base_cerrada"] = {"z_piso_mm": round(1000 * z_piso, 2), "bordes": cerrar_base(mesh, z_borde=max(0.006, a.z_tablero_mm / 1000 + 0.004), z_piso=z_piso)}
        if z_piso:
            mesh.translate((0, 0, -z_piso))
            T_tool_A[2, 3] -= z_piso
        print(f"[refinado] base cerrada: {rep['base_cerrada']}", flush=True)
    if a.gt:
        rep["contra_malla_exacta"] = evaluar(o3d.geometry.TriangleMesh(mesh).transform(np.linalg.inv(T_tool_A)), a.gt)
    P = np.asarray(mesh.vertices)
    rep["cotas_mm"] = cotas(P)
    rep["calibre_mm"] = meta0.get("cotas_mm", {})
    o3d.io.write_triangle_mesh(str(out / "malla.ply"), mesh)
    if a.malla_choque:
        o3d.io.write_triangle_mesh(str(out / "malla_choque.ply"), o3d.io.read_triangle_mesh(a.malla_choque).transform(T_tool_A))
        rep["malla_choque"] = a.malla_choque
    json.dump({"T_herramienta_tableroA": T_tool_A.tolist(), **{f"T_tableroA_{p.d.name}": p.T_A.tolist() for p in pasadas}},
              open(out / "marcos.json", "w"), indent=1)

    # punto de sujeción, al marco de la herramienta: el que se marcó sobre el modelo (marcar_sujecion.py) o, si no, el de la primera pasada que lo tenga
    # (el último que se marcó ahí: repetir [G] corrige)
    grasp, f = None, tool / "sujecion.json"
    marcas = [(np.eye(4), json.loads(f.read_text()), f.name)] if f.exists() else [(p.T_A, p.meta["puntos_sujecion"][-1], p.d.name) for p in pasadas if p.meta.get("puntos_sujecion")]
    for T_A, g, origen in marcas[:1]:
        M = T_tool_A @ T_A
        c = M[:3, :3] @ np.array(g["centro_m"]) + M[:3, 3]
        x = M[:3, :3] @ np.array(g["eje_cierre"])
        z = np.array([0, 0, 1.0]) - x[2] * x
        z = z / np.linalg.norm(z) if np.linalg.norm(z) > 1e-6 else np.array([0, 0, 1.0])
        if g.get("eje_parte"):                                   # la parte está parada: z = hacia donde se retira la garra, perpendicular a ella
            y = M[:3, :3] @ np.array(g["eje_parte"])
            z = np.cross(x, y * math.copysign(1, y[2]))
            z /= np.linalg.norm(z)
        x = x - (x @ z) * z
        x /= np.linalg.norm(x)
        grasp = {"centro": c.tolist(), "quat_wxyz": quat_wxyz(np.stack([x, np.cross(z, x), z], 1)), "ancho_m": g["ancho_m"], "pasada": origen,
                 "supera_apertura": g["supera_apertura"]}
    if a.marco_de:
        grasp = json.loads((a.marco_de / "refinado.json").read_text())["punto_de_sujecion"]
        grasp["centro"][2] -= baja
    rep["punto_de_sujecion"] = grasp

    # malla visual: la de cubos marchantes trae astillas (caras de área ~0 a lo largo de la rejilla) que xatlas pone en islas
    # propias y salen como puntos en la textura; fundir vértices a < 0,15 mm y diezmar al 70 % las elimina
    vis = o3d.geometry.TriangleMesh(mesh)
    vis.merge_close_vertices(0.00015)
    vis.remove_degenerate_triangles()
    if a.suavizado > 0:                                            # Taubin: quita los poros del ruido sin encoger; antes de diezmar, para que queden parches grandes
        vis = vis.filter_smooth_taubin(number_of_iterations=a.suavizado)
    vis = vis.simplify_quadric_decimation(min(a.caras_visual, int(0.7 * len(vis.triangles))))
    vis.remove_degenerate_triangles()
    vis.remove_duplicated_vertices()
    vis.remove_unreferenced_vertices()
    col = mesh.simplify_quadric_decimation(a.caras_colision)
    col.remove_unreferenced_vertices()
    print(f"[refinado] textura de {a.textura} px sobre {len(vis.triangles)} caras…", flush=True)
    cajas = [(q[0], *(np.array(q[k:k + 3], float) / 1000 - [0, 0, baja] for k in (1, 4))) for q in a.solo_pasada_en]
    V2, F2, UV, tex, cob = textura(vis, views, T_tool_A, a.textura, a.vistas_textura, a.detalle_mm / 1000, cajas, [(np.array(q[:3]) / 1000 - [0, 0, baja], np.array(q[3:]) / 1000 - [0, 0, baja]) for q in ajustes.get("una_foto_mm", [])])
    cv2.imwrite(str(out / "textura.png"), cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))
    vis2 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V2), o3d.utility.Vector3iVector(F2.astype(np.int32)))
    vis2.compute_vertex_normals()
    N2 = np.asarray(vis2.vertex_normals)
    with open(out / "visual.obj", "w") as f:
        f.write("mtllib visual.mtl\nusemtl escaneo\n")
        np.savetxt(f, V2, fmt="v %.6f %.6f %.6f")
        np.savetxt(f, UV, fmt="vt %.6f %.6f")
        np.savetxt(f, N2, fmt="vn %.5f %.5f %.5f")
        np.savetxt(f, np.repeat(F2 + 1, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
    (out / "visual.mtl").write_text("newmtl escaneo\nKd 1 1 1\nmap_Kd textura.png\n")
    rep["textura"] = {"px": a.textura, "caras": len(F2), "texeles_con_color": round(cob, 4)}

    com, com_metodo = centro_de_masa(mesh)
    masa = ajustes.get("peso_g") or meta0.get("peso_g")
    rep["fisica"] = {"masa_kg": masa / 1000 if masa else None, "centro_de_masa_m": com, "metodo_centro": com_metodo,
                     "colision": f"convexDecomposition sobre {len(col.triangles)} caras"}
    if not masa:
        print("[refinado] AVISO: sin peso en meta.json (--peso-g al capturar): el USD queda sin masa", flush=True)
    nombre = a.nombre or meta0.get("herramienta", "herramienta")
    escribir_usd(out, V2, F2, UV, N2, np.asarray(col.vertices), np.asarray(col.triangles), grasp,
                 masa / 1000 if masa else None, com, nombre)
    rep["minutos"] = round((time.time() - t0) / 60, 2)
    rep["gpu_pico_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if DEV == "cuda" else None
    (out / "refinado.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    from colision import rehacer                                    # envolventes que siguen la superficie: la descomposición automática inflaba los mangos hasta 11 mm
    rehacer(out, base_plana_mm=ajustes.get("base_plana_mm", 0))
    print("REFINADO " + json.dumps(rep, ensure_ascii=False), flush=True)


def evaluar(mesh_A, gt_dir):
    sys.path.insert(0, str(HERE.parent / "sintetico"))
    from common import cotas as cotas_gt, crop_mesh, roi_from_gt, surface_metrics
    G = o3d.io.read_triangle_mesh(str(Path(gt_dir) / "gt_mesh.ply"))
    G.compute_vertex_normals()
    lo, hi = roi_from_gt(G)
    hi = hi.copy()
    hi[2] = 0.05                                                   # la herramienta entera (la base puede estar sobre un taco)
    rec = crop_mesh(o3d.geometry.TriangleMesh(mesh_A), lo, hi)
    return {"superficie": surface_metrics(rec, G, lo, hi), "cotas": cotas_gt(rec, G, lo, hi)}


if __name__ == "__main__":
    main()
