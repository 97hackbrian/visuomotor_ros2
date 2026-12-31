#!/usr/bin/env python3
"""Forma de una herramienta escaneada rehecha con TRELLIS (microsoft/TRELLIS-image-large, MIT) a partir de 2–3 fotos reales sin fondo, y medida contra
el modelo actual y las fotos apartadas. Solo la malla: no se usan las partes con licencia Inria (gaussianas, campo de radiancia).

Tres pasos, cada uno en su contenedor (``run_trellis.sh`` los encadena):

    fotos    (visuomotor_scan:v2)    elige las fotos de entrada entre las de ENTRENAMIENTO (nunca las apartadas 5, 15, 25…), recorta la herramienta y le
                                     pone su silueta como alfa; escribe ``fotos/*.png`` y ``fotos.json`` (con la lista de tomas apartadas).
    generar  (visuomotor_trellis:v1) por cada semilla, dos variantes:
               - ``escaneo``: la ocupación (grilla de 64³) sale del modelo actual vuelto vóxeles, en su marco (centro de la caja y escala uniforme
                 = el lado mayor); TRELLIS solo genera el detalle dentro de esos vóxeles, condicionado por las fotos. Es ``run_variant`` del pipeline
                 de texto, con las fotos en vez del texto. La malla vuelve al marco de la herramienta con la misma escala: no hay registro.
               - ``fotos``: solo las fotos (``run_multi_image``); la malla sale en el marco y la escala de TRELLIS.
    medir    (visuomotor_scan:v2)    lleva cada malla ``fotos`` al marco actual con escala UNIFORME + ICP (24 giros de partida) y mide también la escala
                                     por ejes que la ajustaría mejor (si no es ~1, TRELLIS inventó proporciones). Luego, para todas:
               1. IoU de la silueta contra la de la foto en las tomas apartadas, y la misma del modelo actual.
               2. Distancia al escaneo donde se vio bien: puntos del modelo actual a menos de 1 mm de la profundidad medida (fundida de las tomas de
                  entrenamiento), a la malla nueva: mediana y p95.
               3. Caja exterior en el marco de la herramienta, contra la del modelo actual.
               4. Zona de sujeción: puntos del modelo actual a menos de 35 mm del punto de sujeción, a la malla nueva (mediana, p95).
               5. Por zonas (``--zonas``, cajas en mm en el marco de la herramienta): distancia en ambos sentidos.
               Escribe ``medicion.json`` y una lámina por variante: foto | modelo actual | TRELLIS | diferencia en mm.

Aceptación (acordada antes de correr): IoU ≥ la del modelo actual; mediana ≤ 0,5 mm y p95 ≤ 1,5 mm donde se vio bien; caja a 1 mm; zona de sujeción
con p95 ≤ 0,3 mm (si no, se deja la del escaneo).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


# ------------------------------------------------------------------------------------------------------------------------------- fotos
def paso_fotos(a):
    import cv2
    import yaml
    sys.path[:0] = [str(HERE.parent / "refine"), str(HERE.parent / "capture")]
    from comparar_splat import silueta_color
    from refine import K_of
    from splat import cargar_tomas

    nombre = a.tool_dir.name
    col = yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text()).get(nombre, {}).get("contorno")
    if not (col and col.get("huecos")):
        sys.exit(f"{nombre}: sin silueta de color de la herramienta entera; falta elegir cómo sacarle el fondo a la foto")
    pas, mesh, W, H, kd, L, rep = cargar_tomas(a.tool_dir, a.refinado, a.ocluye_mm / 1000)
    test = [j for j, t in enumerate(L["test"]) if t]
    train = [j for j, t in enumerate(L["test"]) if not t]
    # dirección de vista de cada toma de entrenamiento (en el marco de la herramienta) con la herramienta entera en la imagen
    cand = []
    for j in train:
        p, i = L["ids"][j]
        m = silueta_color(p, i, col, W, H)
        ys, xs = np.nonzero(m)
        if len(ys) < 5000 or ys.min() < 10 or xs.min() < 10 or ys.max() > H - 11 or xs.max() > W - 11:
            continue
        T = L["Ts"][j].numpy().astype(np.float64)
        cand.append((j, T[:3, 2] / np.linalg.norm(T[:3, 2]), int(m.sum())))
    # las n más separadas entre sí (la primera, la de más píxeles)
    elegidas = [max(cand, key=lambda c: c[2])]
    while len(elegidas) < a.n_fotos:
        elegidas.append(max(cand, key=lambda c: min(np.arccos(np.clip(c[1] @ e[1], -1, 1)) for e in elegidas)))
    out = a.out / "fotos"
    out.mkdir(parents=True, exist_ok=True)
    info = []
    for k, (j, d, _) in enumerate(elegidas):
        p, i = L["ids"][j]
        c = cv2.resize(p.color(i), (W, H), interpolation=cv2.INTER_AREA)
        m = silueta_color(p, i, col, W, H).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)                # sin motas sueltas: agrandarían el recorte de TRELLIS
        if n > 2:
            m = np.isin(lab, [k_ for k_ in range(1, n) if st[k_, 4] >= 0.02 * st[1:, 4].max()]).astype(np.uint8)
        rgba = np.dstack([c, m * 255])
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = max(ys.min() - 20, 0), min(ys.max() + 21, H), max(xs.min() - 20, 0), min(xs.max() + 21, W)
        cv2.imwrite(str(out / f"{k}.png"), rgba[y0:y1, x0:x1])
        info.append({"archivo": f"fotos/{k}.png", "pasada": p.d.name, "foto": int(i), "direccion_vista": np.round(d, 4).tolist()})
    ang = [round(float(np.degrees(np.arccos(np.clip(elegidas[x][1] @ elegidas[y][1], -1, 1)))), 1)
           for x in range(len(elegidas)) for y in range(x + 1, len(elegidas))]
    res = {"herramienta": nombre, "refinado": str(a.refinado), "silueta": "color (contorno de herramientas.yaml)", "entrada": info,
           "angulos_entre_vistas_deg": ang,
           "tomas_apartadas": [{"pasada": L["ids"][j][0].d.name, "foto": int(L["ids"][j][1])} for j in test]}
    (a.out / "fotos.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("FOTOS " + json.dumps({"entrada": [(x["pasada"], x["foto"]) for x in info], "angulos": ang, "apartadas": len(test)}), flush=True)


# ----------------------------------------------------------------------------------------------------------------------------- generar
def paso_generar(a):
    import open3d as o3d
    import torch
    import types
    from PIL import Image
    # rembg (quitar el fondo) solo se usa si la foto no trae alfa; las nuestras lo traen. Un módulo vacío evita instalarlo y bajar su modelo.
    sys.modules.setdefault("rembg", types.ModuleType("rembg"))
    # plyfile (GPL-3.0) solo guarda y lee gaussianas, que aquí no se piden
    pf = sys.modules.setdefault("plyfile", types.ModuleType("plyfile"))
    pf.PlyData = pf.PlyElement = None
    # kaolin (NVIDIA, licencia propia) solo aporta check_tensor a FlexiCubes, una comprobación de forma con throw=False
    for n in ("kaolin", "kaolin.utils", "kaolin.utils.testing"):
        sys.modules.setdefault(n, types.ModuleType(n))
    sys.modules["kaolin.utils.testing"].check_tensor = lambda *a_, **k_: True
    from trellis.pipelines import TrellisImageTo3DPipeline

    t0 = time.time()
    meta = json.loads((a.out / "fotos.json").read_text())
    pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipe.cuda()
    imgs = [pipe.preprocess_image(Image.open(a.out / f["archivo"])) for f in meta["entrada"]]
    for k, im in enumerate(imgs):
        im.save(a.out / "fotos" / f"{k}_entrada_trellis.png")
    cond = pipe.get_cond(imgs)
    cond["neg_cond"] = cond["neg_cond"][:1]

    mesh = o3d.io.read_triangle_mesh(str(a.refinado / "malla.ply"))
    V = np.asarray(mesh.vertices)
    centro, escala = (V.min(0) + V.max(0)) / 2, float((V.max(0) - V.min(0)).max())
    mn = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.clip((V - centro) / escala, -0.5 + 1e-6, 0.5 - 1e-6)), mesh.triangles)
    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(mn, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
    vox = torch.tensor(np.array([v.grid_index for v in grid.get_voxels()])).int().cuda()
    print(f"[generar] {len(imgs)} fotos, ocupación del escaneo: {len(vox)} vóxeles de {escala / 64 * 1000:.2f} mm", flush=True)
    steps = pipe.slat_sampler_params.get("steps", 25)
    salidas = []
    for semilla in a.semillas:
        for variante in a.variantes:
            t1 = time.time()
            torch.manual_seed(semilla)
            if variante == "escaneo":
                coords = torch.cat([torch.zeros(len(vox), 1, dtype=torch.int32, device="cuda"), vox], 1)
                with pipe.inject_sampler_multi_image("slat_sampler", len(imgs), steps, mode=a.modo_multi):
                    slat = pipe.sample_slat(cond, coords)
                m = pipe.decode_slat(slat, ["mesh"])["mesh"][0]
            else:
                m = pipe.run_multi_image(imgs, seed=semilla, formats=["mesh"], preprocess_image=False, mode=a.modo_multi)["mesh"][0]
            v = m.vertices.detach().cpu().numpy().astype(np.float64)
            f = m.faces.detach().cpu().numpy()
            if variante == "escaneo":
                v = v * escala + centro                                         # al marco de la herramienta, con la misma escala uniforme
            o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
            nombre = f"{variante}_s{semilla}"
            o3d.io.write_triangle_mesh(str(a.out / f"{nombre}.ply"), o)
            salidas.append({"nombre": nombre, "variante": variante, "semilla": semilla, "vertices": len(v), "caras": len(f),
                            "segundos": round(time.time() - t1, 1)})
            print("GENERADA " + json.dumps(salidas[-1]), flush=True)
    res = {"modelo": "microsoft/TRELLIS-image-large", "modo_multi_imagen": a.modo_multi, "ocupacion_escaneo": {"voxeles": len(vox),
           "lado_voxel_mm": round(escala / 64 * 1000, 3), "centro_m": centro.tolist(), "escala_m": escala},
           "salidas": salidas, "gpu_pico_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "minutos": round((time.time() - t0) / 60, 2)}
    (a.out / "generacion.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------------------------------------- medir
def registrar(src, dst, uniforme_inicial=True):
    """src (malla de TRELLIS) -> dst (modelo actual): escala uniforme + ICP desde 24 giros. -> (T 4x4 con escala, rmse_mm, escala)."""
    import open3d as o3d
    from scipy.spatial.transform import Rotation
    ps = src.sample_points_uniformly(40000)
    pd = dst.sample_points_uniformly(40000)
    cs, cd = ps.get_center(), pd.get_center()
    es = np.linalg.norm(np.asarray(ps.points) - cs, axis=1).mean()
    ed = np.linalg.norm(np.asarray(pd.points) - cd, axis=1).mean()
    s0 = ed / es
    giros = Rotation.create_group("O").as_matrix()
    mejor = None
    for R in giros:
        T0 = np.eye(4)
        T0[:3, :3] = s0 * R
        T0[:3, 3] = cd - s0 * R @ cs
        r = o3d.pipelines.registration.registration_icp(ps, pd, 0.01, T0, o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
                                                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60))
        r = o3d.pipelines.registration.registration_icp(ps, pd, 0.003, r.transformation, o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
                                                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100))
        if mejor is None or (r.fitness, -r.inlier_rmse) > (mejor.fitness, -mejor.inlier_rmse):
            mejor = r
    T = np.asarray(mejor.transformation)
    return T, float(mejor.inlier_rmse) * 1000, float(np.cbrt(np.linalg.det(T[:3, :3]))), float(mejor.fitness)


def escala_por_ejes(src_pts, dst_mesh):
    """Escala por eje (marco de la herramienta) que mejor lleva los puntos ya registrados a la malla actual, iterando punto más cercano."""
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(dst_mesh))
    c = np.asarray(dst_mesh.vertices).mean(0)
    s = np.ones(3)
    for _ in range(20):
        P = (src_pts - c) * s + c
        q = sc.compute_closest_points(o3d.core.Tensor(P.astype(np.float32)))["points"].numpy()
        A, B = P - c, q - c
        s = s * np.array([(A[:, k] * B[:, k]).sum() / max((A[:, k] ** 2).sum(), 1e-12) for k in range(3)])
    return s


def paso_medir(a):
    import cv2
    import open3d as o3d
    import yaml
    sys.path[:0] = [str(HERE.parent / "refine"), str(HERE.parent / "capture")]
    from comparar_splat import silueta_color
    from refine import K_of
    from splat import cargar_tomas, profundidad_color

    t0 = time.time()
    nombre = a.tool_dir.name
    col = yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text()).get(nombre, {}).get("contorno")
    rep = json.loads((a.refinado / "refinado.json").read_text())
    gen = json.loads((a.out / "generacion.json").read_text())
    actual = o3d.io.read_triangle_mesh(str(a.refinado / "malla.ply"))
    actual.compute_vertex_normals()
    pas, _, W, H, kd, L, _ = cargar_tomas(a.tool_dir, a.refinado, a.ocluye_mm / 1000)
    K = K_of(kd)
    test = [j for j, t in enumerate(L["test"]) if t]
    train = [j for j, t in enumerate(L["test"]) if not t]

    # puntos medidos (profundidad de las tomas de entrenamiento, en el marco de la herramienta) y zona bien vista del modelo actual
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    med = []
    for j in train[:: max(1, len(train) // 80)]:
        p, i = L["ids"][j]
        d = profundidad_color(p, i)
        ok = (d > 0) & L["masks"][j].numpy() & L["valid"][j].numpy()
        T = L["Ts"][j].numpy().astype(np.float64)
        X = rays[ok] * d[ok][:, None]
        med.append(X @ T[:3, :3].T + T[:3, 3])
    med = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(med))).voxel_down_sample(0.0005)
    pa = actual.sample_points_uniformly(200000)
    Pa = np.asarray(pa.points)
    d_med = np.asarray(pa.compute_point_cloud_distance(med)) * 1000
    bien = Pa[d_med < 1.0]
    suj = np.array(rep["punto_de_sujecion"]["centro"])
    zona_suj = Pa[np.linalg.norm(Pa - suj, axis=1) < 0.035]

    def a_malla(P, mesh):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        return sc.compute_distance(o3d.core.Tensor(P.astype(np.float32))).numpy() * 1000

    q = lambda x: {"mediana": round(float(np.median(x)), 3), "p95": round(float(np.percentile(x, 95)), 3), "n": int(len(x))} if len(x) else None  # noqa: E731

    def siluetas(mesh):
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        ious = []
        for j in test:
            p, i = L["ids"][j]
            T = L["Ts"][j].numpy().astype(np.float64)
            r = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(np.linalg.inv(T)), W, H)
            m = np.isfinite(sc.cast_rays(r)["t_hit"].numpy())
            f = silueta_color(p, i, col, W, H)
            vv = L["valid"][j].numpy()
            ious.append(float(((m & f) & vv).sum() / max(int(((m | f) & vv).sum()), 1)))
        return ious

    zonas = json.loads(a.zonas) if a.zonas else {}
    ious_a = siluetas(actual)
    ref = {"iou_foto": {"mediana": round(float(np.median(ious_a)), 4), "min": round(float(np.min(ious_a)), 4)},
           "caja_mm": [round(float(x), 1) for x in (np.ptp(np.asarray(actual.vertices), 0) * 1000)],
           "bien_visto": {"puntos": int(len(bien)), "fraccion_del_modelo": round(float(len(bien) / len(Pa)), 3)}}
    filas = []
    for s in gen["salidas"]:
        m = o3d.io.read_triangle_mesh(str(a.out / f"{s['nombre']}.ply"))
        m.remove_duplicated_vertices()
        r = {"nombre": s["nombre"], "variante": s["variante"], "semilla": s["semilla"]}
        if s["variante"] == "fotos":
            T, rmse, esc, fit = registrar(m, actual)
            m.transform(T)
            r["registro"] = {"escala_uniforme": round(esc, 4), "rmse_mm": round(rmse, 3), "fitness_3mm": round(fit, 3)}
        else:
            T, rmse, esc, fit = registrar(m, actual) if a.verificar_marco else (np.eye(4), None, 1.0, None)
            r["registro"] = {"sin_registro": True, "correccion_icp_escala": round(esc, 4), "correccion_icp_traslacion_mm":
                             round(float(np.linalg.norm(T[:3, 3]) * 1000), 2) if a.verificar_marco else None}
        Pm = np.asarray(m.sample_points_uniformly(100000).points)
        r["escala_por_ejes"] = np.round(escala_por_ejes(Pm, actual), 4).tolist()
        ious = siluetas(m)
        r["iou_foto"] = {"mediana": round(float(np.median(ious)), 4), "min": round(float(np.min(ious)), 4)}
        r["bien_visto_mm"] = q(a_malla(bien, m))
        r["caja_mm"] = [round(float(x), 1) for x in (np.ptp(np.asarray(m.vertices), 0) * 1000)]
        r["zona_sujecion_mm"] = q(a_malla(zona_suj, m))
        r["zonas"] = {}
        for zn, (lo, hi) in zonas.items():
            lo, hi = np.array(lo) / 1000, np.array(hi) / 1000
            pa_z = Pa[np.all((Pa > lo) & (Pa < hi), 1)]
            pm_z = Pm[np.all((Pm > lo) & (Pm < hi), 1)]
            r["zonas"][zn] = {"actual_a_trellis_mm": q(a_malla(pa_z, m)), "trellis_a_actual_mm": q(a_malla(pm_z, actual))}
        cj = np.abs(np.array(r["caja_mm"]) - np.array(ref["caja_mm"]))
        r["acepta"] = {"iou": r["iou_foto"]["mediana"] >= ref["iou_foto"]["mediana"],
                       "bien_visto": bool(r["bien_visto_mm"]["mediana"] <= 0.5 and r["bien_visto_mm"]["p95"] <= 1.5),
                       "caja_1mm": bool((cj <= 1.0).all()), "sujecion": bool(r["zona_sujecion_mm"]["p95"] <= 0.3)}
        r["acepta"]["todo"] = all(r["acepta"].values())
        o3d.io.write_triangle_mesh(str(a.out / f"{s['nombre']}_marco.ply"), m)
        filas.append(r)
        print("MEDIDA " + json.dumps(r, ensure_ascii=False), flush=True)

    # --- láminas: foto apartada | modelo actual | TRELLIS (mejor semilla de cada variante) | diferencia en mm sobre TRELLIS
    def dibujar(mesh, T, colores=None):
        mesh.compute_vertex_normals()
        sc = o3d.t.geometry.RaycastingScene()
        sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        r = sc.cast_rays(o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(np.linalg.inv(T)), W, H))
        hit = np.isfinite(r["t_hit"].numpy())
        n = r["primitive_normals"].numpy()
        luz = np.clip(-(n @ T[:3, 2]), 0.15, 1)[..., None]
        img = np.full((H, W, 3), 255, np.uint8)
        if colores is None:
            img[hit] = (np.repeat(luz[hit], 3, 1) * 220).astype(np.uint8)
        else:
            tri = np.asarray(mesh.triangles)[r["primitive_ids"].numpy()[hit]]
            img[hit] = (colores[tri].mean(1) * (0.6 + 0.4 * luz[hit])).astype(np.uint8)
        return img, hit

    def mapa(dmm, tope=3.0):
        c = cv2.applyColorMap((np.clip(dmm / tope, 0, 1) * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]
        return c.astype(np.float64)

    vistas = [test[k] for k in np.linspace(0, len(test) - 1, 3).round().astype(int)]
    for variante in sorted({f["variante"] for f in filas}):
        f = max([x for x in filas if x["variante"] == variante], key=lambda x: x["iou_foto"]["mediana"])
        m = o3d.io.read_triangle_mesh(str(a.out / f"{f['nombre']}_marco.ply"))
        dv = a_malla(np.asarray(m.vertices), actual)
        rows = []
        for j in vistas:
            T = L["Ts"][j].numpy().astype(np.float64)
            foto = (L["imgs"][j].numpy()).astype(np.uint8)
            ia, ha = dibujar(actual, T)
            it, ht = dibujar(m, T)
            idf, _ = dibujar(m, T, mapa(dv))
            u_ = ha | ht
            ys, xs = np.nonzero(u_)
            y0, y1, x0, x1 = max(ys.min() - 25, 0), min(ys.max() + 25, H), max(xs.min() - 25, 0), min(xs.max() + 25, W)
            rows.append(np.hstack([np.pad(cv2.resize(t[y0:y1, x0:x1], (360, int(360 * (y1 - y0) / (x1 - x0)))), ((4, 4), (4, 4), (0, 0)),
                                          constant_values=255) for t in (foto, ia, it, idf)]))
        hmax = max(r_.shape[1] for r_ in rows)
        lam = np.vstack([np.full((60, hmax, 3), 255, np.uint8)] + [np.pad(r_, ((0, 0), (0, hmax - r_.shape[1]), (0, 0)), constant_values=255) for r_ in rows])
        for k, t in enumerate(("foto apartada", "modelo actual", f"TRELLIS {variante} s{f['semilla']}", "diferencia (0-3 mm)")):
            cv2.putText(lam, t, (10 + k * 368, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(lam, "azul 0 mm -> rojo >= 3 mm, distancia de TRELLIS al modelo actual", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(a.out / f"lamina_{variante}.jpg"), cv2.cvtColor(lam, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

    res = {"herramienta": nombre, "refinado": str(a.refinado), "modelo_actual": ref, "zonas_mm": zonas, "candidatos": filas,
           "minutos": round((time.time() - t0) / 60, 2)}
    (a.out / "medicion.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("RESUMEN " + json.dumps({"actual": ref, "acepta": {f["nombre"]: f["acepta"]["todo"] for f in filas}}, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paso", choices=("fotos", "generar", "medir"))
    ap.add_argument("tool_dir", type=Path)
    ap.add_argument("--refinado", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-fotos", type=int, default=3)
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variantes", nargs="+", default=["escaneo", "fotos"])
    ap.add_argument("--modo-multi", default="stochastic", choices=("stochastic", "multidiffusion"))
    ap.add_argument("--ocluye-mm", type=float, default=10.0)
    ap.add_argument("--zonas", default="", help='JSON {"nombre": [[xmin,ymin,zmin],[xmax,ymax,zmax]]} en mm, marco de la herramienta')
    ap.add_argument("--verificar-marco", action="store_true", help="también registra la variante escaneo, para ver que ya estaba en su marco")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"fotos": paso_fotos, "generar": paso_generar, "medir": paso_medir}[a.paso](a)


if __name__ == "__main__":
    main()
