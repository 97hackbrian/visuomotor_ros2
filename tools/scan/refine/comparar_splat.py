#!/usr/bin/env python3
"""Splat contra malla con textura, medidos con la silueta de la FOTO en las tomas apartadas (5, 15, 25…), y malla sacada del splat.

    python tools/scan/refine/comparar_splat.py datasets/scans_2026-12-31/hoz --refinado datasets/scans_2026-12-31/hoz/refinado_v2 \
        --splat datasets/scans_2026-12-31/hoz/splat_real --out <carpeta>

``splat.py`` mide el IoU del splat contra la máscara de la malla, que es lo que el splat aprendió: contra la malla daría 100 %. Aquí las dos (splat y
malla actual, dibujada con las mismas cámaras) se miden contra una silueta que sale de la foto y no de la malla:

- ``color``: la herramienta de un solo color (``contorno.huecos`` en ``herramientas.yaml``, el recolector), con ``color_mask`` como en ``casco.py``.
- ``profundidad``: el resto. Es herramienta lo que la D435i mide por encima del tablero de su pasada (más de ``--sobre-tablero-mm``, por la ondulación
  de la hoja) y no más abajo que la herramienta misma (su punto más bajo en ese tablero, menos ``--bajo-herramienta-mm``): así el taco que la sostiene
  queda fuera. Solo cuenta dentro de la caja de la herramienta agrandada ``--margen-caja-m``. Los píxeles sin profundidad no se cuentan, ni la placa
  de la pieza de unión, ni lo que tapa la herramienta (las mismas exclusiones de ``splat.py``).

Error de la silueta de profundidad: en las partes de color parejo (los mangos, ``contorno``), la fracción de sus píxeles que la profundidad marca
como herramienta (``recuerdo_en_color``).

Por toma apartada: IoU de cada modelo contra la foto, PSNR dentro de la silueta de la foto (modelo sobre blanco) y PSNR en la zona común a la foto y a
los dos modelos (compara solo el color). Malla del splat: sus profundidades fundidas (TSDF) desde las tomas de entrenamiento, comparada con la actual.

Escribe ``comparacion.json``, ``lamina.jpg`` (foto con la silueta de la foto en verde | splat | malla actual) y ``malla_splat.ply``.
"""
from __future__ import annotations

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
from gsplat import rasterization_2dgs

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from depth_color import color_mask  # noqa: E402
from refine import K_of  # noqa: E402
from splat import cargar_tomas, profundidad_color  # noqa: E402

dev = "cuda"


def leer_splat(path):
    """splat_herramienta.ply (formato 3DGS de splat.py) -> parámetros de gsplat."""
    with open(path, "rb") as f:
        n, props = 0, []
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        A = np.frombuffer(f.read(), "<f4").reshape(n, len(props))
    c = {p: i for i, p in enumerate(props)}
    g = lambda *ks: torch.tensor(A[:, [c[k] for k in ks]].copy(), device=dev)  # noqa: E731
    rest = [k for k in props if k.startswith("f_rest_")]
    shN = g(*rest).reshape(n, 3, len(rest) // 3).transpose(1, 2)
    return dict(means=g("x", "y", "z"), quats=torch.nn.functional.normalize(g("rot_0", "rot_1", "rot_2", "rot_3"), dim=-1),
                scales=torch.exp(g("scale_0", "scale_1", "scale_2")), opacities=torch.sigmoid(g("opacity")[:, 0]),
                colors=torch.cat([g("f_dc_0", "f_dc_1", "f_dc_2")[:, None], shN], 1))


def dibujar_splat(S, T, K, W, H, sh=3):
    """Con ``sh`` = 0, solo el color que no depende del ángulo (sin brillos)."""
    rc, ra, *_ = rasterization_2dgs(means=S["means"], quats=S["quats"], scales=S["scales"], opacities=S["opacities"], colors=S["colors"][:, :(sh + 1) ** 2],
                                    viewmats=torch.linalg.inv(T)[None], Ks=K[None], width=W, height=H, sh_degree=sh, render_mode="RGB+ED",
                                    near_plane=0.05, far_plane=3.0, packed=False)
    return rc[0, ..., :3].clamp(0, 1), ra[0, ..., 0], rc[0, ..., 3]


class MallaTexturada:
    """La malla visual del USD (``visual.obj`` + ``textura.png``) dibujada por trazado de rayos, con la misma cámara."""

    def __init__(self, R: Path):
        m = o3d.io.read_triangle_mesh(str(R / "visual.obj"), enable_post_processing=False)
        self.uv = np.asarray(m.triangle_uvs).reshape(-1, 3, 2)
        self.tex = cv2.cvtColor(cv2.imread(str(R / "textura.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))

    def dibujar(self, T, K, W, H):
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(np.linalg.inv(T)), W, H)
        hit = self.scene.cast_rays(rays)
        th, pid, b = hit["t_hit"].numpy(), hit["primitive_ids"].numpy(), hit["primitive_uvs"].numpy()
        m = np.isfinite(th)
        img = np.ones((H, W, 3), np.float32)
        t, bu, bv = pid[m], b[m, 0], b[m, 1]
        uv = (1 - bu - bv)[:, None] * self.uv[t, 0] + bu[:, None] * self.uv[t, 1] + bv[:, None] * self.uv[t, 2]
        th_, tw_ = self.tex.shape[:2]
        x = np.clip(uv[:, 0] * (tw_ - 1), 0, tw_ - 1)
        y = np.clip((1 - uv[:, 1]) * (th_ - 1), 0, th_ - 1)
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        x1, y1 = np.minimum(x0 + 1, tw_ - 1), np.minimum(y0 + 1, th_ - 1)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        t_ = self.tex
        img[m] = (t_[y0, x0] * (1 - fx) + t_[y0, x1] * fx) * (1 - fy) + (t_[y1, x0] * (1 - fx) + t_[y1, x1] * fx) * fy
        return img, m


def silueta_color(p, i, col, W, H):
    """Silueta de la foto de una herramienta de un solo color (``contorno`` de herramientas.yaml), como en ``casco.py``: componentes de más de 150
    píxeles y poros de menos de 25 llenados. Los huecos de la jaula quedan como fondo."""
    im = cv2.resize(p.color_crudo(i), (W, H), interpolation=cv2.INTER_AREA)
    paper = np.array(p.meta["camara"].get("papel_bgr", [200] * 3), float)
    mf = color_mask(im, paper, col)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mf)
    mf = np.isin(lab, [k for k in range(1, n) if st[k, 4] > 150]).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - mf, connectivity=4)
    mf[np.isin(lab, [k for k in range(1, n) if st[k, 4] < 25])] = 1
    return mf > 0


def psnr(a, b, sel):
    if sel.sum() < 50:
        return None
    mse = float(((a - b) ** 2)[sel].mean())
    return round(10 * np.log10(1 / max(mse, 1e-10)), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tool_dir", type=Path)
    ap.add_argument("--refinado", type=Path, required=True)
    ap.add_argument("--splat", type=Path, required=True, help="carpeta con splat_herramienta.ply")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--herramienta", default=None, help="nombre en herramientas.yaml (por defecto, el de tool_dir)")
    ap.add_argument("--sobre-tablero-mm", type=float, default=3.0)
    ap.add_argument("--bajo-herramienta-mm", type=float, default=2.0)
    ap.add_argument("--margen-caja-m", type=float, default=0.03)
    ap.add_argument("--voxel-tsdf", type=float, default=0.0006)
    ap.add_argument("--tomas-tsdf", type=int, default=150)
    ap.add_argument("--ocluye-mm", type=float, default=10.0, help="como en splat.py")
    a = ap.parse_args()
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    nombre = a.herramienta or a.tool_dir.name
    ajustes = yaml.safe_load((HERE.parent / "capture" / "herramientas.yaml").read_text()).get(nombre, {})
    col = ajustes.get("contorno")
    modo = "color" if col and col.get("huecos") else "profundidad"

    pas, mesh, W, H, kd, L, rep = cargar_tomas(a.tool_dir, a.refinado, a.ocluye_mm / 1000)
    K = K_of(kd)
    Kt = torch.tensor(K, dtype=torch.float32, device=dev)
    S = leer_splat(a.splat / "splat_herramienta.ply")
    M = MallaTexturada(a.refinado)
    marcos = json.loads((a.refinado / "marcos.json").read_text())
    T_tool_A = np.array(marcos["T_herramienta_tableroA"])
    V = np.asarray(mesh.vertices)
    lo, hi = V.min(0) - a.margen_caja_m, V.max(0) + a.margen_caja_m
    # punto más bajo de la herramienta en el tablero de cada pasada (alto = -z del tablero)
    bajo = {}
    for p in pas:
        Tbt = np.linalg.inv(T_tool_A @ p.T_A)
        bajo[p.d.name] = float(np.percentile(-(V @ Tbt[2, :3] + Tbt[2, 3]), 0.5))
    frames = {(p.d.name, f["i"]): f for p in pas for f in p.frames}

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)

    filas, vistas = [], []
    test = [j for j, t in enumerate(L["test"]) if t]
    for j in test:
        p, i = L["ids"][j]
        T = L["Ts"][j].numpy().astype(np.float64)
        foto = L["imgs"][j].numpy().astype(np.float32) / 255
        valid = L["valid"][j].numpy()
        if modo == "color":
            foto_h = silueta_color(p, i, col, W, H)
            conocido = valid.copy()
            recuerdo = None
        else:
            d = profundidad_color(p, i)
            X = rays_cam * d[..., None]                                          # cámara de color
            Tbc = np.array(frames[(p.d.name, i)]["T_board_cam"])
            alto = -(X @ Tbc[2, :3] + Tbc[2, 3])
            Xt = X @ T[:3, :3].T + T[:3, 3]                                      # marco de la herramienta
            con_d = d > 0
            caja = con_d & np.all((Xt > lo) & (Xt < hi), -1)
            foto_h = caja & (alto > a.sobre_tablero_mm / 1000) & (alto > bajo[p.d.name] - a.bajo_herramienta_mm / 1000)
            # sin profundidad no se sabe (no cuenta); con profundidad y fuera de la caja, fondo
            conocido = valid & con_d
            recuerdo = None
            if col:
                im = cv2.resize(p.color_crudo(i), (W, H), interpolation=cv2.INTER_AREA)
                paper = np.array(p.meta["camara"].get("papel_bgr", [200] * 3), float)
                mc = (color_mask(im, paper, col) > 0) & con_d & valid
                mc = cv2.erode(mc.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0           # sin el borde
                if mc.sum() > 200:
                    recuerdo = float((foto_h & mc).sum() / mc.sum())
        Tt = torch.tensor(T, dtype=torch.float32, device=dev)
        with torch.no_grad():
            sc, sa, _ = dibujar_splat(S, Tt, Kt, W, H)
        sa = sa.cpu().numpy()
        s_img = (sc.cpu().numpy() + (1 - sa)[..., None]).clip(0, 1)
        s_h = sa > 0.5
        m_img, m_h = M.dibujar(T, K, W, H)
        fh = foto_h & conocido
        r = {"pasada": p.d.name, "foto": int(i)}
        for k, (img, sil) in {"splat": (s_img, s_h), "malla": (m_img, m_h)}.items():
            sil = sil & conocido
            r[f"iou_{k}"] = round(float((sil & fh).sum() / max(int((sil | fh).sum()), 1)), 4)
            r[f"psnr_{k}_en_foto_dB"] = psnr(img, foto, fh)
        comun = fh & s_h & m_h
        r["psnr_splat_comun_dB"], r["psnr_malla_comun_dB"] = psnr(s_img, foto, comun), psnr(m_img, foto, comun)
        with torch.no_grad():
            s0, a0, _ = dibujar_splat(S, Tt, Kt, W, H, sh=0)
        s0 = (s0.cpu().numpy() + (1 - a0.cpu().numpy())[..., None]).clip(0, 1)
        r["psnr_splat_sin_brillo_comun_dB"] = psnr(s0, foto, comun)
        # nitidez: energía del gradiente de la imagen dibujada sobre la de la foto, en la zona común (1 = igual de nítida)
        gr = lambda im: np.hypot(cv2.Sobel(cv2.cvtColor((im * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_32F, 1, 0),  # noqa: E731
                                 cv2.Sobel(cv2.cvtColor((im * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_32F, 0, 1))
        zi = cv2.erode(comun.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if zi.sum() > 200:
            gf = float(gr(foto)[zi].mean())
            r["nitidez_splat"], r["nitidez_malla"] = round(float(gr(s_img)[zi].mean()) / gf, 3), round(float(gr(m_img)[zi].mean()) / gf, 3)
        else:
            r["nitidez_splat"] = r["nitidez_malla"] = None
        r["iou_splat_malla"] = round(float((s_h & m_h & valid).sum() / max(int(((s_h | m_h) & valid).sum()), 1)), 4)
        r["recuerdo_en_color"] = None if recuerdo is None else round(recuerdo, 4)
        r["fraccion_sin_dato"] = round(float((valid & ~conocido & (s_h | m_h)).sum() / max(int(((s_h | m_h) & valid).sum()), 1)), 4)
        filas.append(r)
        r["fraccion_ignorada"] = round(float((~valid & (s_h | m_h)).sum() / max(int((s_h | m_h).sum()), 1)), 4)
        vistas.append((foto, foto_h, s_img, m_img, s_h | m_h, valid & ~conocido & (s_h | m_h), ~valid & (s_h | m_h)))
        print("TOMA " + json.dumps(r, ensure_ascii=False), flush=True)

    # --- lámina: tres tomas repartidas en las que la herramienta no toca el borde, recortadas a ella y llevadas al mismo tamaño
    def entera(u_):
        ys, xs = np.nonzero(u_)
        return len(ys) > 0 and ys.min() > 5 and xs.min() > 5 and ys.max() < H - 6 and xs.max() < W - 6
    ok = [k for k, v_ in enumerate(vistas) if entera(v_[4])] or list(range(len(vistas)))
    sel = [vistas[ok[k]] for k in np.linspace(0, len(ok) - 1, 3).round().astype(int)]
    TW, TH = 480, 400
    rows = []
    for foto, fh, s_img, m_img, u_, sin_dato, ignorado in sel:
        ys, xs = np.nonzero(u_)
        y0, y1, x0, x1 = max(ys.min() - 25, 0), min(ys.max() + 25, H), max(xs.min() - 25, 0), min(xs.max() + 25, W)
        f8 = (foto * 255).astype(np.uint8).copy()
        f8[sin_dato] = (0.5 * f8[sin_dato] + [128, 0, 128]).astype(np.uint8)
        f8[ignorado] = (0.4 * f8[ignorado] + [0, 90, 150]).astype(np.uint8)
        cs, _ = cv2.findContours(fh.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(f8, cs, -1, (0, 255, 0), 2)
        tiles = []
        for t in (f8[y0:y1, x0:x1], (s_img[y0:y1, x0:x1] * 255).astype(np.uint8), (m_img[y0:y1, x0:x1] * 255).astype(np.uint8)):
            e = min(TW / t.shape[1], TH / t.shape[0])
            t = cv2.resize(t, (max(int(t.shape[1] * e), 1), max(int(t.shape[0] * e), 1)), interpolation=cv2.INTER_AREA)
            c_ = np.full((TH, TW, 3), 255, np.uint8)
            oy, ox = (TH - t.shape[0]) // 2, (TW - t.shape[1]) // 2
            c_[oy:oy + t.shape[0], ox:ox + t.shape[1]] = t
            tiles.append(np.pad(c_, ((4, 4), (4, 4), (0, 0)), constant_values=255))
        rows.append(np.hstack(tiles))
    lam = np.vstack([np.full((58, rows[0].shape[1], 3), 255, np.uint8)] + rows)
    for k, t in enumerate(("foto", "splat", "malla actual")):
        cv2.putText(lam, t, (10 + k * (TW + 8), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(lam, "verde: silueta de la foto (%s); violeta: sin profundidad; azul: no se cuenta" % modo, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(a.out / "lamina.jpg"), cv2.cvtColor(lam, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # --- malla del splat: profundidades fundidas desde las tomas de entrenamiento
    train = [j for j, t in enumerate(L["test"]) if not t]
    train = [train[k] for k in np.linspace(0, len(train) - 1, min(a.tomas_tsdf, len(train))).round().astype(int)]
    vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=a.voxel_tsdf, sdf_trunc=5 * a.voxel_tsdf,
                                                       color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    intr = o3d.camera.PinholeCameraIntrinsic(W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    for j in train:
        T = L["Ts"][j].numpy().astype(np.float64)
        with torch.no_grad():
            sc, sa, sd = dibujar_splat(S, torch.tensor(T, dtype=torch.float32, device=dev), Kt, W, H)
        sa, sd = sa.cpu().numpy(), sd.cpu().numpy()
        dep = np.where(sa > 0.5, sd / np.maximum(sa, 1e-6), 0).astype(np.float32)
        rgb = (sc.cpu().numpy() / np.maximum(sa, 1e-6)[..., None]).clip(0, 1)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image((rgb * 255).astype(np.uint8)), o3d.geometry.Image(dep),
                                                                  depth_scale=1.0, depth_trunc=3.0, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, np.linalg.inv(T))
    ms = vol.extract_triangle_mesh()
    tri, n_tri, _ = ms.cluster_connected_triangles()
    tri, n_tri = np.asarray(tri), np.asarray(n_tri)
    ms.remove_triangles_by_mask(n_tri[tri] < 0.02 * n_tri.max())
    ms.remove_unreferenced_vertices()
    o3d.io.write_triangle_mesh(str(a.out / "malla_splat.ply"), ms)

    def dist(A, B, n=200000):
        sc_ = o3d.t.geometry.RaycastingScene()
        sc_.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(B))
        P = np.asarray(A.sample_points_uniformly(n).points, np.float32)
        return sc_.compute_distance(o3d.core.Tensor(P)).numpy() * 1000

    d_sm, d_ms = dist(ms, mesh), dist(mesh, ms)
    q = lambda x: {"mediana": round(float(np.median(x)), 3), "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 2)}  # noqa: E731
    ext = lambda m_: [round(float(x), 1) for x in (np.asarray(m_.vertices).max(0) - np.asarray(m_.vertices).min(0)) * 1000]  # noqa: E731

    med = lambda k: None if not [f[k] for f in filas if f[k] is not None] else round(float(np.median([f[k] for f in filas if f[k] is not None])), 4)  # noqa: E731
    mn = lambda k: None if not [f[k] for f in filas if f[k] is not None] else round(float(np.min([f[k] for f in filas if f[k] is not None])), 4)  # noqa: E731
    res = {"herramienta": nombre, "refinado": str(a.refinado), "silueta_de_la_foto": modo, "tomas_apartadas": len(filas),
           "iou_foto": {"splat": {"mediana": med("iou_splat"), "min": mn("iou_splat")}, "malla": {"mediana": med("iou_malla"), "min": mn("iou_malla")}},
           "psnr_en_silueta_foto_dB": {"splat": med("psnr_splat_en_foto_dB"), "malla": med("psnr_malla_en_foto_dB")},
           "psnr_zona_comun_dB": {"splat": med("psnr_splat_comun_dB"), "splat_sin_brillo": med("psnr_splat_sin_brillo_comun_dB"),
                                  "malla": med("psnr_malla_comun_dB")},
           "nitidez_sobre_foto": {"splat": med("nitidez_splat"), "malla": med("nitidez_malla")},
           "iou_splat_contra_malla": med("iou_splat_malla"), "recuerdo_silueta_profundidad_en_color": med("recuerdo_en_color"),
           "fraccion_sin_dato": med("fraccion_sin_dato"), "fraccion_ignorada": med("fraccion_ignorada"),
           "malla_del_splat": {"triangulos": len(ms.triangles), "a_la_malla_actual_mm": q(d_sm), "malla_actual_a_ella_mm": q(d_ms),
                               "caja_mm": ext(ms), "caja_malla_actual_mm": ext(mesh), "tomas_fundidas": len(train)},
           "cotas_mm_refinado": rep.get("cotas_mm"), "calibre_mm_refinado": rep.get("calibre_mm"), "args": {k: str(v) for k, v in vars(a).items()},
           "minutos": round((time.time() - t0) / 60, 2), "tomas": filas}
    (a.out / "comparacion.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("RESUMEN " + json.dumps({k: v for k, v in res.items() if k not in ("tomas", "args")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
