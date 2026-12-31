#!/usr/bin/env python3
"""Splat 2DGS (gsplat) de una herramienta escaneada, en el marco de la herramienta (el mismo del USD de ``refine.py``).

    python3 tools/scan/refine/splat.py datasets/scans/rociador --refinado datasets/scans/rociador/refinado

Usa las pasadas y los marcos que dejó ``refine.py``.
- La máscara de cada toma sale de proyectar ``malla.ply``. El splat aprende solo la herramienta.
- Se entrena sobre un fondo de color AL AZAR en cada paso: así las partes oscuras no pueden quedar transparentes. Con el
  fondo negro de F5, un splat transparente y uno negro daban la misma imagen, y los cuadros negros salían huecos.
- Supervisa con la profundidad medida y regulariza normales y distorsión.
- Las tomas 5, 15, 25… quedan fuera para medir.

Mide en esas tomas:
- IoU de la silueta del splat contra la máscara de la malla.
- PSNR dentro de la silueta.
- Opacidad del splat en los píxeles OSCUROS de la herramienta: la revisión de las zonas negras.

Escribe ``splat_herramienta.ply`` (formato 3DGS, escala 2 ≈ 0), ``splat.json`` y ``revision_splat.jpg`` (foto, splat sobre
blanco, splat sobre negro y opacidad).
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
from gsplat import rasterization_2dgs
from gsplat.strategy import DefaultStrategy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from refine import K_of, Pasada  # noqa: E402

dev = "cuda"


def profundidad_color(p, i):
    """La profundidad de la toma ``i`` vista desde la cámara de COLOR (z en metros, 0 = sin dato). Las imágenes de profundidad están en su propia
    cámara, corrida respecto de la de color ~0,6° y 2 mm (``correccion/extrinseca.json``, ``T_color_profundidad``): refine.py la usa con
    ``T_board_cam @ T_cd``. Aquí cada punto se lleva a la cámara de color y se vuelve a proyectar, con el más cercano por píxel."""
    d = p.depth(i)
    if np.allclose(p.T_cd, np.eye(4)):
        return d
    K = K_of(p.Kd)
    v, u = np.nonzero(d > 0)
    z = d[v, u]
    P = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1) @ p.T_cd[:3, :3].T + p.T_cd[:3, 3]
    uu = np.round(P[:, 0] / P[:, 2] * K[0, 0] + K[0, 2]).astype(np.int64)
    vv = np.round(P[:, 1] / P[:, 2] * K[1, 1] + K[1, 2]).astype(np.int64)
    h, w = d.shape
    ok = (uu >= 0) & (vv >= 0) & (uu < w) & (vv < h) & (P[:, 2] > 0)
    out = np.full(h * w, np.inf, np.float32)
    np.minimum.at(out, vv[ok] * w + uu[ok], P[ok, 2].astype(np.float32))
    out = out.reshape(h, w)
    out[~np.isfinite(out)] = 0
    # al volver a proyectar quedan grietas de un píxel: se llenan solo si los dos vecinos opuestos (izquierda y derecha, o arriba y abajo) tienen dato
    for ax in (1, 0):
        a_, b_ = np.roll(out, 1, ax), np.roll(out, -1, ax)
        g = (out == 0) & (a_ > 0) & (b_ > 0) & (np.abs(a_ - b_) < 0.005)
        out[g] = np.minimum(a_, b_)[g]
    return out


def cargar_tomas(tool: Path, R: Path, ocluye_m: float = 0.003):
    """Las tomas de las pasadas en el marco de la herramienta. Cada pasada se busca primero por su nombre en ``tool`` y, si no está, en la ruta
    de ``refinado.json``. -> (pasadas, malla, W, H, K, listas por toma: color RGB, profundidad, máscara de la malla, válido, T cámara->herramienta,
    de prueba, (pasada, índice de foto)), refinado.json."""
    rep_ref = json.loads((R / "refinado.json").read_text())
    marcos = json.loads((R / "marcos.json").read_text())
    T_tool_A = np.array(marcos["T_herramienta_tableroA"])
    rutas = [str(tool / Path(r).name) if (tool / Path(r).name).exists() else r for r in rep_ref.get("rutas_pasadas") or []] or [str(tool / n) for n in rep_ref["pasadas"]]
    solo = set(rep_ref.get("solo_forma", []))
    pas = []
    for r in rutas:
        p = Pasada(Path(r), Path(r).name in solo)
        p.T_A = np.array(marcos[f"T_tableroA_{p.d.name}"])
        fc = R / f"color_{p.d.name}.npy"                                  # la corrección de color de refine.py
        if fc.exists():
            p.mapa_color = np.load(fc).astype(np.float32)
        pas.append(p)
    mesh = o3d.io.read_triangle_mesh(str(R / "malla.ply"))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    kd = pas[0].Kd
    pz = pas[0].meta["pieza_union"]
    thick = rep_ref.get("espesor_pieza_mm", pz["thickness"] * 1000) / 1000
    h = (pz.get("size", 0.03) + 0.010) / 2 + 0.006                     # placa de 40 mm + 6 mm de margen
    corners_plate = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (0.006, -thick - 0.006)])
    plates = [T_tool_A @ p.T_A @ Tm for p in pas for Tm, _, _ in p.markers.values()]
    W, H = kd["w"], kd["h"]
    imgs, deps, masks, Ts, test, valid, ids = [], [], [], [], [], [], []
    k = 0
    for p in pas:
        if p.solo_forma:
            continue
        for fr in p.frames:
            T = T_tool_A @ p.T_A @ np.array(fr["T_board_cam"])               # cámara -> herramienta
            rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K_of(p.Kd)), o3d.core.Tensor(np.linalg.inv(T)), W, H)
            hit = scene.cast_rays(rays)
            th = hit["t_hit"].numpy()
            m = np.isfinite(th)
            r = rays.numpy()
            Tinv = np.linalg.inv(T)
            zm = np.where(m, (r[..., :3] + np.where(m, th, 0)[..., None] * r[..., 3:]) @ Tinv[2, :3] + Tinv[2, 3], np.inf)
            c = cv2.cvtColor(cv2.resize(p.color(fr["i"]), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            d = profundidad_color(p, fr["i"])
            # algo delante de la herramienta (el taco, la pieza, la mano): esos píxeles no se usan
            occ = m & (d > 0) & (d < zm - ocluye_m)
            ign = occ.astype(np.uint8)
            for Tm in plates:                                    # la placa de la pieza (y lo que la sujeta), proyectada
                Tcm = np.linalg.inv(T) @ Tm
                Pc = corners_plate @ Tcm[:3, :3].T + Tcm[:3, 3]
                if (Pc[:, 2] > 0.02).all():
                    uv = (Pc[:, :2] / Pc[:, 2:3]) * [kd["fx"], kd["fy"]] + [kd["cx"], kd["cy"]]
                    cv2.fillConvexPoly(ign, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
            ign = cv2.dilate(ign, np.ones((9, 9), np.uint8)).astype(bool)
            d[~cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = 0  # profundidad solo dentro (sin bordes)
            imgs.append(torch.from_numpy(c))
            deps.append(torch.from_numpy(d))
            masks.append(torch.from_numpy(m))
            valid.append(torch.from_numpy(~ign))
            Ts.append(torch.tensor(T, dtype=torch.float32))
            test.append(k % 10 == 5)
            ids.append((p, fr["i"]))
            k += 1
    return pas, mesh, W, H, kd, dict(imgs=imgs, deps=deps, masks=masks, valid=valid, Ts=Ts, test=test, ids=ids), rep_ref


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tool_dir")
    ap.add_argument("--refinado", required=True)
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--lambda-depth", type=float, default=20.0)
    ap.add_argument("--lambda-normal", type=float, default=0.05)
    ap.add_argument("--lambda-dist", type=float, default=100.0)
    ap.add_argument("--lambda-alpha", type=float, default=0.5, help="opacidad = máscara de la malla")
    ap.add_argument("--reg-start", type=int, default=1500)
    ap.add_argument("--max-scale", type=float, default=0.004)
    ap.add_argument("--max-init", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="carpeta de salida (por defecto, --refinado)")
    ap.add_argument("--ocluye-mm", type=float, default=3.0, help="un píxel con la profundidad medida más cerca que la malla por más que esto es de algo que la tapa "
                    "y no se usa (con la D435i real, el ruido de ±3–4 mm dejaba fuera ~30 %% del rociador: usar 10)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    R = Path(a.refinado)
    pas, mesh, W, H, kd, L, rep_ref = cargar_tomas(Path(a.tool_dir), R, a.ocluye_mm / 1000)
    imgs, deps, masks, valid, Ts, test = L["imgs"], L["deps"], L["masks"], L["valid"], L["Ts"], L["test"]
    Kt = torch.tensor(K_of(kd), dtype=torch.float32, device=dev)
    imgs = torch.stack(imgs).to(dev).float() / 255
    deps = torch.stack(deps).to(dev)
    masks = torch.stack(masks).to(dev)
    valid = torch.stack(valid).to(dev)
    Ts = torch.stack(Ts).to(dev)
    test = np.array(test)
    train = np.nonzero(~test)[0]
    print(f"[splat] {len(train)} tomas de entrenamiento, {test.sum()} de prueba", flush=True)

    P = np.asarray(mesh.vertices)
    C = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.full_like(P, 0.5)
    if len(P) > a.max_init:
        s = np.random.choice(len(P), a.max_init, replace=False)
        P, C = P[s], C[s]
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    dd = np.clip(np.asarray(pcd.compute_nearest_neighbor_distance()), 2e-4, 2e-3)
    N = len(P)
    inv_sig = lambda x: math.log(x / (1 - x))  # noqa: E731
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(P, dtype=torch.float32, device=dev)),
        "scales": torch.nn.Parameter(torch.log(torch.tensor(dd, dtype=torch.float32, device=dev))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=-1)),
        "opacities": torch.nn.Parameter(torch.full((N,), inv_sig(0.5), device=dev)),
        "sh0": torch.nn.Parameter(((torch.tensor(C, dtype=torch.float32, device=dev) - 0.5) / 0.28209479)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, 15, 3, device=dev))})
    lrs = {"means": 1.6e-4 * 0.3, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opt = {k_: torch.optim.Adam([{"params": params[k_], "lr": lrs[k_], "name": k_}], eps=1e-15) for k_ in params}
    sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / a.iters))
    strategy = DefaultStrategy(verbose=False, key_for_gradient="gradient_2dgs", refine_start_iter=500,
                               refine_stop_iter=int(a.iters * 0.6), grow_grad2d=0.0002, prune_opa=0.05,
                               reset_every=max(3000, int(a.iters * 0.6) - 1))      # sin reinicio de opacidad al final
    strategy.check_sanity(params, opt)
    state = strategy.initialize_state(scene_scale=0.3)

    def render(T, sh_deg=3, sel=None, colors=None):
        g = {k_: v if sel is None else v[sel] for k_, v in params.items()}
        col = torch.cat([g["sh0"], g["shN"]], 1) if colors is None else colors
        return rasterization_2dgs(means=g["means"], quats=g["quats"], scales=torch.exp(g["scales"]),
                                  opacities=torch.sigmoid(g["opacities"]), colors=col, viewmats=torch.linalg.inv(T),
                                  Ks=Kt[None].repeat(len(T), 1, 1), width=W, height=H,
                                  sh_degree=sh_deg if colors is None else None, render_mode="RGB+ED", distloss=True,
                                  near_plane=0.05, far_plane=3.0, packed=False, absgrad=False)

    log = []
    for step in range(a.iters):
        j = int(np.random.choice(train))
        rc, ra, rn, sn, rd, rm, info = render(Ts[j:j + 1], min(3, step // 1000))
        bg = torch.rand(3, device=dev)                                         # fondo al azar: lo oscuro debe ser opaco
        alpha = ra[0, ..., 0]
        pred = rc[0, ..., :3] + (1 - alpha)[..., None] * bg
        m = masks[j]
        tgt = torch.where(m[..., None], imgs[j], bg.expand_as(imgs[j]))
        v = valid[j]
        l_rgb = (pred - tgt).abs()[v].mean()
        l_a = (alpha - m.float()).abs()[v].mean()
        dm = deps[j]
        vd = dm > 0
        l_d = (rc[0, ..., 3] - dm).abs()[vd].mean() if vd.any() else torch.zeros((), device=dev)
        if step > a.reg_start:
            l_n = (1 - (rn[0] * sn.reshape(H, W, 3) * ra[0].detach()).sum(-1))[m & (alpha > 0.5)].mean()
            l_dist = rd[0, ..., 0][m].mean()
        else:
            l_n = l_dist = torch.zeros((), device=dev)
        loss = l_rgb + a.lambda_alpha * l_a + a.lambda_depth * l_d + a.lambda_normal * l_n + a.lambda_dist * l_dist
        strategy.step_pre_backward(params, opt, state, step, info)
        loss.backward()
        for o in opt.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params, opt, state, step, info, packed=False)
        with torch.no_grad():
            params["scales"].data.clamp_(max=math.log(a.max_scale))
        if step % 1000 == 0 or step == a.iters - 1:
            e = {"paso": step, "gaussianas": len(params["means"]), "l_rgb": round(l_rgb.item(), 4), "l_alfa": round(l_a.item(), 4),
                 "l_prof_mm": round(l_d.item() * 1000, 3), "min": round((time.time() - t0) / 60, 2)}
            log.append(e)
            print("LOG " + json.dumps(e), flush=True)

    # --- medir en las tomas de prueba
    ious, psn, a_dark, a_all = [], [], [], []
    panels = []
    with torch.no_grad():
        for j in np.nonzero(test)[0]:
            rc, ra, *_ = render(Ts[j:j + 1])
            alpha = ra[0, ..., 0]
            v = valid[j]
            m = masks[j] & v
            sil = (alpha > 0.5) & v
            ious.append(float((sil & m).sum() / max(int((sil | m).sum()), 1)))
            pw = (rc[0, ..., :3] + (1 - alpha)[..., None]).clamp(0, 1)            # sobre blanco
            mse = ((pw - imgs[j]) ** 2)[m].mean()
            psn.append(float(10 * torch.log10(1 / mse.clamp_min(1e-10))))
            lum = imgs[j].mean(-1)
            dark = m & (lum < 0.15)                    # oscuros de la herramienta (sin lo que la tapa)
            if dark.sum() > 50:
                a_dark.append(float(alpha[dark].median()))
            a_all.append(float(alpha[m].median()))
            if len(panels) < 3:
                pb = rc[0, ..., :3].clamp(0, 1)                                       # sobre negro
                av = alpha[..., None].expand(-1, -1, 3)
                row = torch.cat([imgs[j], pw, pb, av], 1)
                panels.append((row.cpu().numpy() * 255).astype(np.uint8))
    out = Path(a.out) if a.out else R
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "revision_splat.jpg"), cv2.cvtColor(cv2.resize(np.vstack(panels), None, fx=0.5, fy=0.5), cv2.COLOR_RGB2BGR))
    with torch.no_grad():
        Pm = params["means"].cpu().numpy()
        S = params["scales"].cpu().numpy().copy()
        S[:, 2] = math.log(1e-7)
        Q = torch.nn.functional.normalize(params["quats"], dim=-1).cpu().numpy()
        O = params["opacities"].cpu().numpy()
        F0 = params["sh0"][:, 0].cpu().numpy()
        FR = params["shN"].transpose(1, 2).reshape(len(Pm), -1).cpu().numpy()
    props = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(FR.shape[1])]
             + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    arr = np.concatenate([Pm, np.zeros_like(Pm), F0, FR, O[:, None], S, Q], 1).astype("<f4")
    with open(out / "splat_herramienta.ply", "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(Pm)
                 + "".join("property float %s\n" % p for p in props) + "end_header\n").encode())
        f.write(arr.tobytes())
    med = lambda x: round(float(np.median(x)), 4) if len(x) else None  # noqa: E731
    res = {"tomas_entrenamiento": int(len(train)), "tomas_prueba": int(test.sum()), "gaussianas": len(Pm),
           "iou_silueta": {"mediana": med(ious), "min": round(min(ious), 4)},
           "psnr_en_silueta_dB": {"mediana": round(float(np.median(psn)), 2), "min": round(min(psn), 2)},
           "opacidad_en_silueta_mediana": med(a_all), "opacidad_en_pixeles_oscuros_mediana": med(a_dark),
           "tomas_con_zonas_oscuras": len(a_dark), "minutos": round((time.time() - t0) / 60, 2),
           "gpu_pico_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "args": vars(a), "log": log}
    (out / "splat.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("SPLAT " + json.dumps({k_: v for k_, v in res.items() if k_ not in ("log", "args")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
