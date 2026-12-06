#!/usr/bin/env python3
"""Funciones puras del dataset de entrenamiento único (v8 + v9 + Free-Drive), sin E/S pesada.

Las usan ``build_combined_training_set.py`` (armado), ``analyze_combined_dataset.py`` (evaluación) y
``tests/test_combined_dataset.py``:

* altura de la herramienta medida con la PROFUNDIDAD (``tool_height_from_depth``): no depende de la pose;
* particiones de validación estratificadas y reproducibles;
* límites de alcance (puente y relajados) en versión vectorizada, comprobada contra ``ReachLimit``/``WorkspaceLimits``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS = REPO / "visuomotor_bringup/config/xarm5/geometry_targets_params.yaml"
DEFAULT_BRIDGE = REPO / "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml"
DEFAULT_RELAXED = REPO / "visuomotor_bringup/config/xarm5/xarm5_dataset_audit_relaxed.yaml"
STRAIGHT_ELBOW_M = 0.6406   # alcance máximo hombro-muñeca del xArm5 (codo recto)


# --------------------------------------------------------------------------- cámara
def k256_from_k640(k9, width: int, height: int, size: int = 256) -> list[float]:
    """K 3x3 (fila por fila, 9 valores) de la imagen ``width x height`` llevada a ``size x size`` (centro de píxel)."""
    fx, cx, fy, cy = k9[0], k9[2], k9[4], k9[5]
    sx, sy = size / width, size / height
    return [fx * sx, 0.0, (cx + 0.5) * sx - 0.5, 0.0, fy * sy, (cy + 0.5) * sy - 0.5, 0.0, 0.0, 1.0]


def intr_from_k9(k9) -> tuple[float, float, float, float]:
    """(fx, fy, cx, cy) de una K de 9 valores."""
    return float(k9[0]), float(k9[4]), float(k9[2]), float(k9[5])


# --------------------------------------------------------------------------- altura de la herramienta (profundidad)
def backproject_np(depth_m: np.ndarray, intr) -> tuple[np.ndarray, np.ndarray]:
    """(S, S) metros (0 = sin dato) -> (S*S, 3) en el marco óptico y máscara válida; píxel i = (u = i % S, v = i // S)."""
    fx, fy, cx, cy = intr
    s = depth_m.shape[0]
    v, u = np.mgrid[0:s, 0:depth_m.shape[1]]
    z = depth_m.astype(np.float64)
    pts = np.stack(((u - cx) / fx * z, (v - cy) / fy * z, z), axis=-1).reshape(-1, 3)
    return pts, (z > 0).reshape(-1)


def ransac_plane_np(points: np.ndarray, threshold: float, iterations: int, rng: np.random.Generator,
                    refit_iters: int = 2):
    """Plano dominante ``n·x = h`` (h > 0: la cámara en el origen queda del lado ``n·x < h``). Devuelve (n, h, inliers)
    o None. RANSAC con ``iterations`` ternas y reajuste por mínimos cuadrados (SVD) sobre los inliers."""
    n_pts = len(points)
    if n_pts < 3:
        return None
    tri = rng.integers(0, n_pts, (iterations, 3))
    p0, p1, p2 = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    ln = np.linalg.norm(nrm, axis=1)
    good = ln > 1e-9
    if not good.any():
        return None
    nrm = nrm[good] / ln[good, None]
    h = (nrm * p0[good]).sum(1)
    score = (np.abs(points @ nrm.T - h[None, :]) < threshold).sum(0)
    j = int(np.argmax(score))
    nv, hv = nrm[j], float(h[j])
    inl = np.abs(points @ nv - hv) < threshold
    for _ in range(refit_iters):
        if inl.sum() < 3:
            break
        cen = points[inl].mean(0)
        _, _, vt = np.linalg.svd(points[inl] - cen, full_matrices=False)
        nv = vt[-1]
        hv = float(nv @ cen)
        inl = np.abs(points @ nv - hv) < threshold
    if hv < 0:
        nv, hv = -nv, -hv
    return nv, hv, int(inl.sum())


def tool_height_frame(depth_u16: np.ndarray, intr, g: dict, depth_corr: float, unit_m: float,
                      rng: np.random.Generator) -> dict | None:
    """Altura de la herramienta sobre la mesa en UN cuadro, desde la profundidad (marco de la cámara, sin pose).

    ``g`` = sección ``geometry_targets`` del YAML (``camera_range_m``, ``ransac_inlier_threshold_m``, ``fg_*``,
    ``sigma_ref_m``, ``z_ref_m`` y ``tool_height``). Devuelve None si no hay plano o primer plano suficientes.
    """
    th = g["tool_height"]
    depth_m = depth_u16.astype(np.float64) * (unit_m * depth_corr)
    cmin, cmax = g["camera_range_m"]
    depth_m = np.where((depth_m >= cmin) & (depth_m <= cmax), depth_m, 0.0)
    pts, valid = backproject_np(depth_m, intr)
    pts = pts[valid]
    if len(pts) < max(int(th["min_fg_points"]), 3):
        return None
    cap = int(th["max_ransac_points"])
    sub = pts if len(pts) <= cap else pts[rng.choice(len(pts), cap, replace=False)]
    plane = ransac_plane_np(sub, float(g["ransac_inlier_threshold_m"]), int(th["ransac_iterations"]), rng)
    if plane is None:
        return None
    n, h, inl = plane
    if inl < float(th["min_plane_inlier_fraction"]) * len(sub):
        return None
    height = h - pts @ n                                               # + = del lado de la cámara
    z = pts[:, 2]
    sigma = float(g["sigma_ref_m"]) * (z / float(g["z_ref_m"])) ** 2   # ruido de profundidad ~ z^2
    h_fg = np.maximum(float(g["fg_sigma_k"]) * sigma, float(g["fg_min_height_m"]))
    fg = np.flatnonzero(height > h_fg)
    nb = int(g["fg_min_neighbors"])
    if nb > 0 and len(fg) > nb:
        from scipy.spatial import cKDTree
        tree = cKDTree(pts[fg])
        cnt = tree.query_ball_point(pts[fg], float(g["fg_radius_m"]), return_length=True) - 1
        fg = fg[cnt >= nb]
    if len(fg) < int(th["min_fg_points"]):
        return None
    return {"height_m": float(np.median(height[fg])), "cam_to_tool_m": float(np.median(z[fg])),
            "n_fg": int(len(fg)), "plane_inliers": int(inl), "plane_dist_m": float(h)}


def tool_height_from_depth(depth: np.ndarray, intr, g: dict, depth_corr: float, unit_m: float, seed: int = 0) -> dict:
    """Altura de la herramienta de un episodio: ``depth`` (T, S, S) uint16.

    Toma los últimos ``n_frames`` cuadros con profundidad válida de los últimos ``final_window_frames`` (cuadro válido =
    al menos ``min_valid_pixel_fraction`` de píxeles con dato), mide cada uno con ``tool_height_frame`` y devuelve la
    mediana entre cuadros con su dispersión (rango intercuartil) como calidad. ``method`` = ``depth_plane_ransac`` o
    ``none`` (sin cuadros útiles; las alturas quedan en None).
    """
    th = g["tool_height"]
    t_len = depth.shape[0]
    lo = max(0, t_len - int(th["final_window_frames"]))
    frac = np.array([float((np.asarray(depth[i]) > 0).mean()) for i in range(lo, t_len)])
    cand = [lo + i for i in np.flatnonzero(frac >= float(th["min_valid_pixel_fraction"]))][-int(th["n_frames"]):]
    res = []
    for i in cand:
        r = tool_height_frame(np.asarray(depth[i]), intr, g, depth_corr, unit_m,
                              np.random.default_rng([int(seed), int(i)]))
        if r is not None:
            res.append((i, r))
    out = {"method": "none", "tool_height_m": None, "tool_height_iqr_m": None, "final_cam_to_tool_m": None,
           "frames_used": [i for i, _ in res], "frames_candidate": [int(i) for i in cand]}
    if len(res) < int(th["min_frames"]):
        return out
    hs = np.array([r["height_m"] for _, r in res])
    out.update(method="depth_plane_ransac", tool_height_m=float(np.median(hs)),
               tool_height_iqr_m=float(np.percentile(hs, 75) - np.percentile(hs, 25)),
               final_cam_to_tool_m=float(np.median([r["cam_to_tool_m"] for _, r in res])),
               plane_dist_m=float(np.median([r["plane_dist_m"] for _, r in res])))
    return out


# --------------------------------------------------------------------------- altura de la herramienta, método DIFERENCIAL
def _valid_frames(depth, idx, min_fraction: float) -> list[int]:
    return [i for i in idx if float((np.asarray(depth[i]) > 0).mean()) >= min_fraction]


def table_z_start(depth, cam_poses: np.ndarray, intr, g: dict, depth_corr: float, unit_m: float, seed: int = 0) -> dict:
    """Altura de la mesa en ``link_base`` con los PRIMEROS cuadros del episodio (la cámara mira la mesa desde lejos y
    la mesa domina): RANSAC del plano en el marco de la cámara, z de los inliers en la base (mediana por cuadro) y
    mediana entre cuadros. ``z_table_m`` es None si hay menos de ``min_frames`` cuadros útiles."""
    th = g["tool_height"]
    cmin, cmax = g["camera_range_m"]
    idx = _valid_frames(depth, range(0, min(int(th["table_start_frames"]), depth.shape[0])),
                        float(th["min_valid_pixel_fraction"]))
    zs = []
    for i in idx:
        d = np.asarray(depth[i]).astype(np.float64) * (unit_m * depth_corr)
        d = np.where((d >= cmin) & (d <= cmax), d, 0.0)
        pts, valid = backproject_np(d, intr)
        pts = pts[valid]
        if len(pts) < 100:
            continue
        rng = np.random.default_rng([int(seed), int(i), 7])
        cap = int(th["max_ransac_points"])
        sub = pts if len(pts) <= cap else pts[rng.choice(len(pts), cap, replace=False)]
        plane = ransac_plane_np(sub, float(g["ransac_inlier_threshold_m"]), int(th["ransac_iterations"]), rng)
        if plane is None or plane[2] < float(th["min_plane_inlier_fraction"]) * len(sub):
            continue
        n, h, _ = plane
        inl = pts[np.abs(pts @ n - h) < float(g["ransac_inlier_threshold_m"])]
        T = cam_poses[i]
        zs.append(float(np.median(inl @ T[2, :3] + T[2, 3])))     # z en la base de los inliers
    out = {"z_table_m": None, "frames_used": [int(i) for i in idx], "z_table_iqr_m": None}
    if len(zs) >= int(th["min_frames"]):
        out.update(z_table_m=float(np.median(zs)), z_table_iqr_m=float(np.percentile(zs, 75) - np.percentile(zs, 25)))
    return out


def tool_height_differential(depth, cam_poses: np.ndarray, intr, g: dict, depth_corr: float, unit_m: float,
                             z_table_m: float | None, seed: int = 0) -> dict:
    """Altura de la herramienta como DIFERENCIA de z en ``link_base``: z_herramienta - z_mesa.

    En los últimos ``n_frames`` cuadros válidos de la ventana final toma los puntos de una ventana central
    (``window_fraction`` x ``window_fraction`` alrededor del punto principal) a más de ``tool_min_above_table_m`` sobre
    ``z_table_m``; si hay menos de ``min_fg_points``, repite con el umbral de ruido h_fg(z) (herramienta apoyada en la
    mesa, más baja que el umbral). z_herramienta = mediana de la z de esos puntos, y entre cuadros. Los dos términos salen
    de la misma cadena de poses: un sesgo constante por episodio (+22 mm de v8) se cancela. No depende de que la mesa
    domine el RANSAC cuando la herramienta ocupa gran parte de la imagen. ``cam_to_tool_m`` = z óptica mediana de esos puntos.
    """
    th = g["tool_height"]
    t_len = depth.shape[0]
    out = {"z_tool_m": None, "tool_height_m": None, "tool_height_iqr_m": None, "cam_to_tool_m": None, "n_tool_points": 0,
           "threshold_m": None, "frames_used": []}
    if z_table_m is None:
        return out
    cmin, cmax = g["camera_range_m"]
    lo = max(0, t_len - int(th["final_window_frames"]))
    cand = _valid_frames(depth, range(lo, t_len), float(th["min_valid_pixel_fraction"]))[-int(th["n_frames"]):]
    fx, fy, cx, cy = intr
    s = depth.shape[1]
    half = 0.5 * float(th["window_fraction"]) * s
    u0, u1 = int(max(0, round(cx - half))), int(min(s, round(cx + half)))
    v0, v1 = int(max(0, round(cy - half))), int(min(s, round(cy + half)))
    res = []
    for i in cand:
        d = np.asarray(depth[i]).astype(np.float64) * (unit_m * depth_corr)
        d = np.where((d >= cmin) & (d <= cmax), d, 0.0)
        pts, valid = backproject_np(d, intr)
        m = np.zeros((s, s), bool)
        m[v0:v1, u0:u1] = True
        sel = pts[valid & m.reshape(-1)]
        if len(sel) == 0:
            continue
        T = cam_poses[i]
        zb = sel @ T[2, :3] + T[2, 3]
        above = zb - z_table_m
        for thr in (float(th["tool_min_above_table_m"]), None):
            if thr is None:             # umbral de ruido (herramienta apoyada en la mesa)
                sigma = float(g["sigma_ref_m"]) * (sel[:, 2] / float(g["z_ref_m"])) ** 2
                thr_v = np.maximum(float(g["fg_sigma_k"]) * sigma, float(g["fg_min_height_m"]))
            else:
                thr_v = thr
            keep = above > thr_v
            if keep.sum() >= int(th["min_fg_points"]):
                res.append((i, float(np.median(zb[keep])), float(np.median(sel[keep, 2])), int(keep.sum()),
                            thr if thr is not None else float(np.median(thr_v))))
                break
    if len(res) < int(th["min_frames"]):
        out["frames_used"] = [r[0] for r in res]
        return out
    zt = np.array([r[1] for r in res])
    out.update(z_tool_m=float(np.median(zt)), tool_height_m=float(np.median(zt) - z_table_m),
               tool_height_iqr_m=float(np.percentile(zt, 75) - np.percentile(zt, 25)),
               cam_to_tool_m=float(np.median([r[2] for r in res])), n_tool_points=int(np.median([r[3] for r in res])),
               threshold_m=float(np.median([r[4] for r in res])), frames_used=[r[0] for r in res])
    return out


# --------------------------------------------------------------------------- mesa elevada (plataforma)
def yellow_mask(rgb: np.ndarray, cfg: dict) -> np.ndarray:
    """Píxeles amarillos (frente de la base Husky) en HSV de OpenCV, solo en la franja inferior ``bottom_fraction``."""
    import cv2
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    lo, hi = np.asarray(cfg["hsv_lower"]), np.asarray(cfg["hsv_upper"])
    m = np.all((hsv >= lo) & (hsv <= hi), axis=-1)
    m[: int(round((1.0 - float(cfg["bottom_fraction"])) * rgb.shape[0]))] = False
    return m


def support_edge_frame(rgb: np.ndarray, depth_u16: np.ndarray, intr, g: dict, depth_corr: float, unit_m: float,
                       rng: np.random.Generator, cam_pose: np.ndarray | None = None) -> dict | None:
    """Borde superior del panel amarillo de la base respecto del plano de la mesa, en UN cuadro (sin pose).

    Plano de la mesa por RANSAC con la parte SUPERIOR de la imagen; altura firmada de cada punto amarillo = distancia a
    ese plano a lo largo de su normal (+ hacia la cámara); borde superior = percentil ``edge_percentile`` de esas alturas.
    Con la mesa sin elevar da ~-2 a -4 cm; elevada ~-12 a -14 cm (la base no se mueve, la mesa sube). Con ``cam_pose``
    (T_base_óptico) devuelve además la z del borde en ``link_base`` (mismo percentil de la z de los puntos amarillos).
    Devuelve None si hay pocos puntos amarillos con profundidad o no hay plano.
    """
    cfg = g["support_raise"]
    th = g["tool_height"]
    h_img, w_img = depth_u16.shape
    if rgb.shape[:2] != depth_u16.shape:
        raise ValueError(f"imagen {rgb.shape[:2]} y profundidad {depth_u16.shape} deben estar alineadas")
    d = depth_u16.astype(np.float64) * (unit_m * depth_corr)
    cmin, cmax = g["camera_range_m"]
    d = np.where((d >= cmin) & (d <= cmax), d, 0.0)
    pts, valid = backproject_np(d, intr)
    rows = np.repeat(np.arange(h_img), w_img)
    top = valid & (rows < int(round((1.0 - float(cfg["bottom_fraction"])) * h_img)))
    ym = yellow_mask(rgb, cfg).reshape(-1) & valid
    if ym.sum() < float(cfg["min_yellow_fraction"]) * h_img * w_img or top.sum() < 200:
        return None
    sub = pts[top]
    cap = int(th["max_ransac_points"])
    if len(sub) > cap:
        sub = sub[rng.choice(len(sub), cap, replace=False)]
    plane = ransac_plane_np(sub, float(g["ransac_inlier_threshold_m"]), int(th["ransac_iterations"]), rng)
    if plane is None or plane[2] < float(th["min_plane_inlier_fraction"]) * len(sub):
        return None
    n, h, _ = plane
    yp = pts[ym]
    q = float(cfg["edge_percentile"])
    out = {"edge_height_m": float(np.percentile(h - yp @ n, q)), "n_yellow": int(ym.sum()), "edge_z_base_m": None}
    if cam_pose is not None:
        out["edge_z_base_m"] = float(np.percentile(yp @ cam_pose[2, :3] + cam_pose[2, 3], q))
    return out


def support_edge_episode(rgbs, depths, intr, g: dict, depth_corr: float, unit_m: float, cam_poses=None, seed: int = 0) -> dict:
    """Mediana del borde amarillo en los primeros ``n_frames`` cuadros con profundidad (``rgbs[i]``, ``depths[i]``)."""
    cfg = g["support_raise"]
    res = []
    for i in range(min(int(cfg["n_frames"]), len(depths))):
        dpt = np.asarray(depths[i])
        if (dpt > 0).mean() < float(g["tool_height"]["min_valid_pixel_fraction"]):
            continue
        r = support_edge_frame(np.asarray(rgbs[i]), dpt, intr, g, depth_corr, unit_m, np.random.default_rng([int(seed), i, 11]),
                               None if cam_poses is None else np.asarray(cam_poses[i], dtype=np.float64))
        if r is not None:
            res.append(r)
    out = {"edge_height_m": None, "edge_z_base_m": None, "frames_used": len(res), "n_yellow": 0}
    if len(res) >= int(cfg["min_frames"]):
        out["edge_height_m"] = float(np.median([r["edge_height_m"] for r in res]))
        out["n_yellow"] = int(np.median([r["n_yellow"] for r in res]))
        zs = [r["edge_z_base_m"] for r in res if r["edge_z_base_m"] is not None]
        out["edge_z_base_m"] = float(np.median(zs)) if zs else None
    return out


def classify_edge(edge_height_m: float | None, cfg: dict) -> bool | None:
    """Mesa elevada si el borde amarillo queda a más de ``edge_threshold_m`` por debajo del plano (más negativo).
    None (sin decidir: se completa con los vecinos en el tiempo) si no hay medida, si queda fuera del rango físico
    ``edge_valid_range_m`` (plano mal ajustado o amarillo mal visto) o dentro de la banda ambigua ``edge_undecided_band_m``."""
    if edge_height_m is None:
        return None
    lo, hi = cfg["edge_valid_range_m"]
    b0, b1 = cfg["edge_undecided_band_m"]
    if not lo <= edge_height_m <= hi or b0 <= edge_height_m <= b1:
        return None
    return bool(edge_height_m < float(cfg["edge_threshold_m"]))


def resolve_with_neighbors(order: list, flags: dict) -> tuple[dict, dict]:
    """Completa los episodios sin detección con sus vecinos en el tiempo. ``order``: nombres en orden temporal;
    ``flags``: {nombre: True/False/None}. Un hueco toma el valor de sus vecinos con dato si coinciden; si no, el del
    anterior (o el del siguiente si no hay anterior). Devuelve (flags resueltos, método por episodio)."""
    out, how = dict(flags), {k: ("detector" if v is not None else None) for k, v in flags.items()}
    for i, k in enumerate(order):
        if flags[k] is not None:
            continue
        prev = next((flags[order[j]] for j in range(i - 1, -1, -1) if flags[order[j]] is not None), None)
        nxt = next((flags[order[j]] for j in range(i + 1, len(order)) if flags[order[j]] is not None), None)
        if prev is None and nxt is None:
            out[k], how[k] = None, "none"
        else:
            out[k] = prev if (prev is not None and (nxt is None or prev == nxt)) else (prev if prev is not None else nxt)
            how[k] = "temporal_neighbors"
    return out, how


def raised_blocks(order: list, flags: dict) -> list[tuple[int, int]]:
    """Bloques contiguos (índices inclusivos en ``order``) de episodios con ``flags[k] is True``."""
    blocks, start = [], None
    for i, k in enumerate(order):
        if flags.get(k):
            start = i if start is None else start
        elif start is not None:
            blocks.append((start, i - 1))
            start = None
    if start is not None:
        blocks.append((start, len(order) - 1))
    return blocks


# --------------------------------------------------------------------------- particiones de validación
def terciles(values) -> np.ndarray:
    """Etiqueta 0/1/2 por tercil (bordes en los percentiles 33,3 y 66,7 de los valores finitos); -1 si no hay valor."""
    v = np.asarray([np.nan if x is None else x for x in values], dtype=np.float64)
    fin = np.isfinite(v)
    if not fin.any():
        return np.full(len(v), -1)
    e1, e2 = np.percentile(v[fin], [100 / 3, 200 / 3])
    lab = np.where(v <= e1, 0, np.where(v <= e2, 1, 2))
    return np.where(fin, lab, -1)


def final_zone(xy: np.ndarray) -> list[str]:
    """Zona final (x, y) de cada episodio: 2x2 por las medianas de x e y de las posiciones finales."""
    xy = np.asarray(xy, dtype=np.float64)
    mx, my = np.median(xy[:, 0]), np.median(xy[:, 1])
    return [f"x{int(p[0] >= mx)}y{int(p[1] >= my)}" for p in xy]


def pick_validation(strata: dict, fraction: float, seed: int, mode: str = "total", min_one_if_ge: int = 0) -> list[str]:
    """Elige episodios de validación estratificando. ``strata``: {clave: [nombres]}.

    * ``mode="total"``: total = round(fraction * N) repartido en proporción al tamaño (mayor resto), mínimo 0 y sin
      vaciar un estrato; dentro de cada estrato elige con ``default_rng(seed)`` sobre los nombres ordenados.
    * ``mode="per_stratum"``: round(fraction * n) por estrato y, si el estrato tiene >= ``min_one_if_ge`` episodios
      (y ``min_one_if_ge > 0``), al menos 1; nunca todos.
    Reproducible: mismas entradas y semilla, misma lista (ordenada por nombre).
    """
    rng = np.random.default_rng(int(seed))
    keys = sorted(strata, key=str)
    sizes = {k: len(strata[k]) for k in keys}
    alloc = {}
    if mode == "total":
        total = sum(sizes.values())
        want = int(round(fraction * total))
        raw = {k: fraction * sizes[k] for k in keys}
        alloc = {k: min(int(math.floor(raw[k])), max(sizes[k] - 1, 0)) for k in keys}
        rest = want - sum(alloc.values())
        order = sorted(keys, key=lambda k: (-(raw[k] - math.floor(raw[k])), str(k)))
        for k in order:
            if rest <= 0:
                break
            if alloc[k] < max(sizes[k] - 1, 0):
                alloc[k] += 1
                rest -= 1
    elif mode == "per_stratum":
        for k in keys:
            n = int(round(fraction * sizes[k]))
            if min_one_if_ge > 0 and sizes[k] >= min_one_if_ge:
                n = max(n, 1)
            alloc[k] = min(n, max(sizes[k] - 1, 0))
    else:
        raise ValueError(f"mode desconocido: {mode}")
    val = []
    for k in keys:
        names = sorted(strata[k], key=_nat_key)
        if alloc[k] > 0:
            idx = rng.choice(len(names), alloc[k], replace=False)
            val += [names[i] for i in sorted(idx)]
    return sorted(val, key=_nat_key)


def _nat_key(name: str):
    tail = str(name).split("_")[-1]
    return (0, int(tail), str(name)) if tail.isdigit() else (1, 0, str(name))


# --------------------------------------------------------------------------- alcance (vectorizado)
@dataclass
class AuditLimits:
    """Límites de alcance de una auditoría: la misma caja y ``ReachLimit`` del puente, con otros valores."""

    name: str
    x: tuple
    y: tuple
    z: tuple
    min_radius_xy: float
    max_radius_xy: float
    shoulder: np.ndarray
    wrist_offset: np.ndarray
    max_reach: float
    min_reach: float
    straight_elbow: float

    def as_dict(self) -> dict:
        return {"name": self.name, "x_m": list(self.x), "y_m": list(self.y), "z_m": list(self.z),
                "radius_xy_m": [self.min_radius_xy, self.max_radius_xy], "max_reach_m": self.max_reach,
                "min_reach_m": self.min_reach, "straight_elbow_m": self.straight_elbow}


def load_limits(path, name: str | None = None, straight_elbow_m: float = STRAIGHT_ELBOW_M) -> AuditLimits:
    """Límites desde ``xarm5_real_params.yaml`` (puente) o ``xarm5_dataset_audit_relaxed.yaml`` (mismo esquema de claves)."""
    d = yaml.safe_load(Path(path).read_text())

    def find(o):
        if isinstance(o, dict):
            if "workspace_x_min" in o:
                return o
            for v in o.values():
                r = find(v)
                if r:
                    return r
        return None
    b = find(d)
    if b is None:
        raise ValueError(f"{path}: no tiene workspace_x_min")
    return AuditLimits(
        name or Path(path).stem, (b["workspace_x_min"], b["workspace_x_max"]), (b["workspace_y_min"], b["workspace_y_max"]),
        (b["workspace_z_min"], b["workspace_z_max"]), float(b["workspace_min_radius_xy"]),
        float(b["workspace_max_radius_xy"]), np.asarray(b["workspace_shoulder_xyz_m"], dtype=np.float64),
        np.asarray(b["workspace_wrist_offset_m"], dtype=np.float64), float(b["workspace_max_reach_m"]),
        float(b["workspace_min_reach_m"]), float(b.get("straight_elbow_m", straight_elbow_m)))


def quat_to_rot_batch(q: np.ndarray) -> np.ndarray:
    """(N, 4) xyzw -> (N, 3, 3) (normaliza)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    x, y, z, w = q.T
    r = np.empty((len(q), 3, 3))
    r[:, 0] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1)
    r[:, 1] = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1)
    r[:, 2] = np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)
    return r


def arm_pitch_batch(q: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Inclinación en el plano del brazo (como ``arm_plane_params``) para N poses."""
    r = quat_to_rot_batch(q)
    c, s = np.cos(-azimuth), np.sin(-azimuth)
    sx = c * (r[:, 0, 2] * -1.0) - s * (r[:, 1, 2] * -1.0)      # fila 0 de Rz(-az) @ R @ Rx(pi), columna 2
    cz = r[:, 2, 2] * -1.0
    return np.where(np.hypot(sx, cz) > 1e-6, np.arctan2(sx, cz), 0.0)


def reach_batch(xyz: np.ndarray, pitch: np.ndarray, lim: AuditLimits) -> np.ndarray:
    """Distancia hombro-muñeca (como ``ReachLimit.reach``) para N posiciones de la brida."""
    xyz = np.asarray(xyz, dtype=np.float64)
    az = np.arctan2(xyz[:, 1], xyz[:, 0])
    w = lim.wrist_offset * np.array([1.0, -1.0, -1.0])             # Rx(pi) @ offset
    c, s = np.cos(pitch), np.sin(pitch)
    v = np.stack([c * w[0] + s * w[2], np.full(len(xyz), w[1]), -s * w[0] + c * w[2]], 1)   # Ry(pitch)
    ca, sa = np.cos(az), np.sin(az)
    off = np.stack([ca * v[:, 0] - sa * v[:, 1], sa * v[:, 0] + ca * v[:, 1], v[:, 2]], 1)  # Rz(az)
    return np.linalg.norm(xyz + off - lim.shoulder, axis=1)


def box_outside_batch(xyz: np.ndarray, lim: AuditLimits, tol: float) -> np.ndarray:
    """Cuadros que ``WorkspaceLimits.clamp`` recortaría en más de ``tol`` m (radio + caja)."""
    p = np.asarray(xyz, dtype=np.float64).copy()
    r = np.hypot(p[:, 0], p[:, 1])
    big = (r > lim.max_radius_xy) & (r > 1e-12)
    p[big, :2] *= (lim.max_radius_xy / r[big])[:, None]
    small = (r < lim.min_radius_xy) & ~big
    ok = small & (r > 1e-12)
    p[ok, :2] *= (lim.min_radius_xy / r[ok])[:, None]
    p[small & ~ok, 0] = lim.min_radius_xy
    p[:, 0] = np.clip(p[:, 0], *lim.x)
    p[:, 1] = np.clip(p[:, 1], *lim.y)
    p[:, 2] = np.clip(p[:, 2], *lim.z)
    return np.linalg.norm(p - xyz, axis=1) > tol


def out_of_reach(xyz: np.ndarray, quat: np.ndarray, lim: AuditLimits, tol: float = 0.01) -> dict:
    """Máscaras por cuadro: fuera de la caja (``box``), más allá del alcance del límite (``reach``), más allá del codo
    recto (``elbow``) y la unión caja o alcance (``any``)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    pitch = arm_pitch_batch(quat, np.arctan2(xyz[:, 1], xyz[:, 0]))
    d = reach_batch(xyz, pitch, lim)
    box = box_outside_batch(xyz, lim, tol)
    return {"box": box, "reach": d > lim.max_reach, "elbow": d > lim.straight_elbow, "any": box | (d > lim.max_reach),
            "reach_m": d}
