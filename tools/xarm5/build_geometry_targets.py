#!/usr/bin/env python3
"""Objetivos geométricos (nubes de puntos) por cuadro para una pérdida auxiliar tipo LEAP.

Para cada cuadro de cada episodio del dataset de entrenamiento (copia congelada, SOLO LECTURA) toma la profundidad
alineada al color de la caché de cuadros (SOLO LECTURA, ``datasets/vio_frames/<crudo>/<episode>/``) y guarda, en un zarr
aparte (sidecar) alineado 1:1 con los cuadros:

* ``points``: nube completa (1024 puntos por FPS) en el marco ÓPTICO de la cámara (x derecha, y abajo, z adelante), con
  los puntos recortados por una caja de trabajo fijada en ``link_base`` (la base del robot y el piso quedan fuera);
* ``fg_points``: primer plano = puntos que sobresalen del plano de la mesa (RANSAC en el marco de la cámara);
* ``*_uv``: el píxel (u = columna, v = fila) de cada punto en la imagen de 256x256 del dataset, ``*_valid`` y conteos.

Cadena de marcos: ``T_base_opt = T_base_tcp · T_tcp_link · T_link_opt``.

* ``T_base_tcp``:
  - ``pose_source == droid_rgbd`` (v8): el ``state`` guardado lleva la orientación PROYECTADA a ``arm_plane`` (lo que
    el xArm5 puede imitar), no la de la cámara en la mano. La pose real de la cámara se reconstruye con las MISMAS
    funciones y entradas que armaron el dataset: ``build_dataset_from_bags.build_episode`` (trayectoria de DROID +
    escala de profundidad) -> ``Converter.filter_poses`` -> ``Converter.to_base`` (pose de inicio medida y extrínseca)
    del conversor, y se descarta la proyección. Prueba de exactitud: pasada por ``Converter.project`` + canonicalización
    + coordenadas relativas, reproduce el ``state`` guardado (se mide y se exige en cada episodio).
  - ``pose_source == xarm5_encoders`` (Free-Drive): sale del ``state`` (``state[0:3]`` + home; ``state[3:7]``), que es la real.
* ``T_tcp_link`` es la extrínseca de ``xarm5_dataset_alignment.yaml``: es la pose de ``camera_link`` (convención ROS,
  X adelante, Y izquierda, Z arriba) en el TCP. Evidencia: ``tools/xarm5/vio_gt/evaluate_vio_gt.py:239-262`` (la
  calibración resuelve ``T_tcp_optical`` y la guarda como ``T_tcp_camera_link = X · inv(T_link_opt)``) y
  ``convert_vio_dataset_to_xarm5.py:111,311`` (la usa como pose de ``camera_link`` de la odometría).
* ``T_link_opt`` (color óptico en ``camera_link``) sale de ``calib.json`` de cada episodio de la caché.

Modo ``--from-dataset`` (dataset único v8+v9+Free-Drive, ``build_combined_training_set.py``): la profundidad
(``depth``, (T, 256, 256) uint16 mm, de SENSOR) y la pose real de la cámara (``cam_pose_base``) salen del PROPIO dataset,
sin caché de cuadros ni DROID; la K (256x256) de los atributos del episodio y el factor de profundidad del YAML de los
ArUco al pasar a metros. La comprobación física de la mesa se rige por ``physical_check.by_pose_source`` (YAML).
Con ``pose_source == sim_joints`` (simulación, ``tools/sim/celda_xarm5/build_sim_dataset.py``) mandan ``source_policies``
del YAML: escala de profundidad (``depth_scale``, 1,0) y altura de la mesa (``table_z_m``) del propio episodio, vertical
exacta, y la garra se saca de la nube con su superficie conocida (``gripper_model.py``, sección ``gripper_removal``).

Several tools on the table (simulation, 2027-01-02): with ``--tool-places`` (``tools/sim/celda_xarm5/tool_places.sh``) the targets only
rebuild the tool that the demonstration asks for: ``fg_points`` are the points inside its outline, and the points of the other tools are
taken out of ``points`` too. It is what a policy with a tool selector has to learn to see. An episode with more than one tool is refused
without that file.

La salida es un derivado de nombre fijo: se escribe en ``<out>.tmp``, se verifica y solo entonces reemplaza a
``<out>``. Con la verificación fallida deja ``<out>.tmp`` y no toca ``<out>``.

Uso (contenedor, GPU):
    python3 tools/xarm5/build_geometry_targets.py --dataset datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr \\
        --out datasets/demonstrations_real_v8_xarm5_2026-11-27_geom.zarr --workers 6
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "visuomotor_bringup"))

from visuomotor_bringup.xarm5_interface import quat_to_matrix, rpy_to_quat  # noqa: E402

SIDECAR_VERSION = 1
DEFAULT_PARAMS = REPO / "visuomotor_bringup/config/xarm5/geometry_targets_params.yaml"
DEFAULT_ALIGNMENT = REPO / "visuomotor_bringup/config/xarm5/xarm5_dataset_alignment.yaml"
DEFAULT_MARKERS = REPO / "visuomotor_bringup/config/realsense/table_markers.yaml"
DEFAULT_HOME = REPO / "deploy/jetson/config/jetson_policy_params.yaml"
DEFAULT_CACHE = REPO / "datasets/vio_frames/demonstrations_real_v8"
DEFAULT_QC = REPO / "datasets/evaluations_real_v8_xarm5/geometry_targets"


# --------------------------------------------------------------------------- geometría (sin E/S)
def pose_matrix(xyz, quat) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = quat_to_matrix(quat)
    t[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return t


def scaled_intrinsics(k9, src_w: int, src_h: int, size: int) -> tuple[float, float, float, float]:
    """K de la imagen de ``src_w x src_h`` a la grilla de ``size x size`` (convención de centro de píxel)."""
    fx, cx, fy, cy = k9[0], k9[2], k9[4], k9[5]
    sx, sy = size / src_w, size / src_h
    return fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5


def backproject(depth_m, intr):
    """Retroproyecta cada píxel (u, v) de la grilla. ``depth_m`` (B, S, S) torch en metros (0 = sin dato).

    Devuelve ``points`` (B, S*S, 3) en el marco óptico y ``valid`` (B, S*S) (profundidad > 0). El píxel del índice i es
    (u = i % S, v = i // S).
    """
    import torch
    fx, fy, cx, cy = intr
    b, s, _ = depth_m.shape
    v, u = torch.meshgrid(torch.arange(s, device=depth_m.device, dtype=depth_m.dtype),
                          torch.arange(s, device=depth_m.device, dtype=depth_m.dtype), indexing="ij")
    z = depth_m
    pts = torch.stack(((u - cx) / fx * z, (v - cy) / fy * z, z), dim=-1).reshape(b, s * s, 3)
    return pts, (z > 0).reshape(b, s * s)


def farthest_point_sampling(points, valid, k: int):
    """FPS por lotes y determinista (arranca en el primer punto válido). Devuelve (idx (B,k), ok (B,k))."""
    import torch
    b, n, _ = points.shape
    dev = points.device
    n_valid = valid.sum(1)
    inf = torch.tensor(float("inf"), device=dev, dtype=points.dtype)
    dist = torch.where(valid, inf, torch.full_like(points[..., 0], -1.0))
    cur = valid.to(torch.uint8).argmax(1)
    idx = torch.zeros(b, k, dtype=torch.long, device=dev)
    ar = torch.arange(b, device=dev)
    for i in range(k):
        idx[:, i] = cur
        d = ((points - points[ar, cur][:, None, :]) ** 2).sum(-1)
        dist = torch.where(valid, torch.minimum(dist, d), dist)
        cur = dist.argmax(1)
    ok = torch.arange(k, device=dev)[None, :] < n_valid[:, None]
    idx = torch.where(ok, idx, torch.zeros_like(idx))
    return idx, ok


def ransac_plane(points, valid, triples, threshold: float, refit_iters: int = 2, chunk: int = 50):
    """RANSAC de un plano por lotes. ``triples`` (B, I, 3) índices (long) en ``points`` (sorteados por el llamador con
    semilla determinista). Plano ``n·x = h`` con ``h > 0`` (la cámara, en el origen, queda del lado ``n·x < h``).

    Devuelve dict con ``n`` (B,3), ``h`` (B,), ``centroid`` (B,3), ``count`` (B,), ``found`` (B,) bool.
    """
    import torch
    b, n_pts, _ = points.shape
    n_it = triples.shape[1]
    dev = points.device
    best_score = torch.full((b,), -1.0, device=dev)
    best_n = torch.zeros(b, 3, device=dev, dtype=points.dtype)
    best_h = torch.zeros(b, device=dev, dtype=points.dtype)
    ar = torch.arange(b, device=dev)[:, None]
    for s0 in range(0, n_it, chunk):
        tri = triples[:, s0:s0 + chunk]
        p0, p1, p2 = (points[ar, tri[..., j]] for j in range(3))      # (B, c, 3)
        nrm = torch.cross(p1 - p0, p2 - p0, dim=-1)
        ln = nrm.norm(dim=-1)
        good = ln > 1e-9
        nrm = nrm / ln.clamp_min(1e-12)[..., None]
        h = (nrm * p0).sum(-1)
        dist = (torch.einsum("bcn,bpn->bcp", nrm, points) - h[..., None]).abs()
        score = ((dist < threshold) & valid[:, None, :]).sum(-1).to(points.dtype)
        score = torch.where(good, score, torch.full_like(score, -1.0))
        sc, j = score.max(1)
        take = sc > best_score
        best_score = torch.where(take, sc, best_score)
        best_n = torch.where(take[:, None], nrm[torch.arange(b, device=dev), j], best_n)
        best_h = torch.where(take, h[torch.arange(b, device=dev), j], best_h)
    found = best_score >= 3
    nv, hv = best_n, best_h
    cen = torch.zeros(b, 3, device=dev, dtype=points.dtype)
    cnt = torch.zeros(b, device=dev)
    for _ in range(refit_iters + 1):
        inl = ((torch.einsum("bn,bpn->bp", nv, points) - hv[:, None]).abs() < threshold) & valid
        w = inl.to(points.dtype)
        cnt = w.sum(1)
        cen = (w[..., None] * points).sum(1) / cnt.clamp_min(1)[:, None]
        x = (points - cen[:, None, :]) * w[..., None]
        cov = torch.einsum("bpi,bpj->bij", x, x) / cnt.clamp_min(1)[:, None, None]
        eye = torch.eye(3, device=dev, dtype=points.dtype)
        cov = torch.where((cnt >= 3)[:, None, None], cov, eye)
        _, vec = torch.linalg.eigh(cov)
        n_new = vec[..., 0]
        nv = torch.where((cnt >= 3)[:, None], n_new, nv)
        hv = (nv * cen).sum(-1)
        flip = hv < 0
        nv = torch.where(flip[:, None], -nv, nv)
        hv = torch.where(flip, -hv, hv)
    return {"n": nv, "h": hv, "centroid": cen, "count": cnt, "found": found & (cnt >= 3)}


def camera_pose_base(state_row, home_xyz, t_tcp_link: np.ndarray, t_link_opt: np.ndarray) -> np.ndarray:
    """T_base_opt = T_base_tcp · T_tcp_link · T_link_opt, con la posición del estado relativa a home."""
    xyz = np.asarray(state_row[:3], dtype=np.float64) + np.asarray(home_xyz, dtype=np.float64)
    return pose_matrix(xyz, np.asarray(state_row[3:7], dtype=np.float64)) @ t_tcp_link @ t_link_opt


def frame_rng(seed: int, ep_idx: int, frame: int, stream: int = 0) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(ep_idx), int(frame), int(stream)])


def _gather(points, idx):
    import torch
    return points[torch.arange(points.shape[0], device=points.device)[:, None], idx]


def _radius_outlier_filter(points, mask, radius: float, min_neighbors: int):
    """Quita de ``mask`` los puntos con menos de ``min_neighbors`` vecinos (sin contarse) a menos de ``radius`` (m)
    entre los propios candidatos (cKDTree, en CPU, por cuadro)."""
    import torch
    from scipy.spatial import cKDTree
    if min_neighbors <= 0:
        return mask
    pts, m = points.cpu().numpy(), mask.cpu().numpy()
    keep = np.zeros_like(m)
    for i in range(len(m)):
        ids = np.flatnonzero(m[i])
        if len(ids) > min_neighbors:
            cnt = cKDTree(pts[i, ids]).query_ball_point(pts[i, ids], radius, return_length=True) - 1
            keep[i, ids[cnt >= min_neighbors]] = True
    return torch.as_tensor(keep, device=mask.device)


class NearSurface:
    """A surface (M, 3) ready to be asked which points are near it, as many times as needed."""

    def __init__(self, points):
        from scipy.spatial import cKDTree
        self.n = len(points)
        if self.n:
            self.tree, self.lo, self.hi = cKDTree(points), points.min(0), points.max(0)


def exclude_near(pts, valid, surfaces, margin: float):
    """``valid`` sin los puntos a menos de ``margin`` de ``surfaces[i]`` ((M, 3) en el mismo marco que ``pts[i]``, o su ``NearSurface``).
    Devuelve el nuevo ``valid`` y cuántos puntos se quitaron por cuadro."""
    import torch
    v = valid.cpu().numpy().copy()
    p = pts.cpu().numpy()
    n = np.zeros(len(v), np.int32)
    for i, surf in enumerate(surfaces):
        if not isinstance(surf, NearSurface):
            surf = NearSurface(surf)
        if not surf.n:
            continue
        # outside the box of the surface no point can be near it: the slow question is only for the ones inside
        ids = np.flatnonzero(v[i] & (p[i] >= surf.lo - margin).all(1) & (p[i] <= surf.hi + margin).all(1))
        if len(ids):
            d, _ = surf.tree.query(p[i, ids], distance_upper_bound=margin)
            near = ids[np.isfinite(d)]
            v[i, near] = False
            n[i] = len(near)
    return torch.as_tensor(v, device=valid.device), n


def inside_outline(xy, place: dict, margin: float):
    """Which points (N, 2), in metres, are inside the convex outline of a tool (its centre and its reach towards 72 sides), or near it."""
    import torch
    a = torch.arange(72, device=xy.device, dtype=torch.float32) * (2 * math.pi / 72)
    side = torch.stack((torch.cos(a), torch.sin(a)))
    at, rim = (torch.as_tensor(place[k], dtype=torch.float32, device=xy.device) for k in ("at", "rim"))
    return torch.cat([((c - at) @ side - rim).amax(1) <= margin for c in xy.split(500_000)]) if len(xy) else xy.new_zeros(0, dtype=torch.bool)


def compute_targets(depth_m, poses, intr, g: dict, box: tuple, ep_idx: int, frame0: int, device: str,
                    exclude=None, known_table_z: float | None = None, asked: dict | None = None, others=(),
                    find_plane: bool = True) -> dict:
    """Núcleo por lote. ``depth_m`` (B,S,S) float32 torch (ya en metros, con la corrección de escala), ``poses``
    (B,4,4) np T_base_opt, ``box`` ((x0,x1),(y0,y1),(z0,z1)). ``exclude``: superficies (lista de (M, 3) en el marco
    óptico) cuyos puntos cercanos se descartan antes de todo (la garra; ``gripper_removal.margin_m``). Devuelve arrays
    numpy listos para escribir.

    ``known_table_z``: exact height of a level table (simulation): the foreground is measured from it and not from the plane found in
    the picture. ``asked``: outline of the tool that is asked for; the foreground is then only what is inside it. ``others``: outlines
    of the other tools, whose points are left out of both clouds. ``find_plane=False`` does not look for the plane (only with
    ``known_table_z``: after the frames of the physical check it is not needed)."""
    import torch
    b = depth_m.shape[0]
    size = depth_m.shape[1]
    cmin, cmax = g["camera_range_m"]
    depth_m = torch.where((depth_m >= cmin) & (depth_m <= cmax), depth_m, torch.zeros_like(depth_m))
    pts, valid = backproject(depth_m, intr)
    n_excl = np.zeros(b, np.int32)
    if exclude is not None:
        valid, n_excl = exclude_near(pts, valid, exclude, float(g["gripper_removal"]["margin_m"]))
    t = torch.as_tensor(poses, dtype=torch.float32, device=device)
    base = torch.einsum("bij,bpj->bpi", t[:, :3, :3], pts) + t[:, None, :3, 3]
    inb = valid
    for ax, (lo, hi) in enumerate(box):
        inb = inb & (base[..., ax] >= lo) & (base[..., ax] <= hi)
    if others:
        ids = torch.nonzero((inb & (base[..., 2] > known_table_z + float(g["tool_places"]["above_table_m"]))).reshape(-1))[:, 0]
        xy, gone = base.reshape(-1, 3)[ids, :2], torch.zeros(len(ids), dtype=torch.bool, device=device)
        for o in others:
            gone |= inside_outline(xy, o, float(g["tool_places"]["other_margin_m"]))
        inb = inb.reshape(-1).index_fill(0, ids[gone], False).reshape(inb.shape)
    n_box = inb.sum(1).cpu().numpy().astype(np.int32)

    # submuestreo aleatorio determinista por (episodio, cuadro) cuando hay demasiados puntos
    cap = int(g["max_points_before_fps"])
    inb_np = inb.cpu().numpy()
    sel = np.zeros((b, cap), dtype=np.int64)
    sel_ok = np.zeros((b, cap), dtype=bool)
    for i in range(b):
        ids = np.flatnonzero(inb_np[i])
        if len(ids) > cap:
            ids = frame_rng(g["seed"], ep_idx, frame0 + i).choice(ids, cap, replace=False)
        sel[i, :len(ids)] = ids
        sel_ok[i, :len(ids)] = True
    sel_t = torch.as_tensor(sel, device=device)
    ok_t = torch.as_tensor(sel_ok, device=device)
    cpts = _gather(pts, sel_t)                                          # (B, cap, 3) óptico
    # plano de la mesa
    if find_plane or known_table_z is None:
        n_it = int(g["ransac_iterations"])
        tri = np.zeros((b, n_it, 3), dtype=np.int64)
        for i in range(b):
            m = int(sel_ok[i].sum())
            if m >= 3:
                tri[i] = frame_rng(g["seed"], ep_idx, frame0 + i, 1).integers(0, m, (n_it, 3))
        plane = ransac_plane(cpts, ok_t, torch.as_tensor(tri, device=device), float(g["ransac_inlier_threshold_m"]))
    else:
        zero = torch.zeros(b, 3, device=device)
        plane = {"n": zero, "h": zero[:, 0], "centroid": zero, "count": zero[:, 0], "found": torch.zeros(b, dtype=torch.bool, device=device)}

    def sample(mask, k):
        idx, ok = farthest_point_sampling(cpts, mask, k)
        p = _gather(cpts, idx) * ok[..., None]
        pix = _gather(sel_t[..., None].to(torch.float32), idx)[..., 0].long()
        uv = torch.stack((pix % size, pix // size), dim=-1) * ok[..., None]
        return p, uv, ok

    p_full, uv_full, ok_full = sample(ok_t, int(g["n_points"]))
    if known_table_z is None:
        height, has_plane = plane["h"][:, None] - torch.einsum("bn,bpn->bp", plane["n"], cpts), plane["found"]
    else:
        height = _gather(base, sel_t)[..., 2] - known_table_z
        has_plane = torch.ones(b, dtype=torch.bool, device=device)
    z = cpts[..., 2]
    sigma = float(g["sigma_ref_m"]) * (z / float(g["z_ref_m"])) ** 2          # ruido de profundidad ~ z^2
    h_fg = torch.clamp(float(g["fg_sigma_k"]) * sigma, min=float(g["fg_min_height_m"]))
    fg_mask = ok_t & (height > h_fg) & has_plane[:, None]
    if asked is not None:
        ids = torch.nonzero(fg_mask.reshape(-1))[:, 0]
        mine = inside_outline(_gather(base, sel_t).reshape(-1, 3)[ids, :2], asked, float(g["tool_places"]["asked_margin_m"]))
        fg_mask = fg_mask.reshape(-1).index_fill(0, ids[~mine], False).reshape(fg_mask.shape)
    fg_mask = _radius_outlier_filter(cpts, fg_mask, float(g["fg_radius_m"]), int(g["fg_min_neighbors"]))
    fg_cand = fg_mask.sum(1).cpu().numpy().astype(np.int32)
    p_fg, uv_fg, ok_fg = sample(fg_mask, int(g["n_fg_points"]))
    c_b = torch.einsum("bij,bj->bi", t[:, :3, :3], plane["centroid"]) + t[:, :3, 3]
    n_b = torch.einsum("bij,bj->bi", t[:, :3, :3], plane["n"])
    return {
        "points": p_full.cpu().numpy().astype(np.float32), "points_uv": uv_full.cpu().numpy().astype(np.uint8),
        "points_valid": ok_full.cpu().numpy(), "n_valid": ok_full.sum(1).cpu().numpy().astype(np.int32),
        "fg_points": p_fg.cpu().numpy().astype(np.float32), "fg_uv": uv_fg.cpu().numpy().astype(np.uint8),
        "fg_valid": ok_fg.cpu().numpy(), "fg_n": ok_fg.sum(1).cpu().numpy().astype(np.int32),
        "n_box": n_box, "fg_cand": fg_cand, "plane_found": plane["found"].cpu().numpy(),
        "plane_centroid_base": c_b.cpu().numpy().astype(np.float64),
        "plane_normal_base": n_b.cpu().numpy().astype(np.float64),
        "plane_inliers": plane["count"].cpu().numpy().astype(np.int32), "n_excluded": n_excl,
    }


def plane_angle_deg(normal_base: np.ndarray, gravity: np.ndarray) -> np.ndarray:
    g = np.asarray(gravity, dtype=np.float64)
    g = g / np.linalg.norm(g)
    n = normal_base / np.maximum(np.linalg.norm(normal_base, axis=-1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip(np.abs(n @ g), 0.0, 1.0)))


# --------------------------------------------------------------------------- E/S
def depth_to_grid(depth_u16: np.ndarray, size: int) -> np.ndarray:
    """(H, W) uint16 -> (size, size): vecino más cercano en el centro de cada píxel de la grilla."""
    h, w = depth_u16.shape
    rows = np.minimum(((np.arange(size) + 0.5) * h / size).astype(int), h - 1)
    cols = np.minimum(((np.arange(size) + 0.5) * w / size).astype(int), w - 1)
    return depth_u16[rows][:, cols]


def read_list(path: Path) -> list[list[str]]:
    return [ln.split() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


class Context:
    """Todo lo que necesita un trabajador (serializable)."""

    def __init__(self, a):
        self.dataset = str(Path(a.dataset).resolve())
        self.cache = str(Path(a.frames_cache).resolve())
        self.tmp = str(Path(a.out).resolve()) + ".tmp"
        self.g = yaml.safe_load(Path(a.params).read_text())["geometry_targets"]
        al = yaml.safe_load(Path(a.alignment).read_text())["xarm5_dataset_alignment"]
        self.alignment = al
        self.t_tcp_link = pose_matrix(al["tcp_to_camera_xyz_m"], rpy_to_quat(*al["tcp_to_camera_rpy_rad"]))
        mk = yaml.safe_load(Path(a.table_markers).read_text())["table_markers"]
        self.markers = mk
        zs = [c[2] for corners in mk["corners_base_m"].values() for c in corners]
        self.table_z = float(np.mean(zs))
        self.gravity = np.asarray(mk["gravity_base"], dtype=np.float64)
        self.depth_corr = float(mk["depth_scale_correction"])
        pol = load_home_params(Path(a.home_params))
        self.home = [float(pol["home_x"]), float(pol["home_y"]), float(pol["home_z"])]
        bx, by = self.g["workspace_box"]["x"], self.g["workspace_box"]["y"]
        self.box = ((bx[0], bx[1]), (by[0], by[1]),
                    (self.table_z - self.g["workspace_box"]["z_below_table_m"],
                     self.table_z + self.g["workspace_box"]["z_above_table_m"]))
        self.device = a.device
        self.pr = self.g["pose_reconstruction"]
        self.bridge_params = str(a.bridge_params)
        self.policy_params = str(a.home_params)
        self.alignment_path = str(a.alignment)
        self.start_poses = str(a.start_poses)
        self.raw_dataset = str(a.raw_dataset) if a.raw_dataset else ""
        self.droid_dir = str(a.droid_dir)
        self.from_dataset = bool(getattr(a, "from_dataset", False))
        self.source_name = str(getattr(a, "source_name", "") or "")
        self.places = json.loads(Path(a.tool_places).read_text())["demonstrations"] if getattr(a, "tool_places", "") else None
        self._gripper = None

    def policy(self, pose_source: str) -> dict:
        """Política del origen de las poses (``source_policies``); sin la sección o sin el origen, la de siempre (markers)."""
        pol = (self.g.get("source_policies") or {}).get(pose_source)
        return pol or {"depth_scale": "markers", "table_z": "markers", "gravity_base": "markers", "remove_gripper": False}

    def gripper(self):
        if self._gripper is None:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import gripper_model
            gr = self.g["gripper_removal"]
            self._gripper = gripper_model.GripperSurface(gripper_model.find_description(gr["description_candidates"]),
                                                         float(gr["surface_spacing_m"]))
        return self._gripper


def load_home_params(path: Path) -> dict:
    d = yaml.safe_load(path.read_text())

    def find(o):
        if isinstance(o, dict):
            if "home_x" in o:
                return o
            for v in o.values():
                r = find(v)
                if r:
                    return r
        return None
    return find(d)


def droid_camera_poses(ctx: Context, src_attrs: dict, raw_key: str, stored_state: np.ndarray, t_link_opt: np.ndarray):
    """Pose real de la cámara (marco óptico) en ``link_base`` para un episodio ``droid_rgbd``, ANTES de la proyección
    a ``arm_plane``. Devuelve (T_base_opt (T,4,4), max_err_pos_mm, max_err_quat). El error es el de reproducir
    ``stored_state`` con el resto de la cadena del conversor (proyección + hemisferio + coordenadas relativas)."""
    import zarr
    sys.path.insert(0, str(REPO / "tools" / "xarm5"))
    import build_dataset_from_bags as B
    import convert_vio_dataset_to_xarm5 as C
    from visuomotor_core.utils.rotations import canonicalize
    conv = _converter(ctx)
    raw = zarr.open_group(ctx.raw_dataset or str(REPO / src_attrs["raw_dataset"]), mode="r")[raw_key]
    ts = np.asarray(raw["timestamp"], dtype=np.float64)
    st_raw = np.asarray(raw["state"])
    t_d, p_d, q_d = B.load_tum(Path(ctx.droid_dir) / f"{raw_key}.tum")
    xyz, q, _ = B.build_episode(ts, t_d, p_d, q_d, t_link_opt, float(src_attrs["depth_scale"]),
                                float(ctx.pr["init_s"]), float(ctx.pr["ref_end_after_start_s"]))
    state = np.zeros_like(st_raw, dtype=np.float32)
    state[:, 0:3], state[:, 3:7] = xyz, q
    rate = float(src_attrs.get("sampling_rate_hz", 20.0))
    poses, _ = conv.filter_poses(np.asarray(state[:, :7], dtype=np.float64), rate)
    ref_inv = C.inv(C.pose_matrix(poses[0, :3], poses[0, 3:7]))
    starts = _start_poses(ctx)
    t_start = starts[raw_key] @ conv.t_cam_tcp if raw_key in starts else None
    xyz_b, q_req = conv.to_base(poses, ref_inv, t_start)           # TCP SIN proyectar
    t_opt = np.stack([C.pose_matrix(x, qq) @ conv.t_tcp_cam @ t_link_opt for x, qq in zip(xyz_b, q_req)])
    # prueba de exactitud: el resto de la cadena del conversor debe reproducir el state guardado
    qp, prev = [], None
    for i in range(len(xyz_b)):
        qi, prev = conv.project(xyz_b[i], q_req[i], prev)
        qp.append(qi)
    qp = canonicalize(np.array(qp), conv.hemisphere, conv.q_ref)
    pos = xyz_b - conv.home_xyz if conv.relative else xyz_b
    if len(pos) != len(stored_state):
        raise RuntimeError(f"{raw_key}: la reconstrucción tiene {len(pos)} cuadros y el state {len(stored_state)}")
    err_p = float(np.abs(pos - stored_state[:, :3]).max() * 1000.0)
    err_q = float(np.abs(qp - stored_state[:, 3:7]).max())
    return t_opt, err_p, err_q


_CONV_CACHE: dict = {}


def _converter(ctx: Context):
    if "conv" not in _CONV_CACHE:
        sys.path.insert(0, str(REPO / "tools" / "xarm5"))
        import convert_vio_dataset_to_xarm5 as C
        bridge = yaml.safe_load(open(ctx.bridge_params))["xarm5_bridge"]["ros__parameters"]
        alignment = yaml.safe_load(open(ctx.alignment_path))["xarm5_dataset_alignment"]
        policy = yaml.safe_load(open(ctx.policy_params))["policy_node"]["ros__parameters"]
        _CONV_CACHE["conv"] = C.Converter(bridge, alignment, policy)
    return _CONV_CACHE["conv"]


def _start_poses(ctx: Context) -> dict:
    """Misma lectura que ``convert_vio_dataset_to_xarm5.main`` de ``--start-poses`` (solo las usables)."""
    key = ("starts", ctx.start_poses)                  # una por fuente (el dataset único mezcla v8 y v9)
    if key not in _CONV_CACHE:
        d = json.loads(Path(ctx.start_poses).read_text())["episodes"] if ctx.start_poses else {}
        _CONV_CACHE[key] = {k: np.asarray(v["T_base_camera_link"], dtype=np.float64) for k, v in d.items()
                            if v.get("T_base_camera_link") is not None and v.get("usable", False)}
    return _CONV_CACHE[key]


def match_cache_depth(folder: Path, stamps: np.ndarray, g: dict, key: str, raw: str):
    """Empareja cada cuadro del dataset (por ``image_stamp``) con su profundidad en la caché de cuadros ``folder``.

    Devuelve (rgb, assoc, k, no_depth, dts, err): ``assoc[k[i]][3]`` es el PNG de profundidad del cuadro i;
    ``no_depth[i]`` marca los cuadros sin profundidad en la caché (el bag la perdió); ``dts`` = |t_rgb - t_depth|
    (NaN sin profundidad); ``err`` = error del emparejamiento con ``rgb.txt``. Falla si supera las tolerancias.
    """
    rgb = read_list(folder / "rgb.txt")
    rgb_t = np.array([float(r[0]) for r in rgb])
    assoc = read_list(folder / "associations.txt")
    assoc_t = np.array([float(r[0]) for r in assoc])
    # emparejado cuadro -> rgb.txt -> associations.txt
    j = np.clip(np.searchsorted(rgb_t, stamps), 1, len(rgb_t) - 1)
    j = np.where(np.abs(rgb_t[j - 1] - stamps) <= np.abs(rgb_t[j] - stamps), j - 1, j)
    err = np.abs(rgb_t[j] - stamps)
    if err.max() > g["stamp_tolerance_s"]:
        raise RuntimeError(f"{key}: image_stamp no empareja con rgb.txt (máx {err.max():.6f} s en {raw})")
    k = np.clip(np.searchsorted(assoc_t, rgb_t[j]), 1, len(assoc_t) - 1)
    k = np.where(np.abs(assoc_t[k - 1] - rgb_t[j]) <= np.abs(assoc_t[k] - rgb_t[j]), k - 1, k)
    # cuadro rgb sin profundidad en la caché (el bag la perdió): profundidad vacía (n_valid = 0), registrado en attrs
    no_depth = np.abs(assoc_t[k] - rgb_t[j]) > 1e-4
    dts = np.array([abs(float(assoc[i][0]) - float(assoc[i][2])) for i in k])
    dts = np.where(no_depth, np.nan, dts)
    if np.nanmax(dts) > g["depth_assoc_tolerance_s"]:
        raise RuntimeError(f"{key}: |t_rgb - t_depth| máx {np.nanmax(dts):.4f} s > tolerancia")
    return rgb, assoc, k, no_depth, dts, err


def _nan_stat(fn, x) -> float | None:
    """Estadístico de ``x`` ignorando NaN, o None si todo es NaN (JSON sin NaN)."""
    return float(fn(x)) if np.isfinite(x).any() else None


def process_episode(ctx: Context, key: str) -> dict:
    """Procesa un episodio completo y escribe su grupo en el sidecar. Devuelve un resumen."""
    import cv2
    import torch
    import zarr
    g = ctx.g
    size = int(g["image_size"])
    src = zarr.open_group(ctx.dataset, mode="r")[key]
    state = np.asarray(src["state"], dtype=np.float64)
    stamps = np.asarray(src["image_stamp"], dtype=np.float64)
    t_len = state.shape[0]
    raw = src.attrs["raw_episode"]
    ep_idx = int(key.split("_")[1])
    pose_source = str(src.attrs.get("pose_source", ""))
    if ctx.from_dataset:
        # profundidad y pose real de la cámara del propio dataset único (sin caché ni DROID)
        k256 = list(src.attrs["camera_K_256"])
        intr = (float(k256[0]), float(k256[4]), float(k256[2]), float(k256[5]))
        scale = 1.0 / float(src.attrs.get("depth_unit_m", 0.001))
        cam_poses = np.asarray(src["cam_pose_base"], dtype=np.float64)
        if cam_poses.shape != (t_len, 4, 4) or not np.isfinite(cam_poses).all():
            raise RuntimeError(f"{key}: cam_pose_base inválida {cam_poses.shape}")
        depth_all = src["depth"]
        if depth_all.shape != (t_len, size, size):
            raise RuntimeError(f"{key}: depth {depth_all.shape} != {(t_len, size, size)}")
        t_link_opt = np.asarray(src.attrs.get("T_link_opt", np.eye(4)), dtype=np.float64)
        no_depth = np.asarray([not np.asarray(depth_all[i]).any() for i in range(t_len)])
        dts = np.full(t_len, np.nan)
        err = np.zeros(1)
        err_p = err_q = float("nan")
        cam_src = "dataset_cam_pose_base"
    else:
        folder = Path(ctx.cache) / raw
        calib = json.loads((folder / "calib.json").read_text())
        t_link_opt = np.asarray(calib["T_link_opt"], dtype=np.float64)
        intr = scaled_intrinsics(calib["K"], int(calib["width"]), int(calib["height"]), size)
        scale = float(calib["depth_scale"])
        rgb, assoc, k, no_depth, dts, err = match_cache_depth(folder, stamps, g, key, raw)

        # pose de la cámara en link_base según la fuente de las poses del episodio
        if pose_source == "droid_rgbd":
            cam_poses, err_p, err_q = droid_camera_poses(ctx, dict(src.attrs), raw, np.asarray(src["state"], np.float64),
                                                          t_link_opt)
            if err_p > ctx.pr["max_err_pos_mm"] or err_q > ctx.pr["max_err_quat"]:
                raise RuntimeError(f"{key}: la pose reconstruida no reproduce el state (pos {err_p:.5f} mm, "
                                   f"quat {err_q:.2e})")
            cam_src = "droid_rgbd_unprojected"
        elif pose_source == "xarm5_encoders":
            cam_poses = np.stack([camera_pose_base(state[i], ctx.home, ctx.t_tcp_link, t_link_opt) for i in range(t_len)])
            err_p = err_q = float("nan")
            cam_src = "state_xarm5_encoders"
        else:
            raise RuntimeError(f"{key}: pose_source {pose_source!r} desconocido")
    if ctx.from_dataset and pose_source not in ("droid_rgbd", "xarm5_encoders") \
            and pose_source not in (g.get("source_policies") or {}):
        raise RuntimeError(f"{key}: pose_source {pose_source!r} sin política en source_policies (YAML)")
    pol = ctx.policy(pose_source) if ctx.from_dataset else ctx.policy("")
    depth_corr = float(src.attrs["depth_scale"]) if pol["depth_scale"] == "attribute" else ctx.depth_corr
    table_z = float(src.attrs["table_z_m"]) if pol["table_z"] == "attribute" else ctx.table_z
    gravity = ctx.gravity if pol["gravity_base"] == "markers" else np.asarray(pol["gravity_base"], dtype=np.float64)
    if pol["remove_gripper"]:
        t_opt_gb = np.asarray(src.attrs["T_opt_gripper_base"], dtype=np.float64)
        theta = state[:, 7] / float(src.attrs["gripper_policy_closed_pos"]) * float(src.attrs["gripper_drive_closed_rad"])
        surf_model, surfaces = ctx.gripper(), {}

        def surface(th: float) -> NearSurface:              # the gripper hardly changes from one frame to the next: 1e-4 rad are 0.01 mm
            k = round(th, 4)
            if k not in surfaces:
                surfaces[k] = NearSurface(surf_model.points(k) @ t_opt_gb[:3, :3].T + t_opt_gb[:3, 3])
            return surfaces[k]
    gp = {**g, **pol.get("foreground", {})}                 # the thresholds of the foreground, if this source has its own
    known_z = table_z if pol.get("plane") == "attribute" else None
    asked, others = None, []
    if src.attrs.get("others") and ctx.places is None:
        raise RuntimeError(f"{key}: there are {1 + len(src.attrs['others'])} tools on the table: --tool-places says which points are of each one")
    if ctx.places is not None and pose_source == "sim_joints":
        tool = src.attrs["tool"]
        place = ctx.places[f"{tool}/{int(raw.split('_')[1])}"]
        if place["asked"] != tool or sorted(place["tools"]) != sorted([tool] + [o["tool"] for o in src.attrs.get("others", [])]) \
                or abs(place["tools"][tool]["table_m"] - table_z) > 1e-3:
            raise RuntimeError(f"{key}: the file of places is of another plan")
        asked, others = place["tools"][tool], [v for k_, v in place["tools"].items() if k_ != tool]

    out = zarr.open_group(ctx.tmp, mode="r+").create_group(key)
    shapes = {"points": ((t_len, g["n_points"], 3), "f4"), "points_uv": ((t_len, g["n_points"], 2), "u1"),
              "points_valid": ((t_len, g["n_points"]), "?"), "n_valid": ((t_len,), "i4"),
              "fg_points": ((t_len, g["n_fg_points"], 3), "f4"), "fg_uv": ((t_len, g["n_fg_points"], 2), "u1"),
              "fg_valid": ((t_len, g["n_fg_points"]), "?"), "fg_n": ((t_len,), "i4"), "n_box": ((t_len,), "i4"),
              "fg_cand": ((t_len,), "i4"), "cam_pose_base": ((t_len, 4, 4), "f4")}
    if pol["remove_gripper"]:
        shapes["n_excluded"] = ((t_len,), "i4")
    for name, (shape, dtype) in shapes.items():
        # one file per frame for what the training reads; the bookkeeping, in a single one per episode
        out.create_dataset(name, shape=shape, chunks=((1,) + shape[1:]) if "points" in name or name.startswith("fg_") and len(shape) > 1 else shape,
                           dtype=dtype)

    bs = int(gp["gpu_batch_frames"])
    check_frames = int(g["physical_check"].get("head_frames") or 0)
    c_all = np.zeros((t_len, 3))
    n_all = np.zeros((t_len, 3))
    found = np.zeros(t_len, bool)
    sums = {"full": [np.zeros(3), np.zeros(3), 0], "fg": [np.zeros(3), np.zeros(3), 0]}
    # with the table known, the plane is only looked for in the frames of the physical check: they go apart, in a small batch
    first = min(check_frames, t_len) if known_z is not None else 0
    cuts = sorted({0, first, *range(first, t_len, bs), t_len})
    for s0, s1 in zip(cuts, cuts[1:]):
        if ctx.from_dataset:
            depth = np.asarray(depth_all[s0:s1]).astype(np.float32)
        else:
            depth = np.stack([np.zeros((size, size), np.uint16) if no_depth[i] else
                              depth_to_grid(cv2.imread(str(folder / assoc[k[i]][3]), cv2.IMREAD_UNCHANGED), size)
                              for i in range(s0, s1)]).astype(np.float32)
        depth_m = torch.as_tensor(depth, device=ctx.device) * (depth_corr / scale)
        poses = cam_poses[s0:s1]
        exclude = None
        if pol["remove_gripper"]:
            exclude = [surface(float(th)) for th in theta[s0:s1]]
        r = compute_targets(depth_m, poses, intr, gp, ctx.box, ep_idx, s0, ctx.device, exclude=exclude, known_table_z=known_z, asked=asked,
                            others=others, find_plane=known_z is None or s0 < check_frames)
        r["cam_pose_base"] = poses.astype(np.float32)
        for name in shapes:
            out[name][s0:s1] = r[name]
        c_all[s0:s1], n_all[s0:s1], found[s0:s1] = r["plane_centroid_base"], r["plane_normal_base"], r["plane_found"]
        for nm, pk, vk in (("full", "points", "points_valid"), ("fg", "fg_points", "fg_valid")):
            p = r[pk][r[vk]].astype(np.float64)
            sums[nm][0] += p.sum(0)
            sums[nm][1] += (p ** 2).sum(0)
            sums[nm][2] += len(p)
    # comprobación física: el último tramo del episodio (la cámara mira la mesa)
    if ctx.from_dataset and g["physical_check"].get("head_frames"):
        # dataset único: los PRIMEROS cuadros (ven la mesa desde lejos); el final puede tener la herramienta elevada
        tail = np.arange(min(int(g["physical_check"]["head_frames"]), t_len))
    else:
        tail = np.arange(int(math.floor((1.0 - g["physical_check"]["tail_fraction"]) * t_len)), t_len)
    tail = tail[found[tail]]
    if len(tail):
        height_err = float(np.median(c_all[tail, 2] - table_z))
        angle = float(np.median(plane_angle_deg(n_all[tail], gravity)))
    else:
        height_err = angle = float("nan")
    nv, fn = np.asarray(out["n_valid"]), np.asarray(out["fg_n"])
    attrs = {
        "raw_episode": raw, "T": int(t_len),
        "assoc_dt_median_s": _nan_stat(np.nanmedian, dts), "assoc_dt_p95_s": _nan_stat(lambda x: np.nanpercentile(x, 95), dts),
        "assoc_dt_max_s": _nan_stat(np.nanmax, dts), "frames_without_depth": np.flatnonzero(no_depth).tolist(),
        "camera_pose_source": cam_src, "pose_source": pose_source, "pose_recon_max_err_pos_mm": err_p, "pose_recon_max_err_quat": err_q, "stamp_err_max_s": float(np.max(err)),
        "n_valid_p5": float(np.percentile(nv, 5)), "n_valid_p50": float(np.percentile(nv, 50)),
        "n_valid_p95": float(np.percentile(nv, 95)),
        "fg_usable_fraction": float((fn >= g["fg_min_points"]).mean()),
        "table_height_err_m": height_err, "table_normal_angle_deg": angle, "table_plane_frames": int(len(tail)),
        "full_sum": sums["full"][0].tolist(), "full_sumsq": sums["full"][1].tolist(), "full_count": int(sums["full"][2]),
        "fg_sum": sums["fg"][0].tolist(), "fg_sumsq": sums["fg"][1].tolist(), "fg_count": int(sums["fg"][2]),
        "T_link_opt_from_calib": t_link_opt.tolist(),
    }
    if ctx.from_dataset and pose_source not in ("droid_rgbd", "xarm5_encoders"):
        attrs.update({"source_policy": pol, "depth_scale_used": depth_corr, "table_z_used_m": table_z,
                      "gravity_base_used": gravity.tolist()})
        if pol["remove_gripper"]:
            ne = np.asarray(out["n_excluded"])
            attrs.update({"gripper_points_removed_p50": float(np.median(ne)), "gripper_points_removed_p95": float(np.percentile(ne, 95))})
    out.attrs.update(attrs)
    return {"key": key, **{k_: v for k_, v in attrs.items() if not k_.startswith(("full_", "fg_sum", "fg_count", "T_link"))}}


_CTX: Context | None = None


def _init_worker(a_dict):
    global _CTX
    _CTX = Context(argparse.Namespace(**a_dict))


def _run(key):
    return process_episode(_CTX, key)


# --------------------------------------------------------------------------- selección, verificación, control de calidad
def select_episodes(keys: list[str], spec: str) -> list[str]:
    if spec == "all":
        return keys
    if "," not in spec and spec.isdigit():          # N = cantidad, repartidos a lo largo del dataset
        n = min(int(spec), len(keys))
        return [keys[i] for i in np.unique(np.linspace(0, len(keys) - 1, n).round().astype(int))]
    want = {f"episode_{int(s)}" for s in spec.split(",")}
    miss = want - set(keys)
    if miss:
        raise SystemExit(f"ERROR: episodios inexistentes: {sorted(miss)}")
    return [k for k in keys if k in want]


def verify(summaries: list[dict], ctx: Context) -> dict:
    g = ctx.g
    ph = g["physical_check"]
    h = np.array([s["table_height_err_m"] for s in summaries], dtype=float)
    ang = np.array([s["table_normal_angle_deg"] for s in summaries], dtype=float)
    h_ok, a_ok = h[np.isfinite(h)], ang[np.isfinite(ang)]
    out = {"height_err_m": {"median": float(np.median(h_ok)) if len(h_ok) else None,
                            "p90_abs": float(np.percentile(np.abs(h_ok), 90)) if len(h_ok) else None,
                            "episodes_with_plane": int(len(h_ok)), "episodes": len(h)},
           "normal_angle_deg": {"median": float(np.median(a_ok)) if len(a_ok) else None,
                                "p90": float(np.percentile(a_ok, 90)) if len(a_ok) else None}}
    out["physical_ok"] = bool(len(h_ok) and abs(out["height_err_m"]["median"]) <= ph["height_tolerance_m"]
                              and out["normal_angle_deg"]["median"] <= ph["normal_tolerance_deg"])
    if ctx.from_dataset and ph.get("by_pose_source"):
        # dataset único: política por origen de las poses (``enforce`` decide; ``report`` solo informa)
        by = {}
        for src_name, pol in ph["by_pose_source"].items():
            mode = pol["mode"]
            tol_h = float(pol.get("height_tolerance_m", ph["height_tolerance_m"]))
            tol_a = float(pol.get("normal_tolerance_deg", ph["normal_tolerance_deg"]))
            sel = [s_ for s_ in summaries if s_.get("pose_source") == src_name]
            hh = np.array([s_["table_height_err_m"] for s_ in sel], dtype=float)
            aa = np.array([s_["table_normal_angle_deg"] for s_ in sel], dtype=float)
            hh, aa = hh[np.isfinite(hh)], aa[np.isfinite(aa)]
            med_h = float(np.median(hh)) if len(hh) else None
            med_a = float(np.median(aa)) if len(aa) else None
            within = bool(len(hh) and abs(med_h) <= tol_h and med_a <= tol_a)
            by[src_name] = {"mode": mode, "height_tolerance_m": tol_h, "normal_tolerance_deg": tol_a,
                            "episodes": len(sel), "episodes_with_plane": int(len(hh)),
                            "height_err_m_median": med_h,
                            "height_err_m_p90_abs": float(np.percentile(np.abs(hh), 90)) if len(hh) else None,
                            "normal_angle_deg_median": med_a,
                            "normal_angle_deg_p90": float(np.percentile(aa, 90)) if len(aa) else None,
                            "within_tolerance": within}
        out["by_pose_source"] = by
        out["physical_ok"] = all(v["within_tolerance"] for v in by.values() if v["mode"] == "enforce" and v["episodes"])
    return out


def qc_figures(ctx: Context, a, keys: list[str], summaries: list[dict], qc_dir: Path, ver: dict, stem: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import zarr
    qc_dir.mkdir(parents=True, exist_ok=True)
    src = zarr.open_group(ctx.dataset, mode="r")
    sc = zarr.open_group(ctx.tmp, mode="r")
    g = ctx.g
    rng = np.random.default_rng(1234)

    def save(fig, name):
        fig.savefig(qc_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(qc_dir / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    # 1. superposición sobre la imagen
    order = rng.permutation(len(keys))
    picks = []
    for i in range(12):
        k = keys[order[i % len(keys)]]
        t_len = src[k]["image"].shape[0]
        ph = ("start", "start", "middle", "start", "start", "end")[i % 6]      # 6 de 12 de inicio (donde hubo ruido)
        picks.append((k, int(t_len * {"start": 0.03 + 0.01 * (i % 3), "middle": 0.5, "end": 0.96}[ph]), ph))
    fig, axs = plt.subplots(3, 4, figsize=(16, 12.5))
    for ax, (k, t, ph) in zip(axs.ravel(), picks):
        ax.imshow(np.asarray(src[k]["image"][t]))
        e = sc[k]
        v = np.asarray(e["points_valid"][t])
        p, uv = np.asarray(e["points"][t])[v], np.asarray(e["points_uv"][t])[v]
        sct = ax.scatter(uv[:, 0], uv[:, 1], c=p[:, 2], s=5, cmap="turbo", vmin=0.1, vmax=0.8)
        fv = np.asarray(e["fg_valid"][t])
        ax.scatter(np.asarray(e["fg_uv"][t])[fv, 0], np.asarray(e["fg_uv"][t])[fv, 1], c="red", s=4)
        c0 = (g["image_size"] - 224) / 2
        ax.add_patch(Rectangle((c0, c0), 224, 224, fill=False, ec="white", lw=1, ls="--"))
        ax.set_title(f"{k} t={t} ({ph}); full {int(v.sum())}, fg {int(fv.sum())}", fontsize=8)
        ax.axis("off")
    fig.colorbar(sct, ax=axs, shrink=0.5, label="camera depth z (m)")
    fig.suptitle(f"{stem}: full cloud (colored by depth) and foreground (red) on the 256x256 image; dashed = 224 crop")
    save(fig, "qc_overlay")

    # 2. vistas en el marco base
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for col, k in enumerate(keys[:: max(1, len(keys) // 3)][:3]):
        t = int(src[k]["state"].shape[0] * 0.95)
        e = sc[k]
        T = np.asarray(e["cam_pose_base"][t], dtype=np.float64)
        for nm, c, s in (("points", "tab:blue", 3), ("fg_points", "red", 4)):
            vv = np.asarray(e["points_valid" if nm == "points" else "fg_valid"][t])
            pb = np.asarray(e[nm][t])[vv] @ T[:3, :3].T + T[:3, 3]
            axs[0, col].scatter(pb[:, 0], pb[:, 1], c=c, s=s)
            axs[1, col].scatter(pb[:, 0], pb[:, 2], c=c, s=s)
        (x0, x1), (y0, y1), (z0, z1) = ctx.box
        axs[0, col].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="k", ls="--"))
        axs[1, col].add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec="k", ls="--"))
        axs[1, col].axhline(ctx.table_z, color="g", lw=1, label="table_z")
        axs[0, col].plot(*T[:2, 3], "k^", ms=8)
        axs[1, col].plot(T[0, 3], T[2, 3], "k^", ms=8)
        axs[0, col].set(title=f"{k} t={t} top view (x-y)", xlabel="x (m)", ylabel="y (m)", aspect="equal")
        axs[1, col].set(title="side view (x-z)", xlabel="x (m)", ylabel="z (m)", aspect="equal")
        axs[1, col].legend(fontsize=7)
    fig.suptitle(f"{stem}: clouds in link_base (blue full, red foreground), work box dashed, camera = triangle")
    save(fig, "qc_base_views")

    # 3. histogramas
    nv = np.concatenate([np.asarray(sc[k]["n_valid"]) for k in keys])
    fn = np.concatenate([np.asarray(sc[k]["fg_n"]) for k in keys])
    phase = np.concatenate([np.minimum((np.arange(sc[k]["n_valid"].shape[0]) * 3 // sc[k]["n_valid"].shape[0]), 2)
                            for k in keys])
    hh = np.array([s["table_height_err_m"] for s in summaries]) * 1000
    aa = np.array([s["table_normal_angle_deg"] for s in summaries])
    dtm = np.array([np.nan if s["assoc_dt_max_s"] is None else s["assoc_dt_max_s"] for s in summaries]) * 1000
    dtm = dtm[np.isfinite(dtm)]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
    axs[0, 0].hist(nv, bins=40); axs[0, 0].set(title="valid points per frame (full)", xlabel="points", ylabel="frames")
    axs[0, 1].hist(fn, bins=40); axs[0, 1].set(title="foreground points per frame", xlabel="points", ylabel="frames")
    fr = [(fn[phase == i] >= g["fg_min_points"]).mean() for i in range(3)]
    axs[0, 2].bar(["first third", "middle third", "last third"], fr)
    axs[0, 2].set(title=f"usable foreground fraction (>= {g['fg_min_points']} pts)", ylim=(0, 1))
    axs[1, 0].hist(hh[np.isfinite(hh)], bins=30)
    axs[1, 0].set(title="table plane height error per episode", xlabel="mm", ylabel="episodes")
    axs[1, 1].hist(aa[np.isfinite(aa)], bins=30)
    axs[1, 1].set(title="table normal vs gravity_base per episode", xlabel="deg", ylabel="episodes")
    axs[1, 2].hist(dtm if len(dtm) else [0.0], bins=30); axs[1, 2].set(title="max |t_rgb - t_depth| per episode", xlabel="ms", ylabel="episodes")
    fig.suptitle(f"{stem}: geometry-target quality ({len(keys)} episodes)")
    save(fig, "qc_histograms")
    fgc = np.concatenate([np.asarray(sc[k]["fg_cand"]) for k in keys])
    fg_third = {"fg_cand_mean_by_third": [float(fgc[phase == i].mean()) for i in range(3)],
                "fg_n_mean_by_third": [float(fn[phase == i].mean()) for i in range(3)]}
    # normalización: las sumas guardadas contra un cálculo directo en 2 episodios
    norm = []
    for k in keys[:2]:
        e = sc[k]
        d = {}
        for nm, pk, vk in (("full", "points", "points_valid"), ("fg", "fg_points", "fg_valid")):
            pts = np.asarray(e[pk])[np.asarray(e[vk])].astype(np.float64)
            a_ = dict(e.attrs)
            d[nm] = {"count_equal": int(len(pts)) == int(a_[f"{nm}_count"]),
                     "max_rel_diff_sum": float(np.max(np.abs(pts.sum(0) - a_[f"{nm}_sum"]) /
                                                      np.maximum(np.abs(pts.sum(0)), 1e-12))),
                     "max_rel_diff_sumsq": float(np.max(np.abs((pts ** 2).sum(0) - a_[f"{nm}_sumsq"]) /
                                                        np.maximum((pts ** 2).sum(0), 1e-12)))}
        norm.append({"episode": k, **d})
    rep = {"episodes": len(keys), "foreground_by_third": fg_third, "normalization_check": norm, "frames": int(len(nv)),
           "frames_without_depth": int(sum(len(s_["frames_without_depth"]) for s_ in summaries)),
           "n_valid": {"p5": float(np.percentile(nv, 5)), "p50": float(np.percentile(nv, 50)),
                       "p95": float(np.percentile(nv, 95)), "min": int(nv.min()),
                       "frac_ge_min_full_valid": float((nv >= g["verification"]["min_full_valid"]).mean())},
           "fg_n": {"p5": float(np.percentile(fn, 5)), "p50": float(np.percentile(fn, 50)),
                    "p95": float(np.percentile(fn, 95))},
           "fg_usable_fraction": {"all": float((fn >= g["fg_min_points"]).mean()),
                                  "by_third": [float(x) for x in fr]},
           "assoc_dt_max_ms": ({"median": float(np.median(dtm)), "max": float(dtm.max())} if len(dtm) else None),
           "physical": ver}
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--frames-cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--params", default=str(DEFAULT_PARAMS))
    ap.add_argument("--alignment", default=str(DEFAULT_ALIGNMENT))
    ap.add_argument("--table-markers", default=str(DEFAULT_MARKERS))
    ap.add_argument("--home-params", default=str(DEFAULT_HOME))
    ap.add_argument("--bridge-params", default=str(REPO / "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml"))
    ap.add_argument("--raw-dataset", default="", help="crudo con los sellos; defecto: attrs['raw_dataset'] de cada episodio")
    ap.add_argument("--droid-dir", default=str(REPO / "experiments/v8_validation/demonstrations_real_v8/droid"))
    ap.add_argument("--start-poses",
                    default=str(REPO / "experiments/v8_validation/demonstrations_real_v8/start_poses.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", default="all", help="all | N (cantidad, repartidos) | lista 0,5,9")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--qc-dir", default=str(DEFAULT_QC))
    ap.add_argument("--from-dataset", action="store_true",
                    help="dataset único: profundidad (depth) y pose de la cámara (cam_pose_base) del propio dataset, "
                         "sin caché ni DROID")
    ap.add_argument("--tool-places", default="", help="outlines of the tools of each demonstration (tools/sim/celda_xarm5/tool_places.sh): only the "
                                                      "one that is asked for is rebuilt")
    ap.add_argument("--source-name", default="", help="ruta que se registra como source_dataset (si el armado se hace "
                                                       "en una carpeta de trabajo y luego se mueve)")
    a = ap.parse_args(argv)

    import zarr
    t0 = time.time()
    ctx = Context(a)
    src = zarr.open_group(ctx.dataset, mode="r")
    keys_all = sorted(src.group_keys(), key=lambda k: int(k.split("_")[1]))
    keys = select_episodes(keys_all, a.episodes)
    out = Path(a.out).resolve()
    tmp = Path(ctx.tmp)
    if tmp.exists():
        shutil.rmtree(tmp)
    zarr.open_group(str(tmp), mode="w")
    aw = dict(vars(a))
    summaries, failed = [], []
    with cf.ProcessPoolExecutor(max_workers=max(1, a.workers), mp_context=mp.get_context("spawn"),
                                initializer=_init_worker, initargs=(aw,)) as ex:
        futs = {ex.submit(_run, k): k for k in keys}
        for n, f in enumerate(cf.as_completed(futs), 1):
            try:
                summaries.append(f.result())
                print(f"[{n}/{len(keys)}] {futs[f]} T={summaries[-1]['T']} ({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append((futs[f], repr(e)))
                print(f"ERROR {futs[f]}: {e!r}", flush=True)
    if failed:
        print(f"FALLARON {len(failed)} episodios; se deja {tmp}", file=sys.stderr)
        return 1
    summaries.sort(key=lambda s: int(s["key"].split("_")[1]))
    ver = verify(summaries, ctx)
    sc_root = zarr.open_group(str(tmp), mode="r+")
    stem = Path(a.dataset).stem
    rep = qc_figures(ctx, a, keys, summaries, Path(a.qc_dir), ver, stem)
    g = ctx.g
    frac_ok = rep["n_valid"]["frac_ge_min_full_valid"] >= g["verification"]["min_full_valid_fraction"]
    norm_ok = all(v["count_equal"] and v["max_rel_diff_sum"] < 1e-9 and v["max_rel_diff_sumsq"] < 1e-9
                  for n_ in rep["normalization_check"] for v in (n_["full"], n_["fg"]))
    rep["pose_reconstruction"] = {
        "max_err_pos_mm": _nan_stat(np.nanmax, np.array([np.nan if s_["pose_recon_max_err_pos_mm"] is None else s_["pose_recon_max_err_pos_mm"] for s_ in summaries], dtype=float)),
        "max_err_quat": _nan_stat(np.nanmax, np.array([np.nan if s_["pose_recon_max_err_quat"] is None else s_["pose_recon_max_err_quat"] for s_ in summaries], dtype=float)),
        "sources": sorted({s_["camera_pose_source"] for s_ in summaries})}
    passed = bool(ver["physical_ok"] and frac_ok and norm_ok)
    rep["verification"] = {"physical_ok": ver["physical_ok"], "min_full_valid_ok": bool(frac_ok),
                           "normalization_ok": bool(norm_ok), "passed": passed}
    elapsed = time.time() - t0
    foot = [{"episode": s["key"], "T": s["T"]} for s in summaries]
    stamps = {k: [float(src[k]["image_stamp"][0]), float(src[k]["image_stamp"][-1])] for k in keys}
    for f_ in foot:
        f_["first_last_image_stamp"] = stamps[f_["episode"]]
    sc_root.attrs.update({
        "sidecar_version": SIDECAR_VERSION, "source_dataset": a.source_name or str(Path(a.dataset)),
        "mode": "from_dataset" if ctx.from_dataset else "frames_cache", "n_episodes": len(keys),
        "fingerprint": foot, "params_yaml": g, "extrinsic_tcp_to_camera_link": {
            "xyz_m": ctx.alignment["tcp_to_camera_xyz_m"], "rpy_rad": ctx.alignment["tcp_to_camera_rpy_rad"]},
        "camera_frame_of_points": "camera_color_optical_frame (x right, y down, z forward)",
        "pose_chain": ("cam_pose_base of the dataset (real camera pose in link_base)" if ctx.from_dataset else
                       "T_base_opt = T_base_tcp(state + home) @ T_tcp_camera_link @ T_link_opt(calib.json)"),
        "home_xyz_m": ctx.home, "table_z_m": ctx.table_z, "gravity_base": ctx.gravity.tolist(),
        "depth_scale_correction": ctx.depth_corr, "image_resize_method": "cv2.INTER_AREA (RGB 640x480 -> 256x256)",
        "depth_resize": ("cv2.INTER_NEAREST (640x480 -> 256x256, done when building the dataset)" if ctx.from_dataset
                         else "nearest at pixel centers"),
        "fps_order": "greedy", "workspace_box_base_m": [list(b) for b in ctx.box],
        "created": dt.datetime.now().isoformat(timespec="seconds"), "command": " ".join(sys.argv),
        "verification": rep["verification"], "build_seconds": elapsed})
    qc = Path(a.qc_dir)
    (qc / "qc_report.json").write_text(json.dumps(rep, indent=2))
    (qc / "README.md").write_text(
        f"# Geometry targets QC: {stem}\n\nComando:\n\n```\n{' '.join(sys.argv)}\n```\n\n"
        f"Resultado: {'PASA' if passed else 'FALLA'} (ver `qc_report.json`). Figuras: `qc_overlay`, `qc_base_views`, "
        f"`qc_histograms` (PNG 300 DPI y PDF).\n\n- Episodios: {rep['episodes']}, cuadros: {rep['frames']}\n"
        f"- Puntos válidos (nube completa) p5/p50/p95: {rep['n_valid']['p5']:.0f}/{rep['n_valid']['p50']:.0f}/"
        f"{rep['n_valid']['p95']:.0f}\n- Primer plano p5/p50/p95: {rep['fg_n']['p5']:.0f}/{rep['fg_n']['p50']:.0f}/"
        f"{rep['fg_n']['p95']:.0f}; utilizable {rep['fg_usable_fraction']['all']:.3f}\n"
        f"- Plano de la mesa: altura mediana {ver['height_err_m']['median']*1000:.1f} mm, normal mediana "
        f"{ver['normal_angle_deg']['median']:.2f} deg\n")
    print(json.dumps(rep["verification"]), f"({elapsed:.0f} s)")
    if not passed:
        print(f"VERIFICACIÓN FALLIDA: se deja {tmp} y no se toca {out}", file=sys.stderr)
        return 2
    if out.exists():
        old = out.with_name(out.name + ".old")
        out.rename(old)
        tmp.rename(out)
        shutil.rmtree(old)
    else:
        tmp.rename(out)
    print(f"OK: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
