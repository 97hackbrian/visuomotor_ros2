#!/usr/bin/env python3
"""Dataset de entrenamiento ÚNICO (v8 + v9 + Free-Drive) con profundidad por cuadro y pose real de la cámara.

Fusiona tres derivados ya armados (SOLO LECTURA) en un zarr nuevo:

* ``v8``: copia congelada ``demonstrations_real_v8_xarm5_<fecha>.zarr`` (poses de DROID-SLAM); su profundidad sale de la
  caché de cuadros (``datasets/vio_frames/<crudo>/<episodio>/``), emparejada por ``image_stamp``.
* ``v9``: ``demonstrations_real_v9_xarm5.zarr`` (mismo pipeline y formato que v8; caché, trayectorias de DROID y poses de
  inicio PROPIAS).
* ``fd``: ``demonstrations_freedrive_v1_xarm5.zarr`` (poses de los encoders; la profundidad ya viene en el episodio).

Orden: v8, v9, fd; se numeran ``episode_0..N-1``. Cada episodio conserva los arreglos de la fuente (``image``, ``state``,
``action``, ``timestamp``, ``image_stamp``, ``pose_stamp`` y, si existen, ``inliers``, ``lost``, ``joints``), copiados
byte a byte (mismos chunks y compresión), y agrega:

* ``depth`` (T, 256, 256) uint16 mm, de SENSOR (sin el factor de profundidad 0,986), reducida de 640x480 con
  ``cv2.INTER_NEAREST`` como la de Free-Drive (chunks (1, 256, 256), Blosc zstd nivel 3); los cuadros sin profundidad quedan
  en 0 y se listan en ``frames_without_depth``;
* ``cam_pose_base`` (T, 4, 4) float32: pose REAL de la cámara (marco óptico del color) en ``link_base``, sin la proyección
  al plano del brazo. En v8/v9 se reconstruye con ``build_geometry_targets.droid_camera_poses`` (que comprueba que
  reproduce el ``state``); en Free-Drive, con ``camera_pose_base`` desde los encoders.

Atributos por episodio: los de la fuente más ``source``, ``source_dataset``, ``source_episode``, ``pose_source``,
``episode_kind``, ``height_class``, ``tool_height_m`` (medida con la profundidad, ver ``combined_dataset_lib``),
``camera_K_640``, ``camera_K_256`` y ``depth_scale_correction``. La raíz lleva las convenciones de la copia de v8
(``xarm5_conversion``) y ``combined_dataset`` (composición, fuentes con huella, límites de alcance y comando).

Salidas junto a ``--dst``: ``<dst>_episodes.csv`` y ``<dst>_val_episodes.json`` (para ``train.py --val_episodes_file``).
Se escribe en ``<dst>.tmp``, se comprueba y solo entonces reemplaza a ``<dst>``; con la comprobación fallida deja
``<dst>.tmp`` y no toca ``<dst>``.

    python3 tools/xarm5/build_combined_training_set.py --dst datasets/demonstrations_real_v8v9fd_xarm5.zarr
    python3 tools/xarm5/build_combined_training_set.py --check datasets/<dataset>.zarr [--aux <lote geom>.zarr]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "visuomotor_bringup"))
sys.path.insert(0, str(REPO / "visuomotor_core"))

import build_geometry_targets as G  # noqa: E402
import combined_dataset_lib as L  # noqa: E402

BUILD_VERSION = 1
ALLOWED_POSE_SOURCES = ("droid_rgbd", "xarm5_encoders")
DEFAULT_DST = REPO / "datasets/demonstrations_real_v8v9fd_xarm5.zarr"
DEFAULT_V8 = REPO / "datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr"
DEFAULT_V9 = REPO / "datasets/demonstrations_real_v9_xarm5.zarr"
DEFAULT_FD = REPO / "datasets/demonstrations_freedrive_v1_xarm5.zarr"
DEFAULT_V8_META = REPO / "visuomotor_core/outputs/train_real_v8x5_relative_ee_e400/training_meta.json"
CONV_KEYS = ("home_xyz_m", "home_rpy_rad", "quaternion_reference_xyzw", "quaternion_hemisphere", "relative_coordinates",
             "orientation_mode")
CSV_COLUMNS = ("name", "source", "source_episode", "raw_episode", "pose_source", "episode_kind", "height_class",
               "tool_height_m", "support_raised", "support_raise_m", "tool_height_above_base_table_m", "frames", "done_frames", "val")


# --------------------------------------------------------------------------- utilidades
def nat_key(name: str):
    return L._nat_key(name)


def episode_keys(root) -> list[str]:
    return sorted((k for k in root.group_keys() if k.startswith("episode_")), key=nat_key)


def jsonable(o):
    """Atributos de zarr: numpy -> tipos de Python; NaN -> None."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def fingerprint(root, keys: list[str]) -> str:
    """Huella de una fuente: sha256 de (episodio, T, primer y último ``image_stamp``) y de la marca de tiempo de la conversión."""
    h = hashlib.sha256()
    conv = dict(root.attrs).get("xarm5_conversion", {})
    h.update(json.dumps(conv.get("timestamp"), sort_keys=True).encode())
    for k in keys:
        st = root[k]["image_stamp"]
        h.update(f"{k}|{st.shape[0]}|{float(st[0]):.6f}|{float(st[-1]):.6f}".encode())
    return h.hexdigest()


def check_conventions(refs: dict) -> dict:
    """Todas las fuentes deben compartir home, referencia del cuaternión, hemisferio, coordenadas relativas y modo de
    orientación. ``refs`` = {etiqueta: xarm5_conversion}. Devuelve las de la primera; lanza ValueError si difieren."""
    labels = list(refs)
    base = refs[labels[0]]
    for lab in labels[1:]:
        for k in CONV_KEYS:
            a, b = base.get(k), refs[lab].get(k)
            same = (np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=0, atol=1e-9)
                    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) else a == b)
            if not same:
                raise ValueError(f"convención {k} distinta entre {labels[0]} ({a}) y {lab} ({b}): no se fusionan")
    return base


def _utc_to_epoch(s) -> float | None:
    """'2026-12-05T16:57:32Z' -> segundos Unix (None si no hay)."""
    if not s:
        return None
    return dt.datetime.strptime(str(s), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()


def copy_array_dir(src: Path, dst: Path) -> None:
    """Copia la carpeta de un arreglo zarr (``.zarray``, ``.zattrs`` y chunks) SIN heredar permisos: las fuentes
    congeladas son de solo lectura y la copia debe poder borrarse y reemplazarse."""
    for d, _, files in os.walk(src):
        out = dst / Path(d).relative_to(src)
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copyfile(Path(d) / f, out / f)


# --------------------------------------------------------------------------- trabajador (un episodio)
_CTX: dict = {}


def _context(task: dict):
    """Context de ``build_geometry_targets`` por fuente (caché del proceso)."""
    lab = task["label"]
    if lab not in _CTX:
        a = argparse.Namespace(**task["ctx_args"])
        _CTX[lab] = G.Context(a)
    return _CTX[lab]


def build_one(task: dict) -> dict:
    """Copia un episodio de la fuente al destino y agrega ``depth``, ``cam_pose_base`` y los atributos nuevos."""
    import cv2
    import zarr
    from numcodecs import Blosc

    g = task["g"]
    lab = task["label"]
    size = int(g["image_size"])
    src_root = zarr.open_group(task["src"], mode="r")
    src = src_root[task["key"]]
    attrs = dict(src.attrs)
    t_len = int(src["state"].shape[0])
    ctx = _context(task)
    # convenciones por episodio = las de la raíz
    for k, want in task["conv_check"].items():
        got = attrs.get(k)
        if got is not None and not (np.allclose(got, want) if isinstance(want, list) else got == want):
            raise RuntimeError(f"{task['key']}: {k} = {got} distinto de la convención del dataset único ({want})")

    dst_root = zarr.open_group(task["tmp"], mode="r+")
    dst = dst_root.create_group(task["new"])
    src_dir, dst_dir = Path(task["src"]) / task["key"], Path(task["tmp"]) / task["new"]
    for name in src.array_keys():
        if name != "depth":                               # mismos chunks y compresión, byte a byte
            copy_array_dir(src_dir / name, dst_dir / name)
    comp = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)
    dep = dst.create_dataset("depth", shape=(t_len, size, size), chunks=(1, size, size), dtype="u2", compressor=comp)
    state = np.asarray(src["state"], dtype=np.float64)
    unit_m = 0.001
    pose_source = str(attrs.get("pose_source", ""))
    if pose_source not in ALLOWED_POSE_SOURCES:
        raise RuntimeError(f"{task['key']}: pose_source {pose_source!r} no admitido")

    if task["kind"] == "droid":
        raw = attrs["raw_episode"]
        folder = Path(task["cache"]) / raw
        calib = json.loads((folder / "calib.json").read_text())
        t_link_opt = np.asarray(calib["T_link_opt"], dtype=np.float64)
        k640, w640, h640 = list(map(float, calib["K"])), int(calib["width"]), int(calib["height"])
        if abs(float(calib["depth_scale"]) - 1.0 / unit_m) > 1e-9:
            raise RuntimeError(f"{task['key']}: depth_scale {calib['depth_scale']} != {1.0 / unit_m}")
        _, assoc, k, no_depth, _, _ = G.match_cache_depth(folder, np.asarray(src["image_stamp"], dtype=np.float64), g,
                                                          task["key"], raw)
        for s0 in range(0, t_len, 64):
            s1 = min(t_len, s0 + 64)
            batch = np.zeros((s1 - s0, size, size), np.uint16)
            for i in range(s0, s1):
                if not no_depth[i]:
                    d = cv2.imread(str(folder / assoc[k[i]][3]), cv2.IMREAD_UNCHANGED)
                    if d is None or d.shape != (h640, w640) or d.dtype != np.uint16:
                        raise RuntimeError(f"{task['key']}: PNG de profundidad inválido en el cuadro {i}")
                    batch[i - s0] = cv2.resize(d, (size, size), interpolation=cv2.INTER_NEAREST)
            dep[s0:s1] = batch
        cam, err_p, err_q = G.droid_camera_poses(ctx, attrs, raw, state, t_link_opt)
        if err_p > ctx.pr["max_err_pos_mm"] or err_q > ctx.pr["max_err_quat"]:
            raise RuntimeError(f"{task['key']}: la pose reconstruida no reproduce el state ({err_p:.5f} mm, {err_q:.2e})")
        cam_src = "droid_rgbd_unprojected"
        episode_kind = {"v8": "v8_mesa", "v9": "v9_libre"}.get(lab, f"{lab}_droid")
        height_class = {"v8": "mesa", "v9": "desconocida"}.get(lab, "desconocida")
    else:                                                 # free-drive: profundidad ya en 256x256 (INTER_NEAREST)
        cam_attr = attrs["camera"]
        k640, w640, h640 = list(map(float, cam_attr["K"])), int(cam_attr["width"]), int(cam_attr["height"])
        if abs(float(cam_attr.get("depth_unit_m", unit_m)) - unit_m) > 1e-12 or not cam_attr.get("record_depth", True):
            raise RuntimeError(f"{task['key']}: profundidad de Free-Drive no admitida ({cam_attr})")
        sd = src["depth"]
        if tuple(sd.shape) != (t_len, size, size):
            raise RuntimeError(f"{task['key']}: depth {sd.shape}")
        for s0 in range(0, t_len, 64):
            dep[s0:s0 + 64] = np.asarray(sd[s0:s0 + 64])
        t_link_opt = np.asarray(task["fd_t_link_opt"], dtype=np.float64)
        cam = np.stack([G.camera_pose_base(state[i], ctx.home, ctx.t_tcp_link, t_link_opt) for i in range(t_len)])
        err_p = err_q = None
        cam_src = "state_xarm5_encoders"
        episode_kind = str(attrs.get("episode_kind", "fd"))
        height_class = str(attrs.get("height_class", "desconocida"))
        no_depth = np.array([not np.asarray(dep[i]).any() for i in range(t_len)])
    if not np.isfinite(cam).all():
        raise RuntimeError(f"{task['key']}: cam_pose_base no finita")
    camds = dst.create_dataset("cam_pose_base", shape=(t_len, 4, 4), chunks=(min(t_len, 256), 4, 4), dtype="f4")
    camds[:] = cam.astype(np.float32)

    k256 = L.k256_from_k640(k640, w640, h640, size)
    depth_all = np.asarray(dep[:])
    no_depth = ~depth_all.reshape(t_len, -1).any(1)
    intr256 = L.intr_from_k9(k256)
    th_plane = L.tool_height_from_depth(depth_all, intr256, g, ctx.depth_corr, unit_m, seed=int(g["seed"]))   # secundario
    zt = L.table_z_start(depth_all, cam, intr256, g, ctx.depth_corr, unit_m, seed=int(g["seed"]))
    # D1 empieza donde terminó el episodio anterior y no ve la mesa al inicio: su z_mesa se completa en el proceso
    # principal con la mediana de la fuente (``differential_source_table``); lo mismo si el inicio no dio plano
    deferred = episode_kind == "D1" or zt["z_table_m"] is None
    th = {"method": "pending", "tool_height_m": None, "tool_height_iqr_m": None, "cam_to_tool_m": None, "z_tool_m": None,
          "n_tool_points": 0, "threshold_m": None}
    if not deferred:
        th = L.tool_height_differential(depth_all, cam, intr256, g, ctx.depth_corr, unit_m, zt["z_table_m"],
                                        seed=int(g["seed"]))
        th["method"] = "differential" if th["tool_height_m"] is not None else "none"
    done = np.asarray(src["action"][:, 8]) > 0.5
    n_det = min(int(g["support_raise"]["n_frames"]) + 4, t_len)
    edge = L.support_edge_episode(np.asarray(src["image"][:n_det]), depth_all[:n_det], intr256, g, ctx.depth_corr, unit_m,
                                  cam[:n_det], seed=int(g["seed"]))
    time_key = attrs.get("timestamp") if task["kind"] == "droid" else _utc_to_epoch(attrs.get("raw_created_utc"))
    new_attrs = dict(attrs)
    for k_ in ("source_dataset", "source_episode"):
        if k_ in new_attrs:
            new_attrs[f"upstream_{k_}"] = new_attrs[k_]
    new_attrs.update({
        "source": lab, "source_dataset": str(task["src_rel"]), "source_episode": task["key"], "pose_source": pose_source,
        "episode_kind": episode_kind, "height_class": height_class,
        "tool_height_m": th["tool_height_m"], "tool_height_method": th["method"],
        "tool_height_iqr_m": th["tool_height_iqr_m"], "final_cam_to_tool_m": th["cam_to_tool_m"],
        "z_table_start_m": zt["z_table_m"], "z_table_start_iqr_m": zt["z_table_iqr_m"], "z_tool_m": th["z_tool_m"],
        "n_tool_points": th["n_tool_points"], "tool_height_threshold_m": th["threshold_m"],
        "tool_height_plane_m": th_plane["tool_height_m"], "tool_height_plane_method": th_plane["method"],
        "tool_height_plane_iqr_m": th_plane["tool_height_iqr_m"], "final_cam_to_tool_plane_m": th_plane["final_cam_to_tool_m"],
        "camera_K_640": k640, "camera_K_256": k256, "camera_image_size_640": [w640, h640],
        "depth_scale_correction": float(ctx.depth_corr), "depth_unit_m": unit_m,
        "depth_resize": "cv2.INTER_NEAREST (640x480 -> 256x256); sensor depth, without the depth_scale_correction factor",
        "frames_without_depth": np.flatnonzero(no_depth).tolist(),
        "depth_valid_frame_fraction": float(1.0 - no_depth.mean()),
        "cam_pose_source": cam_src, "cam_pose_recon_err_pos_mm": err_p, "cam_pose_recon_err_quat": err_q,
        "T_link_opt": t_link_opt.tolist(),
        "support_raise_edge_m": edge["edge_height_m"], "support_edge_z_base_m": edge["edge_z_base_m"],
        "support_edge_n_yellow": edge["n_yellow"], "support_time_key": time_key,
        "cam_pose_frame": "camera_color_optical_frame in link_base (x right, y down, z forward), NOT projected to arm_plane",
    })
    dst.attrs.update(jsonable(new_attrs))
    home = np.asarray(attrs.get("home_xyz_m", ctx.home), dtype=np.float64)
    return {"new": task["new"], "source": lab, "source_episode": task["key"], "raw_episode": attrs.get("raw_episode", ""),
            "pose_source": pose_source, "episode_kind": episode_kind, "height_class": height_class,
            "tool_height_m": th["tool_height_m"], "frames": t_len, "done_frames": int(done.sum()),
            "final_xyz": (state[-1, :3] + home).tolist(), "method": th["method"], "deferred": bool(deferred),
            "z_table_start_m": zt["z_table_m"], "tool_height_plane_m": th_plane["tool_height_m"],
            "final_cam_to_tool_m": th["cam_to_tool_m"], "edge_height_m": edge["edge_height_m"],
            "edge_z_base_m": edge["edge_z_base_m"], "raised_detector": L.classify_edge(edge["edge_height_m"], g["support_raise"]),
            "time_key": time_key, "raw_bag": attrs.get("raw_bag"),
            "frames_without_depth": int(no_depth.sum())}


def resolve_support_raise(rows: list[dict], g: dict, labels: list[str], labels_file: dict | None = None,
                          labels_source: str = "v9") -> dict:
    """Mesa elevada por episodio (``support_raised``, ``support_raise_m``, ``support_raise_method``).

    * Free-Drive: la z de la mesa al inicio con la pose EXACTA de los encoders, sobre la de los episodios sin elevar
      (mediana de los valores a menos de 5 cm del mínimo); elevada si la diferencia pasa ``encoders_threshold_m``.
    * Los demás (v8, v9) y los Free-Drive sin plano al inicio (D1): detector del borde amarillo (sin pose).
    * Sin dato: vecinos en el tiempo (los cambios de plataforma forman bloques contiguos).
    * ``labels_file`` (JSON con ``episodes``: {raw_episode: {raised, raised_detector, changed_by_smoothing}}): las etiquetas
      de la fuente ``labels_source`` salen de él por ``raw_episode`` (``support_raise_method`` = ``labels_file:<método del
      detector>``); los episodios que no figuren conservan la regla anterior.
    ``support_raise_m`` = ``delta_z_m`` si elevada y 0 si no.
    """
    cfg = g["support_raise"]
    dz = float(cfg["delta_z_m"])
    info = {}
    for lab in labels:
        rs = [r for r in rows if r["source"] == lab]
        rs.sort(key=lambda r: (r["time_key"] is None, r["time_key"] or 0, nat_key(r["new"])))
        flags, how, measured = {}, {}, {}
        if lab == "fd":
            z = np.array([r["z_table_start_m"] for r in rs if r["z_table_start_m"] is not None and not r["deferred"]])
            ref = float(np.median(z[z < z.min() + 0.05])) if len(z) else None
            info[lab] = {"reference_z_table_m": ref}
        for r in rs:
            f, m = r["raised_detector"], "yellow_panel_edge"
            if lab == "fd" and ref is not None and r["z_table_start_m"] is not None and not r["deferred"]:
                measured[r["new"]] = r["z_table_start_m"] - ref
                f, m = bool(measured[r["new"]] > float(cfg["encoders_threshold_m"])), "encoders_table_plane"
            flags[r["new"]], how[r["new"]] = f, m
        n_labels = n_changed = 0
        for r in rs:
            ent = (labels_file or {}).get("episodes", {}).get(r["raw_episode"]) if lab == labels_source else None
            r["changed_by_smoothing"] = None
            if ent is not None:                       # el archivo anula al detector (y a los encoders) de este episodio
                flags[r["new"]], how[r["new"]] = bool(ent["raised"]), f"labels_file:{how[r['new']]}"
                r["changed_by_smoothing"] = bool(ent.get("changed_by_smoothing", False))
                n_labels += 1
                n_changed += int(r["changed_by_smoothing"])
        if labels_file is not None and lab == labels_source:
            info.setdefault(lab, {})["labels_file"] = {"episodes_in_file": len(labels_file.get("episodes", {})), "applied": n_labels,
                                                       "changed_by_smoothing": n_changed, "method": labels_file.get("method"),
                                                       "not_in_file": len(rs) - n_labels}
        order = [r["new"] for r in rs]
        res, how2 = L.resolve_with_neighbors(order, flags)
        for r in rs:
            r["support_raised"] = res[r["new"]]
            r["support_raise_method"] = how[r["new"]] if flags[r["new"]] is not None else how2[r["new"]]
            r["support_raise_m"] = dz if res[r["new"]] else (0.0 if res[r["new"]] is not None else None)
            r["support_raise_measured_m"] = measured.get(r["new"])
        info.setdefault(lab, {})["blocks"] = [
            {"first": rs[a]["new"], "last": rs[b]["new"], "n": b - a + 1,
             "first_source_episode": rs[a]["source_episode"], "last_source_episode": rs[b]["source_episode"],
             "first_raw_episode": rs[a]["raw_episode"], "last_raw_episode": rs[b]["raw_episode"],
             "first_bag": rs[a].get("raw_bag"), "last_bag": rs[b].get("raw_bag"),
             "first_time_utc": _fmt_utc(rs[a]["time_key"]), "last_time_utc": _fmt_utc(rs[b]["time_key"]),
             "episodes": [x["new"] for x in rs[a:b + 1]]}
            for a, b in L.raised_blocks(order, res)]
        info[lab].update(episodes=len(rs), raised=int(sum(bool(r["support_raised"]) for r in rs)),
                         undecided=int(sum(r["support_raised"] is None for r in rs)),
                         methods={k: sum(r["support_raise_method"] == k for r in rs) for k in sorted({r["support_raise_method"] for r in rs})})
        if lab == "fd":      # matriz de confusión del detector amarillo contra la verdad de los encoders
            c = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "undecided": 0}
            for r in rs:
                if r["new"] in measured:
                    t = bool(measured[r["new"]] > float(cfg["encoders_threshold_m"]))
                    p = r["raised_detector"]
                    c["undecided" if p is None else ("tp" if t and p else "fn" if t else "fp" if p else "tn")] += 1
            info[lab]["yellow_detector_vs_encoders"] = c
    return info


def _fmt_utc(ts) -> str | None:
    return None if ts is None else dt.datetime.fromtimestamp(float(ts), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def apply_support_correction(tmp: str, rows: list[dict], dz: float, sources: list[str]) -> dict:
    """Sube en ``dz`` la z de ``state``, ``action`` y ``cam_pose_base`` de los episodios elevados de ``sources`` (v9: la
    pose se ancló a los ArUco a su altura calibrada y toda la trayectoria quedó ~dz más baja). Atributo
    ``pose_z_correction_m``. Los demás episodios llevan ``pose_z_correction_m`` = 0. Devuelve las medianas de la z del borde
    amarillo en la base, por grupo, antes y después."""
    import zarr
    root = zarr.open_group(tmp, mode="r+")
    for r in rows:
        e = root[r["new"]]
        corr = bool(r["support_raised"]) and r["source"] in sources
        if corr:
            for name, col in (("state", 2), ("action", 2)):
                a = np.asarray(e[name][:])
                a[:, col] += np.float32(dz)
                e[name][:] = a
            cp = np.asarray(e["cam_pose_base"][:])
            cp[:, 2, 3] += np.float32(dz)
            e["cam_pose_base"][:] = cp
        up = {"pose_z_correction_m": dz if corr else 0.0, "support_raised": r["support_raised"],
              "support_raise_m": r["support_raise_m"], "support_raise_method": r["support_raise_method"],
              "support_raise_measured_m": r["support_raise_measured_m"], "support_raise_detector": r.get("raised_detector"),
              "support_raise_changed_by_smoothing": r.get("changed_by_smoothing"),
              "tool_height_above_base_table_m": (None if r["tool_height_m"] is None or r["support_raise_m"] is None
                                                 else r["tool_height_m"] + r["support_raise_m"]),
              "support_edge_z_base_corrected_m": (None if r["edge_z_base_m"] is None else r["edge_z_base_m"] + (dz if corr else 0.0))}
        e.attrs.update(jsonable(up))
        r["pose_z_correction_m"] = dz if corr else 0.0
        r["tool_height_above_base_table_m"] = up["tool_height_above_base_table_m"]
        r["edge_z_base_corrected_m"] = up["support_edge_z_base_corrected_m"]
    out = {}
    for lab in sorted({r["source"] for r in rows}):
        for flag in (False, True):
            sel = [r for r in rows if r["source"] == lab and bool(r["support_raised"]) == flag and r["edge_z_base_m"] is not None]
            if sel:
                out[f"{lab}/{'raised' if flag else 'not_raised'}"] = {
                    "n": len(sel), "edge_z_base_before_m_median": float(np.median([r["edge_z_base_m"] for r in sel])),
                    "edge_z_base_after_m_median": float(np.median([r["edge_z_base_corrected_m"] for r in sel]))}
    return out


def complete_deferred_tool_heights(tmp: str, rows: list[dict], g: dict, labels: list[str], cfg: dict, a) -> None:
    """Episodios sin z_mesa propia (D1 u otro sin plano al inicio): z_mesa = mediana de la de su fuente (los demás
    episodios de la misma fuente) y ``tool_height_method`` = ``differential_source_table``. Actualiza atributos y filas."""
    import zarr
    root = zarr.open_group(tmp, mode="r+")
    ctx_cache = {}
    for lab in labels:
        for r in [r for r in rows if r["source"] == lab and r["deferred"]]:
            # z_mesa de los episodios de la misma fuente CON el mismo estado de la plataforma (elevada o no)
            own = [q["z_table_start_m"] for q in rows if q["source"] == lab and not q["deferred"] and q["z_table_start_m"] is not None
                   and bool(q["support_raised"]) == bool(r["support_raised"])]
            e = root[r["new"]]
            at = dict(e.attrs)
            if not own:
                e.attrs.update({"tool_height_method": "none"})
                r["method"] = "none"
                continue
            z_tab = float(np.median(own))
            k256 = at["camera_K_256"]
            th = L.tool_height_differential(e["depth"], np.asarray(e["cam_pose_base"], dtype=np.float64), L.intr_from_k9(k256), g,
                                            float(at["depth_scale_correction"]), float(at["depth_unit_m"]), z_tab, seed=int(g["seed"]))
            method = "differential_source_table" if th["tool_height_m"] is not None else "none"
            e.attrs.update(jsonable({"tool_height_m": th["tool_height_m"], "tool_height_method": method,
                                     "tool_height_iqr_m": th["tool_height_iqr_m"], "final_cam_to_tool_m": th["cam_to_tool_m"],
                                     "z_table_source_median_m": z_tab, "z_tool_m": th["z_tool_m"],
                                     "n_tool_points": th["n_tool_points"], "tool_height_threshold_m": th["threshold_m"]}))
            r.update(tool_height_m=th["tool_height_m"], method=method, final_cam_to_tool_m=th["cam_to_tool_m"])


# --------------------------------------------------------------------------- validación (partición)
def split_validation(rows: list[dict], v8_val_source: list[str], seed: int, v9_fraction: float,
                     fd_fraction: float) -> tuple[list[str], dict]:
    """Lista de validación del dataset único. ``rows``: un dict por episodio (``new``, ``source``, ``source_episode``,
    ``episode_kind``, ``height_class``, ``tool_height_m``, ``final_xyz``). v8: las MISMAS de ``v8_val_source`` (nombres del
    dataset de v8) con su nombre nuevo; v9: ``v9_fraction`` estratificado por tercil de ``tool_height_m`` x zona final
    (x, y); fd: ``fd_fraction`` estratificado por tipo y clase de altura (al menos 1 por clase con >= 4)."""
    val, info = [], {}
    v8 = [r for r in rows if r["source"] == "v8"]
    if v8:
        by_src = {r["source_episode"]: r["new"] for r in v8}
        miss = [e for e in v8_val_source if e not in by_src]
        if miss:
            raise ValueError(f"episodios de validación de v8 inexistentes en el dataset: {miss[:5]}")
        sel = [by_src[e] for e in v8_val_source]
        val += sel
        info["v8"] = {"rule": "same as training_meta.json of train_real_v8x5_relative_ee_e400", "n": len(sel),
                      "of": len(v8)}
    v9 = [r for r in rows if r["source"] == "v9"]
    if v9:
        lab = L.terciles([r["tool_height_m"] for r in v9])
        zone = L.final_zone(np.array([r["final_xyz"][:2] for r in v9]))
        strata = {}
        for r, t, z in zip(v9, lab, zone):
            strata.setdefault(f"t{int(t)}_{z}_r{int(bool(r.get('support_raised')))}", []).append(r["new"])
        sel = L.pick_validation(strata, v9_fraction, seed, mode="total")
        val += sel
        info["v9"] = {"rule": f"{v9_fraction:.0%} stratified by tool_height tercile x final zone (x, y) x raised table, seed {seed}",
                      "n": len(sel), "of": len(v9), "strata": {k: len(v) for k, v in sorted(strata.items())}}
    fd = [r for r in rows if r["source"] == "fd"]
    if fd:
        strata = {}
        for r in fd:
            strata.setdefault(f"{r['episode_kind']}_{r['height_class']}_r{int(bool(r.get('support_raised')))}", []).append(r["new"])
        sel = L.pick_validation(strata, fd_fraction, seed, mode="per_stratum", min_one_if_ge=4)
        val += sel
        info["fd"] = {"rule": f"{fd_fraction:.0%} stratified by type x height class x raised table (at least 1 per class with >= 4), "
                              f"seed {seed}", "n": len(sel), "of": len(fd), "strata": {k: len(v) for k, v in sorted(strata.items())}}
    return sorted(val, key=nat_key), info


# --------------------------------------------------------------------------- comprobación propia
def check_dataset(path: str, aux: str | None = None, aux_episodes: list[str] | None = None, min_valid: float = 0.9,
                  batch: int = 4) -> dict:
    """Comprobación del dataset único: ``pose_source`` admitido, ``depth`` con >= ``min_valid`` de cuadros válidos,
    ``cam_pose_base`` finita (y ortonormal), atributos obligatorios y, si hay lote geométrico, la batería de
    ``ZarrDataset`` con ``aux_root``. Devuelve {"issues": [...], ...}."""
    import zarr
    root = zarr.open_group(path, mode="r")
    keys = episode_keys(root)
    issues, srcs, valid_fr, kinds = [], {}, [], {}
    req = ("source", "source_dataset", "source_episode", "pose_source", "episode_kind", "height_class", "tool_height_m",
           "tool_height_method", "final_cam_to_tool_m", "camera_K_640", "camera_K_256", "depth_scale_correction")
    for k in keys:
        e = root[k]
        a = dict(e.attrs)
        miss = [r for r in req if r not in a]
        if miss:
            issues.append(f"{k}: faltan atributos {miss}")
        ps = a.get("pose_source")
        srcs[ps] = srcs.get(ps, 0) + 1
        if ps not in ALLOWED_POSE_SOURCES:
            issues.append(f"{k}: pose_source {ps!r} fuera de {ALLOWED_POSE_SOURCES}")
        t_len = e["state"].shape[0]
        if "depth" not in e or e["depth"].shape != (t_len, 256, 256) or e["depth"].dtype != np.uint16:
            issues.append(f"{k}: depth ausente o con forma/tipo inesperado")
            continue
        fw = a.get("frames_without_depth", [])
        vf = 1.0 - len(fw) / t_len
        valid_fr.append(vf)
        if vf < min_valid:
            issues.append(f"{k}: solo {vf:.1%} de los cuadros con profundidad (mínimo {min_valid:.0%})")
        cp = np.asarray(e["cam_pose_base"], dtype=np.float64) if "cam_pose_base" in e else None
        if cp is None or cp.shape != (t_len, 4, 4) or not np.isfinite(cp).all():
            issues.append(f"{k}: cam_pose_base ausente, con otra forma o no finita")
        else:
            rr = cp[:, :3, :3]
            if np.abs(rr @ rr.transpose(0, 2, 1) - np.eye(3)).max() > 1e-4 or np.abs(cp[:, 3] - [0, 0, 0, 1]).max() > 1e-6:
                issues.append(f"{k}: cam_pose_base no es una pose rígida")
        kinds[a.get("episode_kind")] = kinds.get(a.get("episode_kind"), 0) + 1
    out = {"episodes": len(keys), "pose_sources": srcs, "episode_kinds": kinds,
           "depth_valid_frame_fraction_min": float(min(valid_fr)) if valid_fr else None, "issues": issues}
    if aux:
        import torch
        from visuomotor_core.dataset.zarr_dataset import ZarrDataset
        names = aux_episodes if aux_episodes is not None else [k for k in keys if k in zarr.open_group(aux, mode="r")]
        ds = ZarrDataset(path, n_obs_steps=2, h_act=16, episodes=names, action_representation="relative_ee",
                         aux_root=aux, proprio_dropout_prob=0.0)
        b = next(iter(torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0, drop_last=True)))
        shapes = {k_: list(v.shape) for k_, v in b.items() if hasattr(v, "shape")}
        out["aux_batch_shapes"] = shapes
        need = {"observation.image": [batch, 2, 3, 256, 256], "observation.state": [batch, 2, 8], "action": [batch, 16, 9],
                "aux.points": [batch, 2, 1024, 3]}
        for k_, shp in need.items():
            if shapes.get(k_) != shp:
                issues.append(f"lote con aux_root: {k_} {shapes.get(k_)} != {shp}")
    return out


# --------------------------------------------------------------------------- tamaños
def tree_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def depth_codec_comparison(root_path: str, key: str, n: int = 64) -> dict:
    """Bytes de ``n`` cuadros de profundidad con Blosc zstd 3 (el usado) y lz4 5 (el de las demás matrices)."""
    import zarr
    from numcodecs import Blosc
    d = np.asarray(zarr.open_group(root_path, mode="r")[key]["depth"][:n])
    out = {"frames": int(len(d)), "raw_bytes": int(d.nbytes)}
    for name, c in (("zstd3", Blosc("zstd", 3, Blosc.SHUFFLE)), ("lz4_5", Blosc("lz4", 5, Blosc.SHUFFLE))):
        out[f"{name}_bytes"] = int(sum(len(c.encode(np.ascontiguousarray(f))) for f in d))
    return out


# --------------------------------------------------------------------------- principal
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dst", default=str(DEFAULT_DST))
    ap.add_argument("--sources", default="v8,v9,fd", help="subconjunto ordenado de v8,v9,fd")
    ap.add_argument("--v8-dataset", default=str(DEFAULT_V8))
    ap.add_argument("--v8-cache", default=str(REPO / "datasets/vio_frames/demonstrations_real_v8"))
    ap.add_argument("--v8-droid-dir", default=str(REPO / "experiments/v8_validation/demonstrations_real_v8/droid"))
    ap.add_argument("--v8-start-poses", default=str(REPO / "experiments/v8_validation/demonstrations_real_v8/start_poses.json"))
    ap.add_argument("--v9-dataset", default=str(DEFAULT_V9))
    ap.add_argument("--v9-cache", default=str(REPO / "datasets/vio_frames/demonstrations_real_v9"))
    ap.add_argument("--v9-droid-dir", default=str(REPO / "experiments/v8_validation/demonstrations_real_v9/droid"))
    ap.add_argument("--v9-start-poses", default=str(REPO / "experiments/v8_validation/demonstrations_real_v9/start_poses.json"))
    ap.add_argument("--fd-dataset", default=str(DEFAULT_FD))
    ap.add_argument("--fd-link-opt-calib", default="", help="calib.json de la que sale T_link_opt de la D435i para "
                    "Free-Drive (defecto: el de episode_0 de la caché de v8)")
    ap.add_argument("--v8-val-meta", default=str(DEFAULT_V8_META), help="training_meta.json con la validación de v8")
    ap.add_argument("--val-seed", type=int, default=42)
    ap.add_argument("--v9-val-fraction", type=float, default=0.10)
    ap.add_argument("--fd-val-fraction", type=float, default=0.15)
    ap.add_argument("--params", default=str(L.DEFAULT_PARAMS))
    ap.add_argument("--alignment", default=str(G.DEFAULT_ALIGNMENT))
    ap.add_argument("--table-markers", default=str(G.DEFAULT_MARKERS))
    ap.add_argument("--home-params", default=str(G.DEFAULT_HOME))
    ap.add_argument("--bridge-params", default=str(L.DEFAULT_BRIDGE))
    ap.add_argument("--relaxed-limits", default=str(L.DEFAULT_RELAXED))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-per-source", type=int, default=0, help="solo los primeros N episodios de cada fuente (pruebas)")
    ap.add_argument("--min-valid-depth", type=float, default=0.9)
    ap.add_argument("--support-raise-labels", default="", help="JSON de etiquetas elevada/base (por raw_episode) que anula al "
                    "detector en la fuente --support-raise-labels-source (p. ej. las suavizadas por mayoría temporal de v9)")
    ap.add_argument("--support-raise-labels-source", default="v9")
    ap.add_argument("--correct-sources", default="v9", help="fuentes cuyas demos con mesa elevada se corrigen en z (delta_z_m del YAML)")
    ap.add_argument("--check", default="", help="solo comprueba este dataset único (sin armar)")
    ap.add_argument("--aux", default="", help="con --check: lote geométrico para la batería de ZarrDataset(aux_root)")
    ap.add_argument("--aux-episodes", default="", help="con --check --aux: episodios (lista separada por comas); defecto todos")
    a = ap.parse_args(argv)

    if a.check:
        eps = [e for e in a.aux_episodes.split(",") if e] or None
        rep = check_dataset(a.check, a.aux or None, eps, a.min_valid_depth)
        print(json.dumps({k: v for k, v in rep.items() if k != "issues"}, indent=1))
        for i in rep["issues"][:30]:
            print(" -", i)
        print("COMPROBACIÓN:", "OK" if not rep["issues"] else f"FALLA ({len(rep['issues'])} problemas)")
        return 0 if not rep["issues"] else 1

    import zarr
    t0 = time.time()
    g = yaml.safe_load(Path(a.params).read_text())["geometry_targets"]
    labels = [s for s in a.sources.split(",") if s]
    if not labels or any(s not in ("v8", "v9", "fd") for s in labels):
        raise SystemExit("ERROR: --sources solo admite v8, v9 y fd")
    cfg = {"v8": dict(kind="droid", path=a.v8_dataset, cache=a.v8_cache, droid=a.v8_droid_dir, starts=a.v8_start_poses),
           "v9": dict(kind="droid", path=a.v9_dataset, cache=a.v9_cache, droid=a.v9_droid_dir, starts=a.v9_start_poses),
           "fd": dict(kind="encoders", path=a.fd_dataset, cache="", droid="", starts="")}
    dst = Path(a.dst).resolve()
    tmp = Path(str(dst) + ".tmp")

    roots, keys, convs = {}, {}, {}
    for lab in labels:
        p = Path(cfg[lab]["path"])
        if not p.is_dir():
            raise SystemExit(f"ERROR: no existe la fuente {lab}: {p}")
        roots[lab] = zarr.open_group(str(p), mode="r")
        keys[lab] = episode_keys(roots[lab])
        if a.limit_per_source > 0:
            keys[lab] = keys[lab][:a.limit_per_source]
        if not keys[lab]:
            raise SystemExit(f"ERROR: la fuente {lab} no tiene episodios")
        convs[lab] = dict(roots[lab].attrs).get("xarm5_conversion", {})
        if cfg[lab]["kind"] == "droid":
            for d_ in ("cache", "droid", "starts"):
                if not Path(cfg[lab][d_]).exists():
                    raise SystemExit(f"ERROR: la fuente {lab} necesita {d_}: {cfg[lab][d_]}")
    conv = check_conventions(convs)
    conv_check = {k: conv[k] for k in CONV_KEYS if k in conv}

    # T_link_opt de la D435i para Free-Drive (misma cámara y montaje que v8): de una calibración de la caché de v8
    fd_t_link_opt, link_opt_dev = None, None
    if "fd" in labels:
        calib_p = Path(a.fd_link_opt_calib or Path(a.v8_cache) / "episode_0" / "calib.json")
        if not calib_p.is_file():
            raise SystemExit(f"ERROR: Free-Drive necesita T_link_opt de {calib_p} (--fd-link-opt-calib)")
        fd_t_link_opt = np.asarray(json.loads(calib_p.read_text())["T_link_opt"], dtype=np.float64)
        devs = [float(np.abs(np.asarray(json.loads((Path(cfg[lab]["cache"]) / roots[lab][k].attrs["raw_episode"] / "calib.json")
                                                   .read_text())["T_link_opt"]) - fd_t_link_opt).max())
                for lab in labels if cfg[lab]["kind"] == "droid" for k in keys[lab][:: max(1, len(keys[lab]) // 8)]]
        link_opt_dev = max(devs) if devs else None
        if link_opt_dev is not None and link_opt_dev > 1e-3:
            raise SystemExit(f"ERROR: T_link_opt varía entre calibraciones ({link_opt_dev:.2e}): no se puede compartir con Free-Drive")

    tasks, rows_order = [], []
    n = 0
    for lab in labels:
        c = cfg[lab]
        ctx_args = dict(dataset=c["path"], frames_cache=c["cache"] or str(a.v8_cache), out=str(dst), params=a.params,
                        alignment=a.alignment, table_markers=a.table_markers, home_params=a.home_params,
                        bridge_params=a.bridge_params, raw_dataset="", droid_dir=c["droid"], start_poses=c["starts"],
                        device="cpu", from_dataset=False, source_name="")
        for k in keys[lab]:
            tasks.append(dict(label=lab, kind=c["kind"], src=str(Path(c["path"]).resolve()), src_rel=_rel(c["path"]), key=k,
                              new=f"episode_{n}", tmp=str(tmp), cache=c["cache"], g=g, ctx_args=ctx_args,
                              conv_check=conv_check, fd_t_link_opt=None if fd_t_link_opt is None else fd_t_link_opt.tolist()))
            n += 1
    print(f"{n} episodios: " + ", ".join(f"{lab} {len(keys[lab])}" for lab in labels), flush=True)

    if tmp.exists():
        shutil.rmtree(tmp)
    zarr.open_group(str(tmp), mode="w")
    rows, failed = [], []
    with cf.ProcessPoolExecutor(max_workers=max(1, a.workers), mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(build_one, t): t for t in tasks}
        for i, f in enumerate(cf.as_completed(futs), 1):
            t = futs[f]
            try:
                rows.append(f.result())
                if i % 10 == 0 or i == len(tasks):
                    print(f"[{i}/{len(tasks)}] {t['new']} <- {t['label']}/{t['key']} ({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append((t["new"], t["label"], t["key"], repr(e)))
                print(f"ERROR {t['label']}/{t['key']}: {e!r}", flush=True)
    if failed:
        print(f"FALLARON {len(failed)} episodios; se deja {tmp} y no se toca {dst}", file=sys.stderr)
        return 1
    rows.sort(key=lambda r: nat_key(r["new"]))
    labels_file = json.loads(Path(a.support_raise_labels).read_text()) if a.support_raise_labels else None
    support_info = resolve_support_raise(rows, g, labels, labels_file, a.support_raise_labels_source)
    complete_deferred_tool_heights(str(tmp), rows, g, labels, cfg, a)
    support_check = apply_support_correction(str(tmp), rows, float(g["support_raise"]["delta_z_m"]),
                                             [x for x in a.correct_sources.split(",") if x])
    support_info["edge_z_base_by_group_before_after"] = support_check
    support_info["corrected_sources"] = a.correct_sources
    support_info["delta_z_m"] = float(g["support_raise"]["delta_z_m"])

    # partición de validación
    v8_val = []
    if "v8" in labels:
        v8_val = json.loads(Path(a.v8_val_meta).read_text())["val_episodes"]
        v8_val = [e for e in v8_val if e in set(keys["v8"])]
    val, val_info = split_validation(rows, v8_val, a.val_seed, a.v9_val_fraction, a.fd_val_fraction)
    val_set = set(val)
    stem = dst.name[:-5] if dst.name.endswith(".zarr") else dst.name
    csv_p, val_p = dst.with_name(stem + "_episodes.csv"), dst.with_name(stem + "_val_episodes.json")
    csv_tmp, val_tmp = csv_p.with_name(csv_p.name + ".tmp"), val_p.with_name(val_p.name + ".tmp")
    with open(csv_tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for r in rows:
            w.writerow([r["new"], r["source"], r["source_episode"], r["raw_episode"], r["pose_source"], r["episode_kind"],
                        r["height_class"], "" if r["tool_height_m"] is None else f"{r['tool_height_m']:.4f}",
                        "" if r["support_raised"] is None else int(r["support_raised"]),
                        "" if r["support_raise_m"] is None else f"{r['support_raise_m']:.3f}",
                        "" if r["tool_height_above_base_table_m"] is None else f"{r['tool_height_above_base_table_m']:.4f}", r["frames"],
                        r["done_frames"], int(r["new"] in val_set)])
    val_tmp.write_text(json.dumps({"val_episodes": val, "seed": a.val_seed, "by_source": val_info,
                                   "dataset": dst.name, "command": " ".join(sys.argv)}, indent=1))

    # raíz
    comp = {"episodes": len(rows), "frames": int(sum(r["frames"] for r in rows)),
            "by_source": {lab: {"episodes": sum(r["source"] == lab for r in rows),
                                "frames": int(sum(r["frames"] for r in rows if r["source"] == lab))} for lab in labels}}
    kinds = {}
    for r in rows:
        kinds.setdefault(f"{r['source']}/{r['episode_kind']}/{r['height_class']}", 0)
        kinds[f"{r['source']}/{r['episode_kind']}/{r['height_class']}"] += 1
    comp["by_source_kind_height_class"] = kinds
    srcs_attr = [{"label": lab, "path": _rel(cfg[lab]["path"]), "episodes": len(keys[lab]),
                  "pose_source": sorted({r["pose_source"] for r in rows if r["source"] == lab}),
                  "fingerprint_sha256": fingerprint(roots[lab], keys[lab]),
                  "cache": _rel(cfg[lab]["cache"]) if cfg[lab]["cache"] else None,
                  "droid_dir": _rel(cfg[lab]["droid"]) if cfg[lab]["droid"] else None,
                  "start_poses": _rel(cfg[lab]["starts"]) if cfg[lab]["starts"] else None} for lab in labels]
    root = zarr.open_group(str(tmp), mode="r+")
    xconv = dict(conv)
    xconv.update({"timestamp": time.time(), "destination": dst.name, "combined": True,
                  "source": "build_combined_training_set.py"})
    mk = yaml.safe_load(Path(a.table_markers).read_text())["table_markers"]
    root.attrs.update(jsonable({
        "xarm5_conversion": xconv,
        "combined_dataset": {
            "version": BUILD_VERSION, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(sys.argv), "composition": comp, "sources": srcs_attr, "val_split": val_info,
            "val_episodes_file": val_p.name, "val_seed": a.val_seed,
            "reach_limits": {"bridge": L.load_limits(a.bridge_params, "bridge").as_dict(),
                             "relaxed": L.load_limits(a.relaxed_limits, "relaxed").as_dict()},
            "depth": {"stored": "sensor depth uint16 mm (no depth_scale_correction)", "resize": "cv2.INTER_NEAREST 640x480->256x256",
                      "compressor": "Blosc zstd clevel 3 shuffle", "depth_scale_correction": mk["depth_scale_correction"],
                      "depth_scale_correction_note": "informative; apply when converting to metres (validated for the D435i)"},
            "cam_pose_base": "T_base_optical(color) of the REAL camera in link_base, float32, not projected to arm_plane",
            "tool_height": {"method": "differential in link_base: z_tool - z_table (table plane from the first frames); "
                            "secondary: depth_plane_ransac (tool_height_plane_m)", "params": g["tool_height"]},
            "fd_t_link_opt_from": None if fd_t_link_opt is None else _rel(a.fd_link_opt_calib or str(Path(a.v8_cache) / "episode_0" / "calib.json")),
            "t_link_opt_max_dev_between_calibs": link_opt_dev,
            "support_raise": support_info, "sampling_rate_hz": 20.0}}))

    rep = check_dataset(str(tmp), None, None, a.min_valid_depth)
    sizes = {"total_bytes": tree_bytes(tmp), "depth_bytes": sum(tree_bytes(tmp / r["new"] / "depth") for r in rows),
             "image_bytes": sum(tree_bytes(tmp / r["new"] / "image") for r in rows)}
    sizes["depth_codec_sample"] = depth_codec_comparison(str(tmp), rows[0]["new"])
    root.attrs.update(jsonable({"combined_dataset": {**dict(root.attrs)["combined_dataset"], "sizes": sizes,
                                                     "build_seconds": time.time() - t0, "check": {k: v for k, v in rep.items() if k != "issues"}}}))
    summ = {"episodes": len(rows), "tool_height": {}, "sizes": sizes, "check_issues": rep["issues"], "val": val_info,
            "seconds": time.time() - t0}
    for lab in labels:
        for cls in sorted({(r["episode_kind"], r["height_class"]) for r in rows if r["source"] == lab}):
            h = np.array([r["tool_height_m"] for r in rows if r["source"] == lab and (r["episode_kind"], r["height_class"]) == cls
                          and r["tool_height_m"] is not None])
            summ["tool_height"][f"{lab}/{cls[0]}/{cls[1]}"] = {
                "n": int(sum(r["source"] == lab and (r["episode_kind"], r["height_class"]) == cls for r in rows)),
                "n_measured": int(len(h)), "p5_p50_p95": [float(np.percentile(h, q)) for q in (5, 50, 95)] if len(h) else None}
    print(json.dumps(summ, indent=1, default=str))
    if rep["issues"]:
        print(f"COMPROBACIÓN FALLIDA ({len(rep['issues'])} problemas): se deja {tmp} y no se toca {dst}", file=sys.stderr)
        for i in rep["issues"][:20]:
            print(" -", i, file=sys.stderr)
        csv_tmp.unlink(missing_ok=True)
        val_tmp.unlink(missing_ok=True)
        return 2
    for src_, dst_ in ((tmp, dst), (csv_tmp, csv_p), (val_tmp, val_p)):
        if dst_.exists():
            old = dst_.with_name(dst_.name + ".old")
            dst_.rename(old)
            shutil.rmtree(old) if old.is_dir() else old.unlink()
        src_.rename(dst_)
    print(f"OK: {dst} ({len(rows)} episodios, {comp['frames']} cuadros, {sizes['total_bytes'] / 1e9:.2f} GB, "
          f"{time.time() - t0:.0f} s)")
    return 0


def _rel(p) -> str:
    """Ruta relativa al repositorio si está dentro; si no, la ruta tal cual."""
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


if __name__ == "__main__":
    sys.exit(main())
