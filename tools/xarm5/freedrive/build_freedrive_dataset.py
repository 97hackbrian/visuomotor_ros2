#!/usr/bin/env python3
"""Arma el dataset de ENTRENAMIENTO desde los episodios crudos de Free-Drive (xArm5 movido a mano).

Cada episodio crudo (formato v1 del recolector de la Jetson: ``episode_NNNN.npz`` + ``.json`` + ``.sha256``) trae la pose
del TCP de los ENCODERS del brazo (a ~100 Hz) y las imágenes de la D435i de la brida (a ~30 Hz). Aquí se llevan a la
rejilla de ``--rate-hz`` y a las convenciones del dataset del modelo v8 (``demonstrations_real_v8_xarm5_*.zarr``), que son
las que espera el modelo desplegado:

* TCP en ``link_base`` con ``xarm5_interface.from_robot_pose`` y ``rpy_to_quat``: lo mismo que publica el puente como TF.
  La extrínseca cámara-TCP NO se usa: la pose sale de los encoders, no de la odometría visual.
* ``state`` = [x-home, y-home, z-home, qx, qy, qz, qw, 0] (cuaternión con signo ``canonicalize(q, "home", q_ref)``);
  ``action[:, :8] = state``; ``action[:, 8] = done`` (tramo final quieto >= ``--min-hold-s``, recortado a ``--done-radius-m``).
* Imagen = la de sello más cercano (``--image-tolerance-s``; fuera de tolerancia el frame queda ``lost``).
* Atributos por episodio del programa v2: ``episode_kind`` (A/B/C/D1/D2; sin tipo, A si falta ``platform_cm`` o es 0 y
  B si no), ``height_class``, ``tool_height_nominal_cm``, ``start_kind``, ``start_tcp_xyz_m``, ``start_joints_rad`` y
  ``tool_height_est_m`` (z final del TCP menos la mediana de la z final de los A del mismo crudo y día UTC; sin A ese día,
  la de todo el crudo; sin A, NaN) con ``height_source`` (``freedrive_tcp_minus_tableA_day``, ``..._dataset`` o ``none``).
  El informe resume el conteo por tipo y clase y la distribución de ``tool_height_est_m`` por clase.
* ``pose_source = "xarm5_encoders"``; arreglos extra ``joints`` (T,5) y, con ``--with-depth``, ``depth`` (T,256,256) uint16.

Los episodios con problemas (sha256, descartados, modo != 2 o error del controlador, sin quietud final, recorrido corto, pose
final fuera de la caja o del alcance del puente, huecos, imágenes perdidas...) se EXCLUYEN y quedan en el informe
(``--keep-flagged`` los conserva). Las advertencias no excluyen. Nunca sobrescribe: ``--dst`` no debe existir y los
episodios crudos se leen sin modificarlos.

    python3 tools/xarm5/freedrive/build_freedrive_dataset.py --raw datasets/raw_freedrive/<crudo> \\
        --dst datasets/<crudo>_xarm5.zarr [--robot-time-offset-s 0.04] [--with-depth]

Normalmente lo corre ``make_freedrive_training_set.sh`` (armado, verificación y reemplazo seguro).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
for _p in ("visuomotor_bringup", "visuomotor_core", "visuomotor_data_collection", "tools/xarm5"):
    sys.path.insert(0, str(REPO / _p))

from visuomotor_bringup.xarm5_interface import (  # noqa: E402
    ReachLimit, WorkspaceLimits, arm_azimuth, arm_plane_params, clamp_to_workspace, from_robot_pose,
    joints_near_limits, project_arm_plane, rpy_to_quat)
from visuomotor_core.utils.rotations import canonicalize  # noqa: E402
from visuomotor_data_collection.vo_episode_logic import detect_hold_start, slerp  # noqa: E402
from build_dataset_from_bags import trim_done_to_radius  # noqa: E402

log = logging.getLogger("build_freedrive")

BUILDER_VERSION = 2   # 2: atributos de tipo, altura estimada e inicio (programa v2)
RAW_FORMAT_VERSION = 1
DEFAULT_REFERENCE = "datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr"
DEFAULT_POLICY_PARAMS = "deploy/jetson/config/jetson_policy_params.yaml"
DEFAULT_BRIDGE_PARAMS = "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml"


# ----------------------------------------------------------------------------------------------
# Límites del puente y convenciones (home, q_ref)
# ----------------------------------------------------------------------------------------------
class Limits:
    """Límites del puente y home de la política, construidos como lo hacen ``xarm5_bridge`` y ``policy_node``."""

    def __init__(self, bridge: dict, policy: dict):
        self.workspace = WorkspaceLimits(
            bridge["workspace_x_min"], bridge["workspace_x_max"], bridge["workspace_y_min"], bridge["workspace_y_max"],
            bridge["workspace_z_min"], bridge["workspace_z_max"], bridge["workspace_min_radius_xy"],
            bridge["workspace_max_radius_xy"])
        self.reach = ReachLimit([float(v) for v in bridge["workspace_shoulder_xyz_m"]],
                                [float(v) for v in bridge["workspace_wrist_offset_m"]],
                                float(bridge["workspace_max_reach_m"]), float(bridge["workspace_min_reach_m"]))
        self.pitch_limits = (float(bridge.get("arm_plane_pitch_min", 0.0)), float(bridge.get("arm_plane_pitch_max", 0.0)))
        self.yaw_limits = (float(bridge["yaw_min"]), float(bridge["yaw_max"]))
        self.joint_lower = [float(v) for v in bridge["joint_lower_limits_rad"]]
        self.joint_upper = [float(v) for v in bridge["joint_upper_limits_rad"]]
        self.joint_margin = float(bridge["joint_limit_margin_rad"])
        self.warn_deviation = float(bridge.get("arm_plane_warn_deviation_rad", 0.15))
        self.base_frame = str(bridge.get("base_frame", "link_base"))
        self.tcp_frame = str(bridge.get("tcp_frame", "xarm_tcp"))
        self.orientation_mode = str(bridge["orientation_mode"])
        self.home_xyz = np.array([policy["home_x"], policy["home_y"], policy["home_z"]], dtype=np.float64)
        self.home_rpy = (float(policy["home_roll"]), float(policy["home_pitch"]), float(policy["home_yaw"]))
        self.relative = bool(policy["relative_coordinates"])
        self.q_ref = rpy_to_quat(*self.home_rpy)

    def outside(self, xyz, q, tol: float) -> bool:
        """¿El punto queda fuera de la caja o del alcance del puente (distancia del recorte > ``tol``)?"""
        xyz = np.asarray(xyz, dtype=np.float64)
        pitch = arm_plane_params(q, arm_azimuth(xyz))[0]
        p, _, _ = clamp_to_workspace(xyz, pitch, self.workspace, self.reach)
        return bool(np.linalg.norm(p - xyz) > tol)


def check_reference(ref_conv: dict, limits: Limits) -> None:
    """Aborta si el home / q_ref de la política no coinciden con los del dataset de referencia."""
    for key, mine in (("home_xyz_m", limits.home_xyz), ("home_rpy_rad", np.array(limits.home_rpy)),
                      ("quaternion_reference_xyzw", limits.q_ref)):
        ref = np.asarray(ref_conv.get(key), dtype=np.float64)
        if ref.shape != mine.shape or not np.allclose(ref, mine, atol=1e-6):
            raise SystemExit(f"ERROR: {key} de la política {np.round(mine, 6).tolist()} != referencia {ref.tolist()}")
    for key, mine in (("relative_coordinates", limits.relative), ("orientation_mode", limits.orientation_mode)):
        if ref_conv.get(key) != mine:
            raise SystemExit(f"ERROR: {key} de la política/puente {mine!r} != referencia {ref_conv.get(key)!r}")


# ----------------------------------------------------------------------------------------------
# Lectura del crudo
# ----------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_raw_episodes(raw_dir: Path) -> List[Path]:
    """Rutas ``episode_NNNN.json`` de la carpeta cruda, ordenadas por índice."""
    return sorted(raw_dir.glob("episode_[0-9][0-9][0-9][0-9].json"))


def load_discards(raw_dir: Path) -> dict:
    """Descartes de la carpeta cruda: ``discards.json`` (a mano) unido con los marcadores ``episode_NNNN.discard.json``
    que escribe el recolector con [U][U]. Cada marcador agrega ``"marker": True`` a su entrada."""
    p = raw_dir / "discards.json"
    out = json.loads(p.read_text()) if p.is_file() else {}
    for m in sorted(raw_dir.glob("episode_[0-9][0-9][0-9][0-9].discard.json")):
        name = m.name[:-len(".discard.json")]
        try:
            info = json.loads(m.read_text()) or {}
        except (OSError, ValueError):
            info = {"reason": "marcador ilegible"}
        info = dict(info)
        info["marker"] = True
        out.setdefault(name, info)
    return out


def check_sha(raw_dir: Path, name: str, meta: dict) -> Optional[str]:
    """Motivo si el sha256 del npz no coincide con ``.sha256`` o con el JSON; ``None`` si todo coincide."""
    npz = raw_dir / f"{name}.npz"
    if not npz.is_file():
        return "sha256: falta el npz"
    real = sha256_file(npz)
    side = raw_dir / f"{name}.sha256"
    if not side.is_file():
        return "sha256: falta el archivo .sha256"
    if side.read_text().split()[0] != real:
        return "sha256: el npz no coincide con .sha256"
    if meta.get("npz_sha256") and meta["npz_sha256"] != real:
        return "sha256: el npz no coincide con el JSON"
    return None


# ----------------------------------------------------------------------------------------------
# Procesamiento de un episodio
# ----------------------------------------------------------------------------------------------
def max_bracket_gap(t: np.ndarray, grid: np.ndarray) -> float:
    """Mayor separación entre las dos muestras de ``t`` que encierran cada instante de ``grid``."""
    if len(t) < 2:
        return float("inf")
    i = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    return float((t[i] - t[i - 1]).max())


def nearest_index(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Índice de la muestra de ``t`` (ordenada) más cercana a cada ``x``."""
    i = np.clip(np.searchsorted(t, x), 1, len(t) - 1)
    return np.where(np.abs(t[i] - x) < np.abs(t[i - 1] - x), i, i - 1)


def process_episode(npz_path: Path, meta: dict, limits: Limits, a, with_depth: bool) -> dict:
    """Lleva un episodio crudo a la rejilla. Devuelve ``{arrays, attrs, metrics, problems, warnings, thumbs, xyz}``;
    ``arrays`` es ``None`` si no hay datos suficientes para armar (queda solo el motivo)."""
    problems: List[str] = []
    warnings: List[str] = []
    z = np.load(npz_path)
    rate = float(a.rate_hz)

    # --- robot: tiempo corregido, ordenado y sin duplicados
    t_r = np.asarray(z["robot_stamp"], dtype=np.float64) + float(a.robot_time_offset_s)
    order = np.argsort(t_r, kind="stable")
    keep = np.r_[True, np.diff(t_r[order]) > 0]
    sel = order[keep]
    t_r = t_r[sel]
    pose = np.asarray(z["robot_pose"], dtype=np.float64)[sel]
    joints = np.asarray(z["robot_joints"], dtype=np.float64)[sel]
    mode, err = np.asarray(z["robot_mode"])[sel], np.asarray(z["robot_err"])[sel]
    t_i = np.asarray(z["image_stamp"], dtype=np.float64)
    if len(t_r) < 2 or len(t_i) < 2:
        return {"arrays": None, "problems": ["datos insuficientes: sin muestras del robot o sin imágenes"], "warnings": []}
    n_bad_mode, n_err = int((mode != 2).sum()), int((err != 0).sum())
    if n_bad_mode:
        problems.append(f"modo != 2: {n_bad_mode} muestras del robot")
    if n_err:
        problems.append(f"err != 0: {n_err} muestras del robot")

    xyz_r = np.array([from_robot_pose(p)[0] for p in pose])
    q_r = np.array([rpy_to_quat(*from_robot_pose(p)[1]) for p in pose])
    for i in range(1, len(q_r)):                                     # signo continuo antes de interpolar
        if np.dot(q_r[i], q_r[i - 1]) < 0:
            q_r[i] = -q_r[i]

    # --- ventana: inicio = máx(primera muestra, inicio del movimiento - reposo inicial), fin = fin de robot e imágenes
    dq = 2.0 * np.arccos(np.clip(np.abs(q_r @ q_r[0]), 0.0, 1.0))
    moved = np.where((np.linalg.norm(xyz_r - xyz_r[0], axis=1) > a.onset_distance_m) | (dq > a.onset_angle_rad))[0]
    t_onset = float(t_r[moved[0]]) if len(moved) else float(t_r[0])
    start = max(float(t_r[0]), t_onset - a.keep_initial_rest_s, float(t_i[0]))
    end = min(float(t_r[-1]), float(t_i[-1]))
    n = int(math.floor((end - start) * rate + 1e-9)) + 1 if end > start else 0
    if n < 2:
        return {"arrays": None, "problems": ["sin intersección entre robot e imágenes"], "warnings": []}
    grid = start + np.arange(n) / rate

    # --- pose en la rejilla: posición y juntas lineales, cuaternión SLERP
    xyz = np.stack([np.interp(grid, t_r, xyz_r[:, k]) for k in range(3)], axis=1)
    jn = np.stack([np.interp(grid, t_r, joints[:, k]) for k in range(joints.shape[1])], axis=1)
    j = np.clip(np.searchsorted(t_r, grid, side="right") - 1, 0, len(t_r) - 2)
    u = np.clip((grid - t_r[j]) / (t_r[j + 1] - t_r[j]), 0.0, 1.0)
    q = np.array([slerp(q_r[k], q_r[k + 1], float(w)) for k, w in zip(j, u)])
    q = canonicalize(q / np.linalg.norm(q, axis=1, keepdims=True), "home", limits.q_ref)

    # --- imagen de sello más cercano
    ii = nearest_index(t_i, grid)
    off = np.abs(t_i[ii] - grid)
    lost = off > a.image_tolerance_s
    image = np.asarray(z["image"])[ii]                               # NpzFile re-lee en cada acceso: una sola vez
    depth = None
    if with_depth:
        t_d = np.asarray(z["depth_stamp"], dtype=np.float64)
        if len(t_d) == 0:
            problems.append("sin profundidad en el crudo (--with-depth)")
        else:
            di = nearest_index(t_d, t_i[ii]) if len(t_d) > 1 else np.zeros(n, dtype=int)
            depth = np.asarray(z["depth"])[di]

    # --- done: tramo final quieto
    hold = detect_hold_start(xyz, rate, a.static_speed, a.static_window_s)
    done = np.zeros(n, dtype=bool)
    hold_s, trimmed = 0.0, 0
    if hold is not None:
        hold_s = (n - hold) / rate
        done[hold:] = True
        done, trimmed = trim_done_to_radius(done, xyz, a.done_radius_m, max(1, int(round(a.done_final_window_s * rate))))
    done_frames = int(done.sum())
    if hold is None or hold_s < a.min_hold_s:
        problems.append(f"sin tramo quieto final >= {a.min_hold_s:g} s (hay {hold_s:.2f} s)")
    elif done_frames < a.min_done_frames:
        problems.append(f"done corto: {done_frames} < {a.min_done_frames} frames")

    # --- QC geométrico y de continuidad
    travel = float(np.linalg.norm(xyz - xyz[0], axis=1).max())
    if travel < a.min_travel_m:
        problems.append(f"recorrido {travel:.3f} m < {a.min_travel_m:g} m")
    if n / rate < a.min_duration_s:
        problems.append(f"menos de {a.min_duration_s:g} s de rejilla ({n / rate:.2f} s)")
    lost_frac = float(lost.mean())
    if lost_frac > a.max_lost_fraction:
        problems.append(f"lost {100 * lost_frac:.1f} % > {100 * a.max_lost_fraction:g} %")
    gap_r, gap_c = max_bracket_gap(t_r, grid), max_bracket_gap(t_i, grid)
    if gap_r > a.max_robot_gap_s:
        problems.append(f"hueco del robot {gap_r:.3f} s > {a.max_robot_gap_s:g} s")
    if gap_c > a.max_camera_gap_s:
        problems.append(f"hueco de cámara {gap_c:.3f} s > {a.max_camera_gap_s:g} s")

    outside = np.array([limits.outside(p, qq, a.workspace_tolerance_m) for p, qq in zip(xyz, q)])
    final_mask = done if done.any() else (np.arange(n) >= n - max(1, int(round(a.done_final_window_s * rate))))
    final_out = bool(outside[final_mask].any())
    if final_out:
        problems.append(f"pose final fuera de la caja o del alcance del puente ({int(outside[final_mask].sum())} frames)")
    n_out_other = int(outside[~final_mask].sum())
    if n_out_other:
        warnings.append(f"fuera de caja/alcance: {n_out_other} frames no finales")
    w = max(1, int(round(0.25 * rate)))
    speed = np.linalg.norm(xyz[w:] - xyz[:-w], axis=1) * rate / w if n > w else np.zeros(1)
    vmax = float(speed.max())
    if vmax > a.warn_speed_m_s:
        warnings.append(f"velocidad > {a.warn_speed_m_s:g} m/s: {vmax:.3f} m/s")
    near = [x for k in range(len(jn)) for x in joints_near_limits(jn[k], limits.joint_lower, limits.joint_upper, a.joint_warn_margin_rad)]
    if near:
        warnings.append("junta cerca del límite: J%s (< %.2f rad)" % (",".join(sorted({str(x[0]) for x in near})), a.joint_warn_margin_rad))
    pitches, yaws, devs = [], [], []
    for p, qq in zip(xyz, q):
        az = arm_azimuth(p)
        pitch, yaw = arm_plane_params(qq, az)
        pitches.append(pitch)
        yaws.append(yaw)
        devs.append(project_arm_plane(qq, az, *limits.pitch_limits)[2])
    pitches, yaws, devs = np.array(pitches), np.array(yaws), np.array(devs)
    if np.abs(pitches).max() > limits.pitch_limits[1] - a.limit_eps_rad:
        warnings.append(f"inclinación en el límite: {math.degrees(float(np.abs(pitches).max())):.1f} grados")
    if np.abs(yaws).max() > limits.yaw_limits[1] - a.limit_eps_rad:
        warnings.append(f"giro en el límite: {math.degrees(float(np.abs(yaws).max())):.1f} grados")
    if float(devs.max()) > limits.warn_deviation:
        warnings.append(f"orientación fuera del plano del brazo: {math.degrees(float(devs.max())):.1f} grados de la alcanzable")

    metrics = {"frames": n, "duration_s": n / rate, "travel_m": travel, "done_frames": done_frames, "hold_s": hold_s,
               "done_trimmed_frames": int(trimmed), "lost_fraction": lost_frac, "max_robot_gap_s": gap_r,
               "max_camera_gap_s": gap_c, "max_speed_m_s": vmax, "mean_speed_m_s": float(speed.mean()),
               "max_image_offset_ms": float(1000 * off.max()), "frames_outside_not_final": n_out_other,
               "max_tilt_rad": float(np.abs(pitches).max()), "max_abs_yaw_rad": float(np.abs(yaws).max()),
               "max_orientation_deviation_rad": float(devs.max()),
               "final_xyz_m": [float(v) for v in xyz[-1]], "start_xyz_m": [float(v) for v in xyz[0]],
               "initial_rest_s": float(max(0.0, t_onset - start)), "t_start": start, "t_end": float(grid[-1])}

    state = np.zeros((n, 8), dtype=np.float32)
    state[:, :3] = xyz - (limits.home_xyz if limits.relative else 0.0)
    state[:, 3:7] = q
    action = np.zeros((n, 9), dtype=np.float32)
    action[:, :8] = state
    action[:, 8] = done.astype(np.float32)
    arrays = {"state": state, "action": action, "timestamp": grid.astype(np.float64),
              "image_stamp": t_i[ii].astype(np.float64), "pose_stamp": grid.astype(np.float64),
              "inliers": np.zeros(n, dtype=np.int32), "lost": lost.astype(bool), "joints": jn.astype(np.float32),
              "image": image, "depth": depth}
    mid = n // 2
    first_done = int(np.argmax(done)) if done.any() else mid
    thumbs = [int(0), int(mid), first_done, int(n - 1)]
    return {"arrays": arrays, "problems": problems, "warnings": warnings, "metrics": metrics, "xyz": xyz,
            "thumb_idx": thumbs, "done": done, "hold": hold}


# ----------------------------------------------------------------------------------------------
# Escritura
# ----------------------------------------------------------------------------------------------
def write_episode(out_root, name: str, res: dict, with_depth: bool) -> None:
    """Escribe un episodio con los mismos arreglos, dtypes, chunks y compresor (por defecto de zarr) que la referencia."""
    ar = res["arrays"]
    g = out_root.create_group(name)
    img = ar["image"]
    g.create_dataset("image", data=img, chunks=(1, *img.shape[1:]), dtype="uint8")
    g.create_dataset("state", data=ar["state"], chunks=(1, ar["state"].shape[1]), dtype="float32")
    g.create_dataset("action", data=ar["action"], chunks=(1, ar["action"].shape[1]), dtype="float32")
    for key in ("timestamp", "image_stamp", "pose_stamp", "inliers", "lost", "joints"):
        g.create_dataset(key, data=ar[key], chunks=ar[key].shape)
    if with_depth and ar["depth"] is not None:
        d = ar["depth"]
        g.create_dataset("depth", data=d, chunks=(1, *d.shape[1:]), dtype="uint16")


def episode_kind(meta: dict) -> str:
    """Tipo del episodio (``A``, ``B``, ``C``, ``D1``, ``D2``): el ``kind`` del programa v2 si lo trae. Sin tipo
    (programa v1 o sin programa): ``A`` si su ``platform_cm`` falta o es 0 (sin plataforma); si no, ``B``."""
    sch = meta.get("schedule") or {}
    kind = str(sch.get("kind") or "").strip().upper()
    if kind in ("A", "B", "C", "D1", "D2"):
        return kind
    try:
        plat = float(sch.get("platform_cm"))
    except (TypeError, ValueError):
        return "A"
    return "B" if plat > 0.0 else "A"


def episode_schedule_height(meta: dict, kind: str):
    """``(height_class, tool_height_nominal_cm)`` del programa; sin programa v2, mesa (A) o plataforma (B)."""
    sch = meta.get("schedule") or {}
    hc = str(sch.get("height_class") or "") or {"A": "mesa", "B": "plataforma"}.get(kind, "")
    for key in ("tool_height_cm", "platform_cm"):
        try:
            return hc, float(sch.get(key))
        except (TypeError, ValueError):
            continue
    return hc, 0.0 if kind == "A" else float("nan")


def episode_day(meta: dict) -> str:
    """Día UTC de la grabación (``created_utc``); '' si falta."""
    return str(meta.get("created_utc") or "")[:10]


def estimate_tool_heights(infos: Dict[str, dict]) -> Dict[str, dict]:
    """``tool_height_est_m`` = z final del TCP − mediana de la z final de los episodios de tipo A del mismo crudo y del
    mismo día; sin A ese día, la de todo el crudo; sin A en el crudo, NaN. ``infos[nombre]`` = ``{raw, day, kind,
    final_z}``. Devuelve ``{nombre: {tool_height_est_m, height_source}}``."""
    a_day: Dict[tuple, List[float]] = {}
    a_raw: Dict[str, List[float]] = {}
    for i in infos.values():
        if i["kind"] == "A":
            a_day.setdefault((i["raw"], i["day"]), []).append(i["final_z"])
            a_raw.setdefault(i["raw"], []).append(i["final_z"])
    out = {}
    for name, i in infos.items():
        if (i["raw"], i["day"]) in a_day:
            out[name] = {"tool_height_est_m": float(i["final_z"] - np.median(a_day[(i["raw"], i["day"])])),
                         "height_source": "freedrive_tcp_minus_tableA_day"}
        elif i["raw"] in a_raw:
            out[name] = {"tool_height_est_m": float(i["final_z"] - np.median(a_raw[i["raw"]])),
                         "height_source": "freedrive_tcp_minus_tableA_dataset"}
        else:
            out[name] = {"tool_height_est_m": float("nan"), "height_source": "none"}
    return out


def summarize(values) -> dict:
    v = np.asarray(list(values), dtype=np.float64)
    if not len(v):
        return {}
    return {"min": float(v.min()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}


# ----------------------------------------------------------------------------------------------
# Figuras (inglés, PNG a 300 DPI y PDF)
# ----------------------------------------------------------------------------------------------
def plot_contact_sheet(path_png: Path, name: str, items: List[dict], rows_per_page: int = 6) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    titles = ["first frame", "middle", "done onset", "last frame"]
    out = []
    pages = [items[i:i + rows_per_page] for i in range(0, len(items), rows_per_page)] or [[]]
    with PdfPages(path_png.with_suffix(".pdf")) as pdf:
        for pi, page in enumerate(pages):
            fig, axes = plt.subplots(max(1, len(page)), 4, figsize=(10, 2.7 * max(1, len(page))), squeeze=False)
            for r, it in enumerate(page):
                for c in range(4):
                    ax = axes[r, c]
                    ax.imshow(it["thumbs"][c])
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.set_title(titles[c] if r == 0 else "", fontsize=8)
                flags = "; ".join(it["flags"]) or "no flags"
                axes[r, 0].set_ylabel(f"{it['name']}\n{it['label']}", fontsize=7)
                axes[r, 2].set_xlabel(flags[:70] + ("..." if len(flags) > 70 else ""), fontsize=6, color="darkred" if it["flags"] else "k")
                axes[r, 0].set_xlabel(f"{it['frames']} frames, {it['done_frames']} done", fontsize=6)
            fig.suptitle(f"{name}: contact sheet (page {pi + 1}/{len(pages)})", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            p = path_png if pi == 0 else path_png.with_name(path_png.stem + f"_p{pi + 1}.png")
            fig.savefig(p, dpi=300)
            pdf.savefig(fig, dpi=300)
            plt.close(fig)
            out.append(p)
    return out


def plot_trajectories(path_png: Path, name: str, items: List[dict], limits: Limits) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc, Rectangle
    ws = limits.workspace
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.2))
    cmap = plt.get_cmap("tab20")
    for k, it in enumerate(items):
        p = it["xyz"]
        col = cmap(k % 20)
        for ax, (i, j) in ((ax1, (0, 1)), (ax2, (0, 2))):
            ax.plot(p[:, i], p[:, j], color=col, lw=0.8, alpha=0.8)
            ax.plot(p[-1, i], p[-1, j], "o", color=col, ms=3.5)
    ax1.add_patch(Rectangle((ws.x_min, ws.y_min), ws.x_max - ws.x_min, ws.y_max - ws.y_min, fill=False, ec="k", ls="--", lw=1.0))
    for r in (ws.min_radius_xy, ws.max_radius_xy):
        ax1.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=-90, theta2=90, color="gray", lw=0.8, ls=":"))
    ax2.add_patch(Rectangle((ws.x_min, ws.z_min), ws.x_max - ws.x_min, ws.z_max - ws.z_min, fill=False, ec="k", ls="--", lw=1.0))
    xs, zs = np.linspace(0.0, 0.8, 161), np.linspace(0.0, 0.9, 181)
    gx, gz = np.meshgrid(xs, zs)
    rch = np.vectorize(lambda x, zz: limits.reach.reach([x, 0.0, zz], 0.0))(gx, gz)
    ax2.contour(gx, gz, rch, levels=[limits.reach.min_reach, limits.reach.max_reach], colors="tab:red", linewidths=0.9, linestyles="-")
    ax1.set(xlabel="x in link_base [m]", ylabel="y in link_base [m]", title="Top view (XY)", aspect="equal")
    ax2.set(xlabel="x in link_base [m]", ylabel="z in link_base [m]", title="Side view (XZ); red: reach limit (pitch 0, y=0)")
    ax1.set_xlim(0.0, 0.8)
    ax1.set_ylim(-0.5, 0.5)
    ax2.set_xlim(0.0, 0.8)
    ax2.set_ylim(0.0, 0.9)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.suptitle(f"{name}: TCP trajectories ({len(items)} episodes; dots = final pose; dashed = bridge box)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path_png, dpi=300)
    fig.savefig(path_png.with_suffix(".pdf"))
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Principal
# ----------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", action="append", required=True, help="carpeta cruda (se puede repetir)")
    ap.add_argument("--dst", required=True, help="dataset Zarr de destino (no debe existir)")
    ap.add_argument("--reference", default=DEFAULT_REFERENCE)
    ap.add_argument("--policy-params", default=DEFAULT_POLICY_PARAMS)
    ap.add_argument("--bridge-params", default=DEFAULT_BRIDGE_PARAMS)
    ap.add_argument("--rate-hz", type=float, default=20.0)
    ap.add_argument("--image-tolerance-s", type=float, default=0.02)
    ap.add_argument("--robot-time-offset-s", type=float, default=0.0,
                    help="se SUMA a los sellos del robot para alinearlos con los de la imagen (estimate_time_offset.py)")
    ap.add_argument("--keep-initial-rest-s", type=float, default=1.0)
    ap.add_argument("--onset-distance-m", type=float, default=0.01, help="movimiento = a más de esto de la posición inicial")
    ap.add_argument("--onset-angle-rad", type=float, default=0.1, help="o girado más de esto respecto a la orientación inicial")
    ap.add_argument("--min-hold-s", type=float, default=2.0)
    ap.add_argument("--min-done-frames", type=int, default=15, help="done mínimo tras recortar (lo exige la verificación)")
    ap.add_argument("--static-speed", type=float, default=0.02)
    ap.add_argument("--static-window-s", type=float, default=0.5)
    ap.add_argument("--done-radius-m", type=float, default=0.03)
    ap.add_argument("--done-final-window-s", type=float, default=0.5)
    ap.add_argument("--min-travel-m", type=float, default=0.10)
    ap.add_argument("--min-duration-s", type=float, default=3.0)
    ap.add_argument("--max-lost-fraction", type=float, default=0.05)
    ap.add_argument("--max-robot-gap-s", type=float, default=0.1)
    ap.add_argument("--max-camera-gap-s", type=float, default=0.2)
    ap.add_argument("--workspace-tolerance-m", type=float, default=0.01, help="recortes del puente menores que esto no cuentan")
    ap.add_argument("--warn-speed-m-s", type=float, default=0.15)
    ap.add_argument("--joint-warn-margin-rad", type=float, default=0.25)
    ap.add_argument("--limit-eps-rad", type=float, default=0.02, help="cercanía al límite de inclinación/giro que se advierte")
    ap.add_argument("--with-depth", action="store_true", help="agrega depth (T,256,256) uint16 a cada episodio")
    ap.add_argument("--keep-flagged", action="store_true", help="conserva los episodios con problemas (por defecto se excluyen)")
    ap.add_argument("--max-episodes", type=int, default=0, help="solo los primeros N episodios crudos (pruebas)")
    ap.add_argument("--report", default="", help="informe JSON (defecto: <dst sin .zarr>_conversion_report.json)")
    return ap


def main(argv=None) -> int:
    import zarr
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a = build_parser().parse_args(argv)
    rp = lambda s: Path(s) if Path(s).is_absolute() else REPO / s            # noqa: E731
    dst = Path(a.dst).resolve()
    if dst.exists():
        raise SystemExit(f"ERROR: {dst} ya existe; nunca se sobrescribe un dataset.")
    bridge = yaml.safe_load(open(rp(a.bridge_params)))["xarm5_bridge"]["ros__parameters"]
    policy = yaml.safe_load(open(rp(a.policy_params)))["policy_node"]["ros__parameters"]
    limits = Limits(bridge, policy)
    ref_path = rp(a.reference)
    if not ref_path.exists():
        raise SystemExit(f"ERROR: no existe la referencia {ref_path}")
    ref_conv = dict(zarr.open_group(str(ref_path), mode="r").attrs).get("xarm5_conversion", {})
    check_reference(ref_conv, limits)
    report_path = Path(a.report) if a.report else dst.with_name(dst.stem + "_conversion_report.json")
    raws = [rp(r) for r in a.raw]
    for r in raws:
        if not r.is_dir():
            raise SystemExit(f"ERROR: no existe la carpeta cruda {r}")

    out_root = zarr.open_group(str(dst), mode="w-")
    report_eps: Dict[str, dict] = {}
    excluded: Dict[str, List[str]] = {}
    items: List[dict] = []
    height_infos: Dict[str, dict] = {}
    n_seen = n_out = n_marker = 0
    for raw in raws:
        discards = load_discards(raw)
        for jpath in list_raw_episodes(raw):
            if a.max_episodes and n_seen >= a.max_episodes:
                break
            n_seen += 1
            name = jpath.stem
            key = f"{raw.name}/{name}"
            meta = json.loads(jpath.read_text())
            if name in discards:
                excluded[key] = [f"descartado: {discards[name].get('reason', '')}"]
                n_marker += 1 if discards[name].get("marker") else 0
                log.info("%s: descartado, se omite", key)
                continue
            bad_sha = check_sha(raw, name, meta)
            if bad_sha:
                excluded[key] = [bad_sha]
                log.warning("%s: %s", key, bad_sha)
                continue
            res = process_episode(raw / f"{name}.npz", meta, limits, a, a.with_depth)
            problems, warns = res["problems"], res["warnings"]
            if res["arrays"] is None or (problems and not a.keep_flagged):
                excluded[key] = problems
                log.info("%s: EXCLUIDO: %s", key, "; ".join(problems))
                continue
            out_name = f"episode_{n_out}"
            m = res["metrics"]
            thumbs = [res["arrays"]["image"][k].copy() for k in res["thumb_idx"]]
            write_episode(out_root, out_name, res, a.with_depth)
            kind = episode_kind(meta)
            hclass, h_nominal = episode_schedule_height(meta, kind)
            start_pose = meta.get("start_pose") or {}
            attrs = {
                "episode_kind": kind, "height_class": hclass, "tool_height_nominal_cm": h_nominal,
                "start_kind": meta.get("start_kind") or "unknown",
                "start_tcp_xyz_m": start_pose.get("tcp_xyz_m") or m["start_xyz_m"],
                "start_joints_rad": start_pose.get("joints_rad"),
                "pose_source": "xarm5_encoders", "xarm5_aligned": True, "builder_version": BUILDER_VERSION,
                "source_dataset": raw.name, "source_raw": raw.name, "source_episode": name, "raw_episode": name,
                "frame": limits.base_frame, "ee_frame": limits.tcp_frame,
                "orientation_mode": limits.orientation_mode, "relative_coordinates": limits.relative,
                "home_xyz_m": limits.home_xyz.tolist(), "quaternion_hemisphere": "home",
                "sampling_rate_hz": float(a.rate_hz), "total_steps": m["frames"], "done_frames": m["done_frames"],
                "done_radius_m": float(a.done_radius_m), "done_trimmed_frames": m["done_trimmed_frames"],
                "hold_steps": int(m["hold_s"] * a.rate_hz + 0.5), "travel_m": m["travel_m"],
                "max_speed_m_s": m["max_speed_m_s"], "mean_speed_m_s": m["mean_speed_m_s"],
                "max_orientation_deviation_rad": m["max_orientation_deviation_rad"],
                "initial_pos_xyz_m": m["start_xyz_m"], "start_anchor": "encoders",
                "trajectory_filter": {"enabled": False},
                "schedule": meta.get("schedule"), "label": meta.get("label", ""),
                "stop_reason": meta.get("stop_reason"), "save_trigger": meta.get("save_trigger"),
                "start_override": bool(meta.get("start_override", False)),
                "robot_time_offset_s": float(a.robot_time_offset_s), "audit_flags": list(problems),
                "audit_warnings": list(warns), "qa_problems": list(problems), "qa_warnings": list(warns),
                "validation_verdict": "OK" if not problems else "REVISAR", "camera": meta.get("camera"),
                "raw_created_utc": meta.get("created_utc"), "raw_git_commit": meta.get("git_commit"),
                "raw_npz_sha256": meta.get("npz_sha256"), "timestamp": time.time(),
                "quality": {"duration_s": m["duration_s"], "frames": m["frames"], "rate_hz": float(a.rate_hz),
                            "lost_frames": int(round(m["lost_fraction"] * m["frames"])),
                            "max_image_offset_ms": m["max_image_offset_ms"], "max_robot_gap_s": m["max_robot_gap_s"],
                            "max_camera_gap_s": m["max_camera_gap_s"], "inliers_median": "n/a"},
            }
            out_root[out_name].attrs.update(json.loads(json.dumps(attrs, default=str)))
            flags = list(problems) + list(warns)
            report_eps[out_name] = {"source_raw": raw.name, "source_episode": name, "label": meta.get("label", ""),
                                    "episode_kind": kind, "height_class": hclass, "start_kind": attrs["start_kind"],
                                    "flags": flags, "problems": problems, "warnings": warns, **m}
            height_infos[out_name] = {"raw": raw.name, "day": episode_day(meta), "kind": kind, "final_z": m["final_xyz_m"][2]}
            items.append({"name": out_name, "label": meta.get("label", "") or name, "flags": flags, "thumbs": thumbs,
                          "frames": m["frames"], "done_frames": m["done_frames"], "xyz": res["xyz"]})
            n_out += 1
            log.info("%s -> %s | %d frames | done %d | recorrido %.2f m | %s", key, out_name, m["frames"], m["done_frames"],
                     m["travel_m"], ("ADVERTENCIAS: " + "; ".join(warns)) if warns else "ok")
            del res
    for out_name, est in estimate_tool_heights(height_infos).items():
        out_root[out_name].attrs.update(json.loads(json.dumps(est)))
        report_eps[out_name].update(est)
    by_kind = {k: sum(1 for e in report_eps.values() if e["episode_kind"] == k) for k in ("A", "B", "C", "D1", "D2")}
    by_class = sorted({e["height_class"] for e in report_eps.values()})
    height_by_class = {c: summarize(e["tool_height_est_m"] for e in report_eps.values()
                                    if e["height_class"] == c and e["tool_height_est_m"] == e["tool_height_est_m"])
                       for c in by_class}
    if n_out:
        log.info("Por tipo: %s | por clase de altura: %s", by_kind,
                 {c: sum(1 for e in report_eps.values() if e["height_class"] == c) for c in by_class})
        for c, sm in height_by_class.items():
            if sm:
                log.info("  tool_height_est_m (%s): min %.3f, mediana %.3f, p90 %.3f, max %.3f m", c, sm["min"], sm["median"], sm["p90"], sm["max"])
    conv = {
        "builder": "build_freedrive_dataset.py", "builder_version": BUILDER_VERSION, "raw_format_version": RAW_FORMAT_VERSION,
        "pose_source": "xarm5_encoders", "source_raw": [r.name for r in raws], "destination": dst.name,
        "timestamp": time.time(), "relative_coordinates": limits.relative, "quaternion_hemisphere": "home",
        "quaternion_reference_xyzw": [float(v) for v in limits.q_ref], "orientation_mode": limits.orientation_mode,
        "home_xyz_m": limits.home_xyz.tolist(), "home_rpy_rad": list(limits.home_rpy),
        "pitch_limits_rad": list(limits.pitch_limits), "yaw_limits_rad": list(limits.yaw_limits),
        "extrinsic_calibrated": "n/a", "tcp_to_camera_xyz_m": "n/a", "tcp_to_camera_rpy_rad": "n/a",
        "trajectory_filter": {"enabled": False}, "start_poses": None, "reference": ref_path.name,
        "note": "La extrínseca cámara-TCP no se usa: la pose sale de los encoders del xArm5 (TCP en link_base).",
        "params": {k: v for k, v in vars(a).items() if k not in ("raw", "dst", "report")},
        "with_depth": bool(a.with_depth), "keep_flagged": bool(a.keep_flagged),
    }
    out_root.attrs.update({"xarm5_conversion": json.loads(json.dumps(conv, default=str))})
    report = dict(conv)
    report.update({"episodes": report_eps, "excluded": excluded,
                   "summary": {"raw_seen": n_seen, "written": n_out, "excluded": len(excluded),
                               "discarded_by_marker": n_marker,
                               "by_episode_kind": by_kind,
                               "by_height_class": {c: sum(1 for e in report_eps.values() if e["height_class"] == c) for c in by_class},
                               "tool_height_est_m_by_class": height_by_class,
                               "with_warnings": sum(1 for e in report_eps.values() if e["warnings"]),
                               "duration_s": summarize(e["duration_s"] for e in report_eps.values()),
                               "travel_m": summarize(e["travel_m"] for e in report_eps.values()),
                               "frames": summarize(e["frames"] for e in report_eps.values()),
                               "done_frames": summarize(e["done_frames"] for e in report_eps.values())}})
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    if items:
        sheet = plot_contact_sheet(dst.with_name(dst.stem + "_contact_sheet.png"), dst.stem, items)
        plot_trajectories(dst.with_name(dst.stem + "_trajectories.png"), dst.stem, items, limits)
        log.info("Figuras: %s, %s", ", ".join(p.name for p in sheet), dst.stem + "_trajectories.png")
    log.info("%d crudos vistos, %d episodios escritos en %s, %d excluidos (%d descartados por marcador [U][U]). Informe: %s",
             n_seen, n_out, dst, len(excluded), n_marker, report_path)
    for k, v in excluded.items():
        log.info("  excluido %s: %s", k, "; ".join(v))
    if n_out == 0:
        log.error("Ningún episodio válido.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
