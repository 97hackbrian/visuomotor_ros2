"""Lógica pura (sin ROS) del recolector de demostraciones en Free-Drive del xArm5 (``xarm5_freedrive_recorder``).

Corre en la Jetson (Python 3.8, Humble): solo numpy, stdlib, PyYAML y ``visuomotor_bringup.xarm5_interface``. Las
funciones de quietud y de programa son copias EXACTAS de ``visuomotor_data_collection`` (ese paquete no está en la
Jetson); ``tests/test_freedrive_logic.py`` comprueba que dan los mismos resultados.

Contenido: conversión de la pose del controlador a TCP, remuestreo a rejilla uniforme, detección de quietud final
(criterio del recolector v8), límites del puente leídos de su YAML, advertencias por muestra, control de calidad del
episodio, programa de celdas y escritura atómica del episodio crudo (formato versión 1).
"""

from __future__ import annotations

import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import socket
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from visuomotor_bringup.xarm5_interface import (
    ReachLimit,
    WorkspaceLimits,
    arm_azimuth,
    arm_plane_params,
    brake_report,
    from_robot_pose,
    joints_near_limits,
    rotation_angle,
    rpy_to_quat,
)

FORMAT_VERSION = 1
STOP_REASONS_OK = ("auto_hold", "manual")


# ---------------------------------------------------------------------------------------------------------------------
# Frenos y entrada al modo libre (confirmación a mano del operador, regla de manos fuera)
# ---------------------------------------------------------------------------------------------------------------------
def brakes_ok(mt_brake: int, mt_able: int, dof: int) -> bool:
    """True si los ``dof`` ejes reportan freno liberado y motor habilitado (bit 1 en ``mt_brake`` y ``mt_able``)."""
    return bool(brake_report(int(mt_brake), int(mt_able), int(dof))[0])


def brakes_problem_text(mt_brake: int, mt_able: int, dof: int, err: int = 0) -> Optional[str]:
    """Texto de voz (español) con lo que impide confirmar los frenos, o None si todo está liberado y sin error."""
    if int(err) != 0:
        return "Error C%d: en RViz, Release brakes limpia el error; luego pulsa B." % int(err)
    ok, stuck, disabled = brake_report(int(mt_brake), int(mt_able), int(dof))
    if ok:
        return None
    parts = []
    if stuck:
        parts.append("freno puesto en la junta %s" % ", ".join(str(j) for j in stuck))
    if disabled:
        parts.append("motor deshabilitado en la junta %s" % ", ".join(str(j) for j in disabled))
    return ("No se liberaron todos los frenos: %s. En RViz: Engage brakes y luego Release brakes hasta que se "
            "liberen todas; después pulsa B." % "; ".join(parts))


def brakes_should_invalidate(robot: Optional[dict], age_s: float, stream_timeout_s: float, dof: int) -> bool:
    """True si una confirmación de frenos ya no vale: error del controlador, algún bit de ``mt_brake``/``mt_able`` en 0
    o ``robot_states`` sin datos (``robot`` None o más viejo que ``stream_timeout_s``)."""
    if robot is None or age_s > stream_timeout_s:
        return True
    if int(robot.get("err", 0)) != 0:
        return True
    return not brakes_ok(robot.get("mt_brake", 0), robot.get("mt_able", 0), dof)


def entry_settle_problem(robot: Optional[dict], age_s: float, stream_timeout_s: float, mode: int = 2) -> Optional[str]:
    """Motivo (None si todo bien) por el que el modo libre no se sostiene tras entrar: robot_states sin datos nuevos,
    el modo distinto de ``mode`` o un error del controlador (C37 si el brazo estaba agarrado al entrar)."""
    if robot is None or age_s > stream_timeout_s:
        return "sin robot_states reciente"
    if int(robot.get("mode", -1)) != mode:
        return "modo %d (err C%d)" % (int(robot.get("mode", -1)), int(robot.get("err", 0)))
    if int(robot.get("err", 0)) != 0:
        return "error C%d" % int(robot.get("err", 0))
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Pose del controlador -> TCP
# ---------------------------------------------------------------------------------------------------------------------
def tcp_from_pose_mm_rad(pose6: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """``RobotMsg.pose`` (mm, rad) a ``(xyz en m, cuaternión xyzw)``: la misma conversión del TF del puente."""
    xyz, rpy = from_robot_pose(pose6)
    return xyz, rpy_to_quat(*rpy)


def tcp_arrays(robot_pose: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Versión sobre un arreglo ``(N, 6)``: devuelve ``xyz (N, 3)`` y ``quat (N, 4)``."""
    pose = np.asarray(robot_pose, dtype=np.float64).reshape(-1, 6)
    xyz = np.zeros((len(pose), 3))
    quat = np.zeros((len(pose), 4))
    for i, row in enumerate(pose):
        xyz[i], quat[i] = tcp_from_pose_mm_rad(row)
    return xyz, quat


def resample_uniform(t: np.ndarray, values: np.ndarray, rate_hz: float) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolación lineal en una rejilla uniforme de ``1/rate_hz`` desde ``t[0]``. Devuelve ``(t_grid, values)``.

    ``t`` debe ser creciente; los sellos repetidos se descartan. Con menos de 2 muestras devuelve lo recibido."""
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if len(t) < 2:
        return t.copy(), v.copy()
    keep = np.concatenate([[True], np.diff(t) > 0.0])
    t, v = t[keep], v[keep]
    if len(t) < 2:
        return t.copy(), v.copy()
    n = int(math.floor((t[-1] - t[0]) * rate_hz + 1e-9)) + 1
    tg = t[0] + np.arange(n) / rate_hz
    if v.ndim == 1:
        return tg, np.interp(tg, t, v)
    return tg, np.stack([np.interp(tg, t, v[:, k]) for k in range(v.shape[1])], axis=1)


# ---------------------------------------------------------------------------------------------------------------------
# Quietud (copias de visuomotor_data_collection/vo_episode_logic.py)
# ---------------------------------------------------------------------------------------------------------------------
def smoothed_speeds(p: np.ndarray, rate_hz: float, window_s: float) -> np.ndarray:
    """Velocidad (m/s) como desplazamiento en una ventana centrada de ``window_s`` (robusta al ruido por frame)."""
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    k = max(1, int(round(window_s * rate_hz / 2.0)))
    v = np.zeros(n)
    for i in range(n):
        a, b = max(0, i - k), min(n - 1, i + k)
        if b > a:
            v[i] = np.linalg.norm(p[b] - p[a]) / ((b - a) / rate_hz)
    return v


def detect_hold_start(p: np.ndarray, rate_hz: float, static_speed: float, window_s: float) -> Optional[int]:
    """Primer índice del tramo final quieto (todas las velocidades suavizadas ≤ ``static_speed`` hasta el final)."""
    v = smoothed_speeds(p, rate_hz, window_s)
    if len(v) == 0 or v[-1] > static_speed:
        return None
    i = len(v) - 1
    while i > 0 and v[i - 1] <= static_speed:
        i -= 1
    return i


def trailing_static_s(p: np.ndarray, rate_hz: float, static_speed: float, window_s: float) -> float:
    """Duración (s) del tramo final quieto; 0 si el último frame se mueve."""
    i = detect_hold_start(p, rate_hz, static_speed, window_s)
    return 0.0 if i is None else (len(p) - i) / rate_hz


def max_travel(p: np.ndarray) -> float:
    """Distancia máxima (m) alcanzada desde la posición inicial."""
    p = np.asarray(p, dtype=np.float64)
    return float(np.linalg.norm(p - p[0], axis=1).max()) if len(p) else 0.0


def auto_save_ready(p: np.ndarray, rate_hz: float, min_travel_m: float, min_hold_s: float, margin_s: float,
                    static_speed: float, window_s: float) -> bool:
    """Guardado automático: la cámara ya se alejó del inicio al menos ``min_travel_m`` (al empezar también está
    quieta) y lleva quieta al final ``min_hold_s + margin_s``."""
    if len(p) < 2 or max_travel(p) < min_travel_m:
        return False
    return trailing_static_s(p, rate_hz, static_speed, window_s) >= min_hold_s + margin_s


def angular_speeds(quats: np.ndarray, rate_hz: float, window_s: float) -> np.ndarray:
    """Velocidad angular (rad/s) con la misma ventana centrada de ``smoothed_speeds`` (ángulo entre los extremos)."""
    q = np.asarray(quats, dtype=np.float64)
    n = len(q)
    k = max(1, int(round(window_s * rate_hz / 2.0)))
    w = np.zeros(n)
    for i in range(n):
        a, b = max(0, i - k), min(n - 1, i + k)
        if b > a:
            dot = min(1.0, abs(float(np.dot(q[a], q[b]))
                               / max(1e-12, float(np.linalg.norm(q[a]) * np.linalg.norm(q[b])))))
            w[i] = 2.0 * math.acos(dot) / ((b - a) / rate_hz)
    return w


def onset_index(p: np.ndarray, move_thresh_m: float = 0.01) -> Optional[int]:
    """Primer índice en que la posición se aleja más de ``move_thresh_m`` de la inicial (None si nunca)."""
    p = np.asarray(p, dtype=np.float64)
    if len(p) == 0:
        return None
    idx = np.nonzero(np.linalg.norm(p - p[0], axis=1) > move_thresh_m)[0]
    return int(idx[0]) if len(idx) else None


def _continuous_quats(quat: np.ndarray) -> np.ndarray:
    """Cuaterniones con signo continuo entre muestras (para interpolar sin saltos)."""
    q = np.asarray(quat, dtype=np.float64).copy()
    for i in range(1, len(q)):
        if float(np.dot(q[i], q[i - 1])) < 0.0:
            q[i] = -q[i]
    return q


def _resample_pose(t, xyz, quat, rate_hz) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tg, p = resample_uniform(t, xyz, rate_hz)
    _, q = resample_uniform(t, _continuous_quats(quat), rate_hz)
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(norms, 1e-12)
    return tg, p, q


def auto_stop_ready(t: np.ndarray, xyz: np.ndarray, quat: np.ndarray, params: dict) -> Tuple[bool, dict]:
    """¿Se puede parar solo? Remuestrea a ``analysis_rate_hz`` y exige el criterio del guardado automático del v8
    (``auto_save_ready`` con ``auto_stop_hold_s``) y que el giro suavizado del tramo final no pase de
    ``static_ang_speed_rad_s``. Devuelve ``(listo, info)``."""
    rate = float(params["analysis_rate_hz"])
    info = {"n": 0, "travel_m": 0.0, "static_s": 0.0, "ang_speed_rad_s": None}
    t = np.asarray(t, dtype=np.float64)
    if len(t) < 3:
        return False, info
    _, p, q = _resample_pose(t, xyz, quat, rate)
    info["n"] = int(len(p))
    if len(p) < 2:
        return False, info
    hold = float(params["auto_stop_hold_s"])
    win = float(params["static_window_s"])
    info["travel_m"] = max_travel(p)
    info["static_s"] = trailing_static_s(p, rate, float(params["static_speed_m_s"]), win)
    ok = auto_save_ready(p, rate, float(params["min_travel_m"]), hold, 0.0, float(params["static_speed_m_s"]), win)
    if not ok:
        return False, info
    n_tail = min(len(q), max(2, int(math.ceil(hold * rate))))
    ang = angular_speeds(q[-n_tail:], rate, win)
    info["ang_speed_rad_s"] = float(ang.max())
    return bool(info["ang_speed_rad_s"] <= float(params["static_ang_speed_rad_s"])), info


def onset_hold_times(robot_stamp: np.ndarray, robot_pose: np.ndarray, params: dict
                     ) -> Tuple[Optional[float], Optional[float]]:
    """Instantes (sello del robot) del inicio del movimiento y del inicio del tramo final quieto; None si no hay."""
    rate = float(params["analysis_rate_hz"])
    t = np.asarray(robot_stamp, dtype=np.float64)
    if len(t) < 3:
        return None, None
    xyz, _ = tcp_arrays(robot_pose)
    tg, p = resample_uniform(t, xyz, rate)
    if len(p) < 2:
        return None, None
    on = onset_index(p)
    hold = detect_hold_start(p, rate, float(params["static_speed_m_s"]), float(params["static_window_s"]))
    return (None if on is None else float(tg[on])), (None if hold is None else float(tg[hold]))


# ---------------------------------------------------------------------------------------------------------------------
# Límites del puente
# ---------------------------------------------------------------------------------------------------------------------
class BridgeLimits(object):
    """Límites y parámetros del puente que usa el recolector (los mismos que lee ``xarm5_bridge`` de su YAML)."""

    def __init__(self, workspace, reach, pitch_min, pitch_max, yaw_min, yaw_max, joint_lower, joint_upper,
                 joint_margin, home3_joints, dof, free_drive):
        self.workspace = workspace
        self.reach = reach
        self.pitch_min, self.pitch_max = float(pitch_min), float(pitch_max)
        self.yaw_min, self.yaw_max = float(yaw_min), float(yaw_max)
        self.joint_lower = [float(v) for v in joint_lower]
        self.joint_upper = [float(v) for v in joint_upper]
        self.joint_margin = float(joint_margin)
        self.home3_joints = [float(v) for v in home3_joints]
        self.dof = int(dof)
        self.free_drive = dict(free_drive)

    def as_dict(self) -> dict:
        """Resumen serializable (JSON) de los límites."""
        w = self.workspace
        return {"workspace": {"x": [w.x_min, w.x_max], "y": [w.y_min, w.y_max], "z": [w.z_min, w.z_max],
                              "radius_xy": [w.min_radius_xy, w.max_radius_xy]},
                "reach_m": [self.reach.min_reach, self.reach.max_reach],
                "pitch_rad": [self.pitch_min, self.pitch_max], "yaw_rad": [self.yaw_min, self.yaw_max],
                "joint_margin_rad": self.joint_margin}


def load_bridge_limits(yaml_path) -> BridgeLimits:
    """Lee ``xarm5_bridge.ros__parameters`` del YAML del puente y arma los mismos límites que el nodo (con los mismos
    valores por defecto del puente si falta una clave)."""
    import yaml  # PyYAML (disponible en la Jetson y en el PC)

    with open(str(yaml_path), "r") as f:
        data = yaml.safe_load(f) or {}
    params = ((data.get("xarm5_bridge") or {}).get("ros__parameters")) or {}

    def g(name, default):
        return params.get(name, default)

    workspace = WorkspaceLimits(
        g("workspace_x_min", 0.15), g("workspace_x_max", 0.55), g("workspace_y_min", -0.30),
        g("workspace_y_max", 0.30), g("workspace_z_min", 0.10), g("workspace_z_max", 0.50),
        g("workspace_min_radius_xy", 0.15), g("workspace_max_radius_xy", 0.60))
    reach = ReachLimit([float(v) for v in g("workspace_shoulder_xyz_m", [0.0, 0.0, 0.267])],
                       [float(v) for v in g("workspace_wrist_offset_m", [-0.076, 0.0, -0.097])],
                       float(g("workspace_max_reach_m", 0.6086)), float(g("workspace_min_reach_m", 0.12)))
    two_pi = 2.0 * math.pi
    free_drive = {
        "enabled": bool(g("free_drive_enabled", False)),
        "payload_measured": bool(g("free_drive_payload_measured", False)),
        "set_tcp_load": bool(g("free_drive_set_tcp_load", True)),
        "tcp_load_kg": float(g("free_drive_tcp_load_kg", 0.0)),
        "tcp_load_cog_mm": [float(v) for v in g("free_drive_tcp_load_cog_mm", [0.0, 0.0, 0.0])],
        "teach_sensitivity": int(g("free_drive_teach_sensitivity", 0)),
        "heartbeat_topic": str(g("free_drive_heartbeat_topic", "/xarm5_freedrive/heartbeat")),
        "heartbeat_timeout_s": float(g("free_drive_heartbeat_timeout_s", 1.0)),
        "max_duration_s": float(g("free_drive_max_duration_s", 180.0)),
        "confirm_timeout_s": float(g("free_drive_confirm_timeout_s", 3.0)),
    }
    return BridgeLimits(
        workspace, reach, g("arm_plane_pitch_min", -0.5), g("arm_plane_pitch_max", 0.5),
        g("yaw_min", -3.0892), g("yaw_max", 3.0892),
        g("joint_lower_limits_rad", [-two_pi, -2.042035, -3.822271, -1.692969, -two_pi]),
        g("joint_upper_limits_rad", [two_pi, 2.024582, 0.174533, math.pi, two_pi]),
        g("joint_limit_margin_rad", 0.10), g("home3_joints_rad", [0.0, 0.0, 0.0, 0.0, 0.0]),
        g("dof", 5), free_drive)


def sample_warnings(xyz, quat, joints, limits: BridgeLimits, joint_warn_margin_rad: float,
                    angle_margin_rad: float = 0.02, reach_margin_m: float = 0.0) -> List[str]:
    """Advertencias de UNA muestra (TCP en ``link_base``): ``box``, ``reach``, ``pitch``, ``yaw``, ``joint_J<n>``.

    ``pitch`` y ``yaw`` saltan a menos de ``angle_margin_rad`` del límite del puente (o más allá). ``box`` y ``reach``
    saltan solo si la pose sale por más de ``reach_margin_m`` (0 = como antes: HOME3 está justo sobre dos caras de la
    caja y con margen 0 daba falsas alarmas)."""
    out = []
    xyz = np.asarray(xyz, dtype=np.float64)
    inside, clamped = limits.workspace.clamp(xyz)
    if clamped and float(np.linalg.norm(np.asarray(inside, dtype=np.float64) - xyz)) > float(reach_margin_m):
        out.append("box")
    pitch, yaw = arm_plane_params(quat, arm_azimuth(xyz))
    r = limits.reach.reach(xyz, pitch)
    m = float(reach_margin_m)
    if r > limits.reach.max_reach + m or r < limits.reach.min_reach - m:
        out.append("reach")
    if pitch > limits.pitch_max - angle_margin_rad or pitch < limits.pitch_min + angle_margin_rad:
        out.append("pitch")
    if yaw > limits.yaw_max - angle_margin_rad or yaw < limits.yaw_min + angle_margin_rad:
        out.append("yaw")
    if joints is not None and len(joints):
        for num, _q, _lim in joints_near_limits(joints, limits.joint_lower, limits.joint_upper,
                                                float(joint_warn_margin_rad)):
            out.append("joint_J%d" % num)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Control de calidad del episodio
# ---------------------------------------------------------------------------------------------------------------------
def _max_gap(t: np.ndarray) -> float:
    return float(np.max(np.diff(t))) if len(t) > 1 else 0.0


def expected_frames(stamps) -> Tuple[int, int]:
    """``(esperados, perdidos)`` de un flujo de cuadros según sus sellos: el paso nominal es la mediana de los
    intervalos y se esperan ``round(duración / paso) + 1`` cuadros. ``(n, 0)`` si hay menos de 3."""
    t = np.asarray(stamps, dtype=np.float64)
    if len(t) < 3:
        return int(len(t)), 0
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return int(len(t)), 0
    exp = int(round(float(t[-1] - t[0]) / dt)) + 1
    return max(exp, int(len(t))), max(0, exp - int(len(t)))


def episode_qc(rec: dict, params: dict, limits: BridgeLimits) -> dict:
    """Control de calidad de un episodio. ``rec`` trae los arreglos del formato v1 (``robot_*``, ``image_*``,
    ``depth_stamp``) y ``stop_reason``. Devuelve ``{ok, problems, warnings, metrics}``."""
    problems: List[str] = []
    warnings: List[str] = []
    rate = float(params["analysis_rate_hz"])
    stop_reason = str(rec.get("stop_reason", ""))
    if stop_reason not in STOP_REASONS_OK:
        problems.append("stop_reason=%s (se esperaba auto_hold o manual)" % (stop_reason or "ninguno"))

    n_robot = len(rec["robot_stamp"])
    n_img = len(rec["image_stamp"])
    n_depth = len(rec["depth_stamp"]) if "depth_stamp" in rec else 0
    metrics = {"n_robot": int(n_robot), "n_images": int(n_img), "n_depth": int(n_depth)}
    if n_robot < 3:
        problems.append("muestras del robot insuficientes (%d)" % n_robot)
        return {"ok": False, "problems": problems, "warnings": warnings, "metrics": metrics}

    t_robot = np.asarray(rec["robot_stamp"], dtype=np.float64)
    recv = np.asarray(rec["robot_recv"], dtype=np.float64)
    duration = float(recv[-1] - recv[0])
    mode = np.asarray(rec["robot_mode"])
    err = np.asarray(rec["robot_err"])
    if np.any(mode != 2):
        problems.append("%d muestras con modo != 2 (fuera del modo manual)" % int(np.sum(mode != 2)))
    if np.any(err != 0):
        problems.append("%d muestras con error del controlador != 0" % int(np.sum(err != 0)))
    # Los huecos que invalidan el episodio se miden con los SELLOS de los datos: un atraso del recolector (recv) no
    # pierde datos salvo que desborde la cola, y entonces aparece un hueco en los sellos.
    robot_gap = _max_gap(t_robot)
    robot_recv_gap = _max_gap(recv)
    img_stamp = np.asarray(rec["image_stamp"], dtype=np.float64)
    cam_gap = _max_gap(img_stamp) if n_img > 1 else duration
    cam_recv_gap = _max_gap(np.asarray(rec["image_recv"], dtype=np.float64)) if n_img > 1 else duration
    depth_gap = _max_gap(np.asarray(rec["depth_stamp"], dtype=np.float64)) if n_depth > 1 else 0.0
    if robot_gap > float(params["robot_gap_problem_s"]):
        problems.append("hueco del robot de %.2f s (> %.2f s)" % (robot_gap, float(params["robot_gap_problem_s"])))
    if n_img < 2 or cam_gap > float(params["camera_gap_problem_s"]):
        problems.append("hueco de cámara de %.2f s (> %.2f s)" % (cam_gap, float(params["camera_gap_problem_s"])))
    if duration > 0 and n_img / duration < 2.0:
        problems.append("menos de 2 imágenes por segundo (%.1f)" % (n_img / duration))
    if robot_recv_gap > float(params["robot_gap_problem_s"]):
        warnings.append("el recolector se atrasó %.2f s con el robot; los datos usan los sellos" % robot_recv_gap)
    if cam_recv_gap > float(params["camera_gap_problem_s"]):
        warnings.append("el recolector se atrasó %.2f s con la cámara; los datos usan los sellos" % cam_recv_gap)
    if depth_gap > float(params["camera_gap_problem_s"]):
        warnings.append("hueco de profundidad de %.2f s (opcional)" % depth_gap)

    xyz_raw, quat_raw = tcp_arrays(rec["robot_pose"])
    tg, p, q = _resample_pose(t_robot, xyz_raw, quat_raw, rate)
    joints = np.asarray(rec["robot_joints"], dtype=np.float64)
    _, jg = resample_uniform(t_robot, joints, rate) if len(t_robot) > 1 else (tg, joints)
    if len(jg) != len(p):
        jg = np.resize(jg, (len(p), joints.shape[1]))

    travel = max_travel(p)
    if travel < float(params["min_travel_m"]):
        problems.append("recorrido de %.3f m (< %.3f m)" % (travel, float(params["min_travel_m"])))
    static_win = float(params["static_window_s"])
    static_speed = float(params["static_speed_m_s"])
    hold_s = trailing_static_s(p, rate, static_speed, static_win)
    if hold_s < float(params["min_hold_s"]):
        problems.append("tramo final quieto de %.2f s (< %.2f s)" % (hold_s, float(params["min_hold_s"])))

    speeds = smoothed_speeds(p, rate, static_win)
    ws_margin = float(params["joint_warn_margin_rad"])
    per_sample = [sample_warnings(p[i], q[i], jg[i], limits, ws_margin) for i in range(len(p))]
    n_last = max(1, int(round(1.0 * rate)))
    final_bad = sorted({w for ws in per_sample[-n_last:] for w in ws if w in ("box", "reach")})
    if final_bad:
        problems.append("pose final fuera de %s" % " y ".join(final_bad))
    counts: Dict[str, int] = {}
    for ws in per_sample[:-n_last] if len(per_sample) > n_last else []:
        for w in ws:
            counts[w] = counts.get(w, 0) + 1
    body = max(1, len(per_sample) - n_last)
    for key in sorted(counts):
        warnings.append("%s en %.1f%% de los frames" % (key, 100.0 * counts[key] / body))
    vmax = float(speeds.max()) if len(speeds) else 0.0
    if vmax > float(params["speed_warn_m_s"]):
        warnings.append("velocidad máxima %.3f m/s (> %.3f m/s)" % (vmax, float(params["speed_warn_m_s"])))

    lo, hi = np.asarray(limits.joint_lower[:jg.shape[1]]), np.asarray(limits.joint_upper[:jg.shape[1]])
    jmargin = float(np.min(np.minimum(jg - lo, hi - jg))) if len(jg) else float("nan")
    outside = sum(1 for ws in per_sample if "box" in ws or "reach" in ws)
    img_exp, img_lost = expected_frames(img_stamp)
    dep_exp, dep_lost = expected_frames(rec["depth_stamp"]) if n_depth > 2 else (n_depth, 0)
    metrics.update({
        "img_expected": img_exp, "img_lost": img_lost, "depth_expected": dep_exp, "depth_lost": dep_lost,
        "duration_s": duration, "travel_m": travel, "final_static_s": hold_s, "max_speed_m_s": vmax,
        "pct_frames_outside": 100.0 * outside / max(1, len(per_sample)), "min_joint_margin_rad": jmargin,
        "max_robot_gap_s": robot_gap, "max_camera_gap_s": cam_gap, "max_depth_gap_s": depth_gap,
        "max_robot_recv_gap_s": robot_recv_gap, "max_camera_recv_gap_s": cam_recv_gap,
    })
    return {"ok": not problems, "problems": problems, "warnings": warnings, "metrics": metrics}


# ---------------------------------------------------------------------------------------------------------------------
# Programa de celdas (copias de visuomotor_data_collection/vo_schedule.py + CSV con columnas extra)
# ---------------------------------------------------------------------------------------------------------------------
def yaw_words(yaw_deg: float) -> str:
    """'0° de frente', '45° a la derecha', '90° a la izquierda', '180° hacia la base'."""
    y = ((float(yaw_deg) + 180.0) % 360.0) - 180.0
    if abs(y) < 1e-6:
        return "0° de frente"
    if abs(abs(y) - 180.0) < 1e-6:
        return "180° hacia la base"
    return "%.0f° a la %s" % (abs(y), "derecha" if y > 0 else "izquierda")


def episode_label(cell: int, yaw_deg: float) -> str:
    """Etiqueta ``c5 +90``, ``c4 180``, ``c1 0``."""
    y = ((float(yaw_deg) + 180.0) % 360.0) - 180.0
    if abs(y) < 1e-6:
        ys = "0"
    elif abs(abs(y) - 180.0) < 1e-6:
        ys = "180"
    else:
        ys = "%+g" % y
    return "c%d %s" % (int(cell), ys)


ENTRY_KINDS = ("A", "B", "C", "D1", "D2")
HEIGHT_WORDS = {"mesa": "sobre la mesa", "plataforma": "sobre una plataforma", "baja": "mano a altura baja",
                "media": "mano a altura media", "alta": "mano a altura alta"}
_UNITS = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce",
          "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte", "veintiuno",
          "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho",
          "veintinueve"]
_TENS = {30: "treinta", 40: "cuarenta", 50: "cincuenta", 60: "sesenta", 70: "setenta", 80: "ochenta", 90: "noventa"}


def spanish_number(n: int) -> str:
    """Entero 0..199 en palabras (para la voz); fuera de rango, los dígitos."""
    n = int(n)
    if n < 0 or n > 199:
        return str(n)
    if n < 30:
        return _UNITS[n]
    if n < 100:
        t, u = (n // 10) * 10, n % 10
        return _TENS[t] if u == 0 else "%s y %s" % (_TENS[t], _UNITS[u])
    if n == 100:
        return "cien"
    return "ciento " + spanish_number(n - 100)


def yaw_spoken(yaw_deg: float) -> str:
    """Orientación de las hojas hablada: 'cero', 'más noventa', 'menos cuarenta y cinco', 'ciento ochenta'."""
    y = ((float(yaw_deg) + 180.0) % 360.0) - 180.0
    if abs(abs(y) - 180.0) < 1e-6:
        return spanish_number(180)
    r = int(round(abs(y)))
    if r == 0:
        return "cero"
    return ("más " if y > 0 else "menos ") + spanish_number(r)


def _cm_words(cm: float) -> str:
    return spanish_number(int(round(cm))) if abs(cm - round(cm)) < 1e-6 else ("%g" % cm)


def entry_kind(entry) -> str:
    """Tipo del programa v2 (``A``, ``B``, ``C``, ``D1``, ``D2``) o '' si es un programa v1 sin tipos."""
    return str((entry or {}).get("kind") or "").strip().upper()


def entry_start_mode(entry) -> str:
    """``previous_end`` si la entrada parte de la pose final del episodio anterior (D1); si no, ``home3``."""
    return "previous_end" if str((entry or {}).get("start") or "").strip() == "previous_end" else "home3"


def episode_label_entry(entry) -> str:
    """Etiqueta del episodio con el tipo del programa v2: ``A c5 +90``, ``B15 c5 +90``, ``C-media c2 0``, ``D1 c7 -45``;
    sin tipo (programa v1), la de siempre (``c5 +90``)."""
    base = episode_label(entry["cell"], entry["yaw_deg"])
    kind = entry_kind(entry)
    if not kind:
        return base
    hc = str(entry.get("height_class") or "")
    if kind == "B" and entry.get("platform_cm") not in (None, ""):
        kind = "B%g" % float(entry["platform_cm"])
    elif kind == "C" and hc:
        kind = "C-%s" % hc
    elif kind in ("D1", "D2") and hc:
        kind = "%s-%s" % (kind, hc)
    return "%s %s" % (kind, base)


def entry_announcement(entry) -> str:
    """Frase de voz del PRÓXIMO episodio (corta, en español). Programa v1 (sin tipo): celda y hojas como siempre."""
    cell = int(entry["cell"])
    kind = entry_kind(entry)
    if not kind:
        return "Siguiente: celda %d, hojas %s. Espacio para empezar." % (
            cell, yaw_words(entry["yaw_deg"]).replace("°", " grados"))
    where = "celda %s, %s" % (spanish_number(cell), yaw_spoken(entry["yaw_deg"]))
    hc = str(entry.get("height_class") or "")
    plat = entry.get("platform_cm")
    if kind == "A":
        text = "Herramienta sobre la mesa, %s." % where
    elif kind == "B":
        text = ("Plataforma de %s centímetros, %s." % (_cm_words(float(plat)), where) if plat not in (None, "")
                else "Plataforma, %s." % where)
    elif kind == "C":
        text = "Herramienta en la mano, altura %s, %s." % (hc or "media", where)
    elif kind == "D1":
        text = ("Reaproximación: sin mover el brazo, desplace la herramienta un poco, entre cinco y quince centímetros, "
                "o gírela a %s, sin sacarla de la vista de la cámara." % yaw_spoken(entry["yaw_deg"]))
    elif kind == "D2":
        text = "Corrección: a mitad de camino, mueva la herramienta. Empiece en %s." % where
    else:
        text = "%s, %s." % (kind, where)
    return text + " Espacio para empezar."


def entry_short_spoken(entry) -> str:
    """Etiqueta corta de voz de la entrada (sin «Espacio para empezar»), p. ej. «Mesa, celda dos, ciento ochenta»."""
    if entry is None:
        return ""
    cell = int(entry["cell"])
    where = "celda %s, %s" % (spanish_number(cell), yaw_spoken(entry["yaw_deg"]))
    kind = entry_kind(entry)
    if not kind:
        return where
    hc = str(entry.get("height_class") or "")
    plat = entry.get("platform_cm")
    head = {"A": "Mesa", "B": "Plataforma" if plat in (None, "") else "Plataforma de %s centímetros" % _cm_words(float(plat)),
            "C": "Mano, altura %s" % (hc or "media"), "D1": "Reaproximación", "D2": "Corrección"}.get(kind, kind)
    return "%s, %s" % (head, where)


def load_schedule(path) -> List[dict]:
    """Programa CSV como lista de dicts (conserva columnas extra): ``index``/``cell``/``rep`` int, ``yaw_deg``
    float (y ``platform_cm`` / ``tool_height_cm`` float si existen; las demás columnas del programa v2 quedan como
    texto: ``kind``, ``height_class``, ``start``, ``tool_motion``, ``block``)."""
    out = []
    with open(str(path), newline="") as f:
        for row in csv.DictReader(f):
            e = dict(row)
            e["index"] = int(row["index"])
            e["cell"] = int(row["cell"])
            e["yaw_deg"] = float(row["yaw_deg"])
            e["rep"] = int(row.get("rep") or 0)
            for col in ("platform_cm", "tool_height_cm"):
                if col in row and row[col] not in (None, ""):
                    e[col] = float(row[col])
            out.append(e)
    return out


DISCARD_SUFFIX = ".discard.json"
_EPISODE_JSON_RE = re.compile(r"^episode_(\d+)\.json$")


def episode_jsons(dataset_dir) -> list:
    """Rutas ``episode_NNNN.json`` (sin los marcadores ``.discard.json``), ordenadas por índice."""
    d = Path(str(dataset_dir))
    return sorted(p for p in d.glob("episode_*.json") if _EPISODE_JSON_RE.match(p.name))


def discard_marker_path(dataset_dir, stem: str) -> Path:
    return Path(str(dataset_dir)) / (stem + DISCARD_SUFFIX)


def discarded_stems(dataset_dir) -> Set[str]:
    """Episodios (``episode_NNNN``) con marcador de descarte."""
    d = Path(str(dataset_dir))
    return set(p.name[:-len(DISCARD_SUFFIX)] for p in d.glob("episode_*" + DISCARD_SUFFIX))


def last_undoable_episode(dataset_dir) -> Optional[Path]:
    """JSON del último episodio guardado que no tiene marcador de descarte (``None`` si no hay)."""
    gone = discarded_stems(dataset_dir)
    for p in reversed(episode_jsons(dataset_dir)):
        if p.stem not in gone:
            return p
    return None


def write_discard_marker(dataset_dir, stem: str, reason: str, schedule_index, label: str, recorder_version: int,
                         git_commit: str, uid: int = -1, gid: int = -1) -> Path:
    """Escribe ``<stem>.discard.json`` (archivo NUEVO, atómico; nunca toca el npz, el json ni el sha256).
    Falla si el marcador ya existe."""
    path = discard_marker_path(dataset_dir, stem)
    if path.exists():
        raise FileExistsError(str(path))
    meta = {"episode": stem, "schedule_index": None if schedule_index is None else int(schedule_index),
            "label": label, "reason": reason, "decided_by": "operador",
            "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "recorder_version": int(recorder_version), "git_commit": git_commit}
    tmp = path.with_name(path.name + ".tmp")
    with open(str(tmp), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    _finish_file(tmp, uid, gid)
    os.replace(str(tmp), str(path))
    return path


def done_schedule_indices(dataset_dir) -> Set[int]:
    """Índices del programa que algún episodio guardado nombra (lee los JSON). Los episodios con marcador de
    descarte (``[U][U]``) no cuentan: su entrada vuelve a quedar pendiente."""
    done = set()
    gone = discarded_stems(dataset_dir)
    for p in episode_jsons(dataset_dir):
        if p.stem in gone:
            continue
        try:
            sch = (json.loads(p.read_text()) or {}).get("schedule")
        except (OSError, ValueError):
            continue
        if isinstance(sch, dict) and "index" in sch:
            done.add(int(sch["index"]))
    return done


def next_schedule_entry(schedule: Sequence[dict], done, skipped=()) -> Optional[dict]:
    """Primera entrada que no está hecha ni saltada."""
    taken = set(int(i) for i in done) | set(int(i) for i in skipped)
    for e in schedule:
        if int(e["index"]) not in taken:
            return e
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Archivos
# ---------------------------------------------------------------------------------------------------------------------
_EPISODE_RE = re.compile(r"^episode_(\d+)\.(npz|json)$")


def next_episode_index(dataset_dir) -> int:
    """Mayor índice de episodio existente + 1 (0 si no hay)."""
    best = -1
    d = Path(str(dataset_dir))
    if d.is_dir():
        for p in d.iterdir():
            m = _EPISODE_RE.match(p.name)
            if m:
                best = max(best, int(m.group(1)))
    return best + 1


def episode_stem(i: int) -> str:
    return "episode_%04d" % int(i)


def free_disk_gb(path) -> float:
    """Espacio libre (GB) en el disco de ``path`` (sube al primer ancestro existente)."""
    p = Path(str(path))
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(str(p)).free / 1e9


def _finish_file(path: Path, uid: int, gid: int) -> None:
    os.chmod(str(path), 0o644)
    if os.geteuid() == 0 and uid >= 0 and gid >= 0:
        os.chown(str(path), uid, gid)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_episode(dataset_dir, stem: str, arrays: dict, meta: dict, uid: int = -1, gid: int = -1
                  ) -> Tuple[Path, str, int]:
    """Escribe el episodio: ``.npz`` primero, luego ``.json`` (con ``npz_sha256`` y ``npz_bytes``) y ``.sha256``.

    Cada archivo se escribe a un temporal en la misma carpeta y se renombra con ``os.replace`` (atómico). Permisos
    0644 y, si corre como root y ``uid``/``gid`` ≥ 0, propiedad de ese usuario. Devuelve ``(npz, sha256, bytes)``."""
    d = Path(str(dataset_dir))
    d.mkdir(parents=True, exist_ok=True)
    npz, js, sha = d / (stem + ".npz"), d / (stem + ".json"), d / (stem + ".sha256")
    tmp = d / (stem + ".npz.tmp")
    with open(str(tmp), "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    _finish_file(tmp, uid, gid)
    os.replace(str(tmp), str(npz))
    digest, size = _sha256_file(npz), npz.stat().st_size
    meta = dict(meta)
    meta.update({"npz": npz.name, "npz_sha256": digest, "npz_bytes": int(size)})
    tmp = d / (stem + ".json.tmp")
    with open(str(tmp), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=_json_default)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    _finish_file(tmp, uid, gid)
    os.replace(str(tmp), str(js))
    tmp = d / (stem + ".sha256.tmp")
    with open(str(tmp), "w") as f:
        f.write("%s  %s\n" % (digest, npz.name))
    _finish_file(tmp, uid, gid)
    os.replace(str(tmp), str(sha))
    return npz, digest, int(size)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError("no serializable: %r" % (type(o),))


# ---------------------------------------------------------------------------------------------------------------------
# Bloqueo por dataset (un solo recolector por carpeta)
# ---------------------------------------------------------------------------------------------------------------------
LOCK_NAME = ".recorder.lock"


class DatasetLocked(RuntimeError):
    """Otro recolector tiene tomado el bloqueo del dataset (``pid`` si se pudo leer, si no ``None``)."""

    def __init__(self, path, pid=None):
        self.path, self.pid = str(path), pid
        super().__init__("otro recolector usa este dataset (%s, PID %s)" % (self.path, pid if pid else "desconocido"))


def acquire_dataset_lock(dataset_dir, uid: int = -1, gid: int = -1) -> int:
    """Toma ``flock(LOCK_EX | LOCK_NB)`` sobre ``<dataset_dir>/.recorder.lock`` y escribe PID, host y hora (ISO).

    Devuelve el descriptor, que debe mantenerse abierto toda la vida del nodo (``release_dataset_lock`` lo suelta).
    Lanza ``DatasetLocked`` si ya está tomado. El archivo no se borra: basta el flock (el SO lo suelta al morir el
    proceso)."""
    d = Path(str(dataset_dir))
    d.mkdir(parents=True, exist_ok=True)
    path = d / LOCK_NAME
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError):
        pid = None
        try:
            m = re.search(r"pid=(\d+)", os.pread(fd, 512, 0).decode("utf-8", "replace"))
            pid = int(m.group(1)) if m else None
        except OSError:
            pass
        os.close(fd)
        raise DatasetLocked(path, pid)
    os.ftruncate(fd, 0)
    text = "pid=%d host=%s time=%s\n" % (os.getpid(), socket.gethostname(),
                                         datetime.datetime.now().isoformat(timespec="seconds"))
    os.pwrite(fd, text.encode("utf-8"), 0)
    try:
        os.fchmod(fd, 0o644)
        if os.geteuid() == 0 and uid >= 0 and gid >= 0:
            os.fchown(fd, uid, gid)
    except OSError:
        pass
    return fd


def release_dataset_lock(fd) -> None:
    """Suelta el bloqueo (sin borrar el archivo)."""
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------------------------------------------------
# Inicio del episodio: cerca de HOME3, desde la pose final anterior o forzado
# ---------------------------------------------------------------------------------------------------------------------
START_KINDS = ("home3_exact", "home3_near", "previous_end", "override", "unchecked")


def home3_deviation(joints, xyz, quat, home3_joints, home3_xyz=None, home3_quat=None) -> dict:
    """Distancia de la pose actual a HOME3: ``joint_rad`` (máx |junta - home3|), ``pos_m`` y ``rot_deg`` (None si falta
    la pose cartesiana de HOME3)."""
    n = min(len(home3_joints), len(joints))
    dev_j = max(abs(float(joints[i]) - float(home3_joints[i])) for i in range(n)) if n else float("inf")
    dev_p = dev_r = None
    if home3_xyz is not None and xyz is not None:
        dev_p = float(np.linalg.norm(np.asarray(xyz, dtype=np.float64) - np.asarray(home3_xyz, dtype=np.float64)))
    if home3_quat is not None and quat is not None:
        dev_r = math.degrees(rotation_angle(quat, home3_quat))
    return {"joint_rad": float(dev_j), "pos_m": dev_p, "rot_deg": dev_r}


def classify_home3_start(dev: dict, mode: str, joint_tol_rad: float, near_tol_m: float, near_tol_deg: float):
    """``home3_exact`` (juntas a <= ``joint_tol_rad``), ``home3_near`` (modo ``near``: TCP a <= ``near_tol_m`` y
    orientación a <= ``near_tol_deg``) o None (fuera de tolerancia)."""
    if dev["joint_rad"] <= float(joint_tol_rad):
        return "home3_exact"
    if (str(mode) == "near" and dev["pos_m"] is not None and dev["rot_deg"] is not None
            and dev["pos_m"] <= float(near_tol_m) and dev["rot_deg"] <= float(near_tol_deg)):
        return "home3_near"
    return None


def home3_problem_text(dev: dict, mode: str, joint_tol_rad: float, near_tol_m: float, near_tol_deg: float) -> str:
    """Texto del rechazo de inicio por estar lejos de HOME3."""
    if str(mode) == "near" and dev["pos_m"] is not None and dev["rot_deg"] is not None:
        return ("el brazo no está cerca de HOME3 (a %.1f cm y %.1f° de HOME3; se aceptan %.1f cm y %.0f°)" % (
            100.0 * dev["pos_m"], dev["rot_deg"], 100.0 * float(near_tol_m), float(near_tol_deg)))
    return "el brazo no está en HOME3 (desviación %.3f rad > %.3f)" % (dev["joint_rad"], float(joint_tol_rad))


def is_still(samples, now: float, window_s: float, max_speed_m_s: float) -> bool:
    """¿El TCP estuvo quieto en los últimos ``window_s``? ``samples``: lista de ``(t, xyz)``. Exige muestras que cubran
    casi toda la ventana y que el desplazamiento máximo no pase de ``max_speed_m_s * window_s``."""
    pts = [(float(t), np.asarray(x, dtype=np.float64)) for t, x in samples if float(now) - float(t) <= float(window_s)]
    if len(pts) < 2 or pts[-1][0] - pts[0][0] < 0.8 * float(window_s):
        return False
    xyz = np.stack([x for _, x in pts])
    return bool(float(np.linalg.norm(np.ptp(xyz, axis=0))) <= float(max_speed_m_s) * float(window_s))
