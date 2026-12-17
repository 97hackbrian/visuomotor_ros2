#!/usr/bin/env python3
"""Sondas de factibilidad de aparición del objeto en la simulación (Isaac Sim + Lite6).

Mide, con el entorno ``GymROS2Env`` real, dónde puede aparecer ``pick_target`` sin caerse del soporte y dónde llega
la brida del brazo. Subcomandos (reanudables: agregan al CSV y saltan lo ya medido):

  map    grilla 3x3 en una caja segura del mundo -> transformación rígida 2D mundo -> link_base (world_to_link_base.json)
  edges  rayos desde un centro; bisección del radio límite entre una sonda estable y una no estable (por yaw)
  reach  alcance de la brida (aproximación y agarre) en los puntos del polígono factible y una grilla interior
  visibility / validate-poses  visibilidad del objeto desde Home, medida en la VISTA DE LA POLÍTICA (256x256 con la
         interpolación del entorno, no la imagen cruda); calibraciones anteriores al 2026-12-17 no valen
  plot   figura (PNG 300 dpi + PDF) con sondas, polígono, alcance, cobertura de v7 y alcance nominal

Las funciones puras (ajuste 2D, bisección, polígono, inclinación) no necesitan ROS: rclpy se importa al conectar.
Ejemplo (en el contenedor, con la simulación en marcha, dominio 42):
    python3 tools/sim/probe_spawn_feasibility.py map
    python3 tools/sim/probe_spawn_feasibility.py edges
    python3 tools/sim/probe_spawn_feasibility.py reach
    python3 tools/sim/probe_spawn_feasibility.py plot
"""
import argparse
import csv
import datetime
import json
import logging
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("probe_spawn")

REPO = Path(__file__).resolve().parents[2]
PROBE_COLS = ["kind", "ray", "yaw_cmd", "r", "cmd_x", "cmd_y", "cmd_z", "cmd_yaw", "meas_x", "meas_y", "meas_z",
              "qx", "qy", "qz", "qw", "tilt_deg", "disp_m", "dz_rest", "outcome", "note", "wall_s"]
REACH_COLS = ["pt_id", "src", "x", "y", "yaw", "park_x", "park_y", "grasp_z_brida", "approach_pos_err_m",
              "approach_rot_err_deg", "grasp_pos_err_m", "grasp_rot_err_deg", "reachable_approach",
              "reachable_grasp", "reachable", "wall_s"]


# --------------------------------------------------------------------------- funciones puras (sin ROS)
def fit_rigid_2d(src: np.ndarray, dst: np.ndarray) -> Dict:
    """Kabsch/Umeyama 2D sin escala: dst ~ R(theta) src + t. Devuelve ángulo, traslación y residuos."""
    src = np.asarray(src, float).reshape(-1, 2)
    dst = np.asarray(dst, float).reshape(-1, 2)
    cs, cd = src.mean(0), dst.mean(0)
    h = (src - cs).T @ (dst - cd)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, d if d != 0 else 1.0]) @ u.T
    t = cd - r @ cs
    res = np.linalg.norm((src @ r.T + t) - dst, axis=1)
    return {"theta_rad": float(math.atan2(r[1, 0], r[0, 0])), "tx": float(t[0]), "ty": float(t[1]),
            "rms_m": float(np.sqrt(np.mean(res ** 2))), "max_m": float(res.max()), "n": int(len(src)),
            "reflection": bool(d < 0)}


def apply_rigid_2d(m: Dict, pts: np.ndarray) -> np.ndarray:
    """Aplica la transformación de ``fit_rigid_2d`` (mundo -> link_base) a puntos [N,2] o [2]."""
    p = np.asarray(pts, float)
    c, s = math.cos(m["theta_rad"]), math.sin(m["theta_rad"])
    r = np.array([[c, -s], [s, c]])
    return p @ r.T + np.array([m["tx"], m["ty"]])


def bisect_boundary(is_stable: Callable[[float], bool], r_min: float, r_max: float, res: float) -> Dict:
    """Radio límite en un rayo, suponiendo lo de dentro estable y monótono.

    Primero ``r_min`` (si falla: ``inner_fail``, límite 0) y ``r_max`` (si es estable: ``censored``, límite r_max);
    luego bisección entre un estable y un no estable hasta ``res``. Devuelve el mayor radio estable medido."""
    if not is_stable(r_min):
        return {"limit": 0.0, "status": "inner_fail", "n_probes": 1}
    n = 1
    n += 1
    if is_stable(r_max):
        return {"limit": float(r_max), "status": "censored", "n_probes": n}
    lo, hi = float(r_min), float(r_max)
    while hi - lo > res:
        mid = 0.5 * (lo + hi)
        n += 1
        if is_stable(mid):
            lo = mid
        else:
            hi = mid
    return {"limit": float(lo), "status": "ok", "n_probes": n}


def feasible_polygon(limits_by_ray: Sequence[Dict[float, float]], angles: Sequence[float], center: Sequence[float],
                     margin: float) -> np.ndarray:
    """Polígono en el mundo: por dirección, el mínimo entre yaws de los radios límite menos el margen (>= 0)."""
    cx, cy = center
    pts = []
    for lim, a in zip(limits_by_ray, angles):
        r = max(0.0, min(lim.values()) - margin)
        pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    return np.array(pts)


def point_in_polygon(p: Sequence[float], poly: np.ndarray) -> bool:
    """Prueba punto-en-polígono por trazado de rayo (el borde cuenta como dentro, con tolerancia pequeña)."""
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xi:
                inside = not inside
    return inside


def interior_grid(poly: np.ndarray, step: float, min_edge_dist: float = 0.0) -> np.ndarray:
    """Puntos de una grilla regular de paso ``step`` dentro del polígono (y a >= min_edge_dist de sus vértices)."""
    lo, hi = poly.min(0), poly.max(0)
    xs = np.arange(math.ceil(lo[0] / step) * step, hi[0] + 1e-9, step)
    ys = np.arange(math.ceil(lo[1] / step) * step, hi[1] + 1e-9, step)
    out = [[x, y] for x in xs for y in ys if point_in_polygon((x, y), poly)]
    pts = np.array(out).reshape(-1, 2)
    if min_edge_dist > 0 and len(pts):
        keep = [np.min(np.linalg.norm(poly - p, axis=1)) >= min_edge_dist for p in pts]
        pts = pts[np.array(keep, bool)] if len(keep) else pts
    return pts


def quat_to_rot(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def local_up(q: Sequence[float]) -> np.ndarray:
    """Vertical del marco (z de link_base) expresada en ejes del objeto: no cambia con giros alrededor de la vertical."""
    return quat_to_rot(q).T @ np.array([0.0, 0.0, 1.0])


def tilt_deg(q_ref: Sequence[float], q_meas: Sequence[float]) -> float:
    """Ángulo entre la 'arriba' del objeto en la referencia y en la medida."""
    a, b = local_up(q_ref), local_up(q_meas)
    return float(math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0)))))


def rot_err_deg(q_a: Sequence[float], q_b: Sequence[float]) -> float:
    """Ángulo geodésico entre dos cuaterniones [x,y,z,w]."""
    a = np.asarray(q_a, float) / np.linalg.norm(q_a)
    b = np.asarray(q_b, float) / np.linalg.norm(q_b)
    return float(math.degrees(2.0 * math.acos(float(np.clip(abs(a @ b), 0.0, 1.0)))))


def classify(tf_ok: bool, dz_rest: float, tilt: float, disp: float, fall_dz: float, max_tilt: float,
             max_disp: float) -> str:
    """Resultado de una sonda según los umbrales (precedencia: tf_missing, fell, tilted, displaced)."""
    if not tf_ok:
        return "tf_missing"
    if dz_rest < -fall_dz:
        return "fell"
    if tilt > max_tilt:
        return "tilted"
    if disp > max_disp:
        return "displaced"
    return "stable"


def grid_points(box: Dict[str, Sequence[float]], n: int = 3) -> List[Tuple[float, float]]:
    """Grilla n x n de la caja {x:[min,max], y:[min,max]}."""
    xs = np.linspace(box["x"][0], box["x"][1], n)
    ys = np.linspace(box["y"][0], box["y"][1], n)
    return [(float(x), float(y)) for x in xs for y in ys]


def euler_quat_xyzw(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Mismo convenio que ``gym_ros2_env.euler_to_quat`` (sin importar rclpy)."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2),
                              math.cos(yaw / 2), math.sin(yaw / 2))
    q = np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                  cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy])
    return -q if q[3] < 0 else q


def invert_rigid_2d(m: Dict, pts: np.ndarray) -> np.ndarray:
    """Inversa de ``apply_rigid_2d`` (link_base -> mundo)."""
    c, s = math.cos(m["theta_rad"]), math.sin(m["theta_rad"])
    r = np.array([[c, -s], [s, c]])
    return (np.asarray(pts, float) - np.array([m["tx"], m["ty"]])) @ r


def calibrate_threshold(a1: np.ndarray, a2: np.ndarray, margin: float, pct: float = 99.9) -> Dict:
    """Umbral de diferencia por píxel: percentil ``pct`` de |a1-a2| (máx. entre canales) más un margen."""
    d = np.abs(a1.astype(np.float32) - a2.astype(np.float32)).max(axis=2)
    p = float(np.percentile(d, pct))
    return {"pct": pct, "p_value": p, "margin": margin, "threshold": p + margin, "max_diff": float(d.max())}


def blob_stats(mask: np.ndarray) -> Dict:
    """Área (píxeles de la máscara), bbox de la unión, centroide y fracción del perímetro de la bbox sobre el borde."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return {"area_px": 0, "bbox": None, "cx": None, "cy": None, "touches_border": False, "crop_frac": 0.0}
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    on_border = (bh if x0 == 0 else 0) + (bh if x1 == w - 1 else 0) + (bw if y0 == 0 else 0) + (bw if y1 == h - 1 else 0)
    perim = 2 * (bw + bh)
    return {"area_px": int(len(xs)), "bbox": [x0, y0, x1, y1], "cx": float(xs.mean()), "cy": float(ys.mean()),
            "touches_border": bool(on_border > 0), "crop_frac": float(min(on_border / perim, 1.0))}


def visibility_class(st: Dict, min_area: int, min_partial: int, max_crop: float = 0.5) -> str:
    """visible: área >= min_area y bbox recortada por el borde en <= max_crop; partial: mancha menor o recortada."""
    if st["area_px"] >= min_area and st["crop_frac"] <= max_crop:
        return "visible"
    if st["area_px"] >= min_partial:
        return "partial"
    return "none"


def pose_stable(dz: Optional[float], tilt: Optional[float], disp: Optional[float], max_dz: float, max_tilt: float,
                max_disp: float) -> bool:
    """Estable en la validación de poses: |dz| <= max_dz, inclinación <= max_tilt y desplazamiento xy <= max_disp."""
    if dz is None or tilt is None or disp is None:
        return False
    return abs(dz) <= max_dz and tilt <= max_tilt and disp <= max_disp


def point_in_hull(p: Sequence[float], hull: np.ndarray) -> bool:
    """Punto dentro del casco convexo (o polígono) dado por sus vértices en orden."""
    return len(hull) >= 3 and point_in_polygon(p, hull)


# --------------------------------------------------------------------------- E/S de archivos
def _key(kind: str, ray, yaw: float, r: float) -> Tuple:
    return (kind, int(ray), round(float(yaw), 4), round(float(r), 4))


def load_probe_cache(path: Path) -> Dict[Tuple, Dict]:
    cache: Dict[Tuple, Dict] = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                cache[_key(row["kind"], row["ray"], float(row["yaw_cmd"]), float(row["r"]))] = row
    return cache


def append_row(path: Path, cols: List[str], row: Dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def load_json(path: Path) -> Dict:
    with open(path) as f:
        return json.load(f)


def save_json(path: Path, data: Dict) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# --------------------------------------------------------------------------- conexión con la simulación
class Rig:
    """Nodo rclpy + GymROS2Env + utilidades de medición (se importa rclpy aquí, no al cargar el módulo)."""

    def __init__(self, args):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        sys.path.insert(0, str(REPO / "visuomotor_ros2"))
        from visuomotor_ros2.gym_ros2_env import GymROS2Env
        self.rclpy = rclpy
        rclpy.init()
        self.node = Node("probe_spawn_feasibility")
        cfg = self._env_cfg(args)
        self.env = GymROS2Env(node=self.node, config=cfg)
        self.cfg = cfg
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self._spin = threading.Thread(target=self.ex.spin, daemon=False)
        self._spin.start()
        from geometry_msgs.msg import PoseStamped
        self.PoseStamped = PoseStamped
        self.args = args
        self.raw_shape = None

    @property
    def image_source(self) -> str:
        return image_source_tag(self.env.image_size, self.env.image_resize_interpolation)

    @staticmethod
    def _env_cfg(args) -> Dict:
        cfg = {"obs_dim": 8, "act_dim": 9, "image_size": 256, "n_obs_steps": 2, "max_episode_steps": 100000,
               "step_timeout_s": 3.0, "reset_stabilize_s": args.stabilize_s, "reset_duration_s": 4.0,
               "base_frame": "link_base", "ee_frame": "gripper_base_link", "object_frame": "pick_target",
               "tcp_offset_z": 0.079, "gripper_open_pos": 0.0, "gripper_closed_pos": -0.01,
               "camera_topic": "/rgb", "joint_states_topic": "/joint_states",
               "target_frame_topic": "/target_frame_raw", "gripper_command_topic": "/position_controller/commands",
               "respawn_topic": "/respawn", "random_spawn": True, "respawn_mode": "manual",
               "home_x": 0.25, "home_y": 0.0, "home_z": 0.40, "home_roll": 3.14159, "home_pitch": 0.0,
               "home_yaw": 0.0, "spawn_seed": 0}
        p = Path(args.params)
        if p.exists():
            import yaml
            data = yaml.safe_load(open(p))
            rp = data.get("rl_train_node", {}).get("ros__parameters", {})
            for k in ("home_x", "home_y", "home_z", "home_roll", "home_pitch", "home_yaw", "tcp_offset_z",
                      "reset_duration_s", "target_frame_topic", "respawn_topic", "camera_topic",
                      "image_resize_interpolation", "state_quaternion_hemisphere", "control_period_s"):
                if k in rp:
                    cfg[k] = rp[k]
        return cfg

    def wait_ready(self, timeout: float = 120.0) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.env.latest_state is not None:
                return
            time.sleep(0.5)
        raise RuntimeError("Sin /rgb + TF de la brida tras %.0f s: ¿la simulación está lista?" % timeout)

    def lookup(self, child: str):
        try:
            t = self.env.tf_buffer.lookup_transform("link_base", child, self.rclpy.time.Time(),
                                                    timeout=self.rclpy.duration.Duration(seconds=0.2))
            tr, ro = t.transform.translation, t.transform.rotation
            return np.array([tr.x, tr.y, tr.z]), np.array([ro.x, ro.y, ro.z, ro.w])
        except Exception:
            return None

    def object_pose(self):
        return self.lookup("pick_target")

    def brida_pose(self):
        return self.lookup("gripper_base_link")

    def reset_to(self, x: float, y: float, z: float, yaw: float):
        """Ciclo completo de reset del entorno con la pose de aparición en el mundo."""
        self.env.reset(options={"spawn_pose": (x, y, z, yaw), "spawn_region": "probe"})

    def publish_pose(self, pos, quat, hold_s: float, stop_err: Optional[float] = None, min_s: float = 1.0) -> None:
        """Publica la pose de la brida en link_base a 20 Hz durante ``hold_s``."""
        msg = self.PoseStamped()
        msg.header.frame_id = "link_base"
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = [float(v) for v in pos]
        (msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z,
         msg.pose.orientation.w) = [float(v) for v in quat]
        t0 = time.time()
        while time.time() - t0 < hold_s:
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.env.pose_pub.publish(msg)
            time.sleep(0.05)
            if stop_err is not None and time.time() - t0 > min_s:
                cur = self.brida_pose()
                if cur is not None and np.linalg.norm(cur[0] - np.asarray(pos)) < stop_err:
                    break

    def go_home(self, hold_s: float = 5.0) -> None:
        c = self.cfg
        q = euler_quat_xyzw(c["home_roll"], c["home_pitch"], c["home_yaw"])
        self.publish_pose((c["home_x"], c["home_y"], c["home_z"]), q, hold_s, stop_err=0.02, min_s=1.5)

    def shutdown(self) -> None:
        try:
            self.ex.shutdown()
            self._spin.join(timeout=5.0)
            if self._spin.is_alive():
                log.warning("El hilo de spin no terminó en 5 s.")
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:
            log.exception("Error al cerrar rclpy")


# --------------------------------------------------------------------------- lógica de sondas
class Eta:
    def __init__(self, total: Optional[int] = None):
        self.t0 = time.time()
        self.n = 0
        self.total = total

    def tick(self) -> str:
        self.n += 1
        el = time.time() - self.t0
        per = el / self.n
        if self.total:
            return f"{self.n}/{self.total} | {per:.1f} s/sonda | ETA {per * max(self.total - self.n, 0) / 60:.1f} min"
        return f"{self.n} sondas | {per:.1f} s/sonda"


class Prober:
    """Lanza una sonda (reset + medición + clasificación) con caché reanudable en probes.csv."""

    def __init__(self, rig: Rig, args, out_dir: Path, ref: Optional[Dict], mapping: Optional[Dict]):
        self.rig, self.args, self.out = rig, args, out_dir
        self.csv = out_dir / "probes.csv"
        self.cache = load_probe_cache(self.csv)
        self.ref, self.mapping = ref, mapping
        self.eta = Eta()

    def probe(self, kind: str, ray: int, yaw_cmd: float, r: float, x: float, y: float) -> Dict:
        k = _key(kind, ray, yaw_cmd, r)
        if k in self.cache:
            return self.cache[k]
        a = self.args
        t0 = time.time()
        self.rig.reset_to(x, y, a.spawn_z, yaw_cmd)
        op = self.rig.object_pose()
        row = {"kind": kind, "ray": ray, "yaw_cmd": yaw_cmd, "r": r, "cmd_x": x, "cmd_y": y, "cmd_z": a.spawn_z,
               "cmd_yaw": yaw_cmd}
        note = ""
        if op is None:
            row.update(outcome="tf_missing")
        else:
            p, q = op
            row.update(meas_x=p[0], meas_y=p[1], meas_z=p[2], qx=q[0], qy=q[1], qz=q[2], qw=q[3])
            if self.ref is not None and self.mapping is not None:
                pred = apply_rigid_2d(self.mapping, np.array([x, y]))
                disp = float(np.linalg.norm(p[:2] - pred))
                dz = float(p[2] - self.ref["z_rest"])
                tl = tilt_deg(self.ref["q_ref"], q)
                row.update(tilt_deg=tl, disp_m=disp, dz_rest=dz,
                           outcome=classify(True, dz, tl, disp, a.fall_dz, a.max_tilt_deg, a.max_disp_m))
                if dz > 0.03:
                    note = "jump_up"
                elif -a.fall_dz < dz < -0.03:
                    note = "sunk"
                if tl > 5.0 and row["outcome"] == "stable":
                    note = (note + " tilt>5").strip()
            else:
                row["outcome"] = "unclassified"
        row.update(note=note, wall_s=round(time.time() - t0, 1))
        append_row(self.csv, PROBE_COLS, row)
        self.cache[k] = row
        log.info("%s ray=%s yaw=%.3f r=%.3f cmd=(%.3f,%.3f) -> %s tilt=%s disp=%s dz=%s %s | %s", kind, ray, yaw_cmd,
                 r, x, y, row["outcome"], _f(row.get("tilt_deg")), _f(row.get("disp_m")), _f(row.get("dz_rest")),
                 note, self.eta.tick())
        return row


def _f(v) -> str:
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return "-"


def default_out_dir(args) -> Path:
    return Path(args.out_dir) if args.out_dir else REPO / "experiments/rl_sim_v2/feasibility" / \
        datetime.date.today().isoformat()


def box_from_args(a) -> Dict[str, List[float]]:
    return {"x": list(a.box[0:2]), "y": list(a.box[2:4])}


def cmd_map(a) -> int:
    out = default_out_dir(a)
    out.mkdir(parents=True, exist_ok=True)
    rig = Rig(a)
    try:
        rig.wait_ready()
        box = box_from_args(a)
        pts = grid_points(box, 3)
        pr = Prober(rig, a, out, None, None)
        pr.eta.total = len(pts)
        rows = []
        for i, (x, y) in enumerate(pts):
            k = _key("map", i, 0.0, 0.0)
            if k in pr.cache:
                rows.append(pr.cache[k])
                continue
            t0 = time.time()
            rig.reset_to(x, y, a.spawn_z, 0.0)
            op = rig.object_pose()
            row = {"kind": "map", "ray": i, "yaw_cmd": 0.0, "r": 0.0, "cmd_x": x, "cmd_y": y, "cmd_z": a.spawn_z,
                   "cmd_yaw": 0.0, "outcome": "tf_missing" if op is None else "unclassified",
                   "wall_s": round(time.time() - t0, 1)}
            if op is not None:
                p, q = op
                row.update(meas_x=p[0], meas_y=p[1], meas_z=p[2], qx=q[0], qy=q[1], qz=q[2], qw=q[3])
            append_row(pr.csv, PROBE_COLS, row)
            pr.cache[k] = row
            rows.append(row)
            log.info("map %d/%d cmd=(%.3f,%.3f) meas=(%s,%s,%s) | %s", i + 1, len(pts), x, y, _f(row.get("meas_x")),
                     _f(row.get("meas_y")), _f(row.get("meas_z")), pr.eta.tick())
        good = [r for r in rows if r["outcome"] != "tf_missing"]
        if len(good) < 3:
            log.error("Menos de 3 puntos medidos: no se puede ajustar el mapeo.")
            return 2
        w = np.array([[float(r["cmd_x"]), float(r["cmd_y"])] for r in good])
        m = np.array([[float(r["meas_x"]), float(r["meas_y"])] for r in good])
        fit = fit_rigid_2d(w, m)
        zs = np.array([float(r["meas_z"]) for r in good])
        centre = good[len(good) // 2]
        fit.update(z_rest=float(np.median(zs)), z_rest_min=float(zs.min()), z_rest_max=float(zs.max()),
                   q_ref=[float(centre[k]) for k in ("qx", "qy", "qz", "qw")], theta_deg=math.degrees(fit["theta_rad"]),
                   box=box, spawn_z=a.spawn_z, box_center=[float(np.mean(box["x"])), float(np.mean(box["y"]))],
                   mapping="link_base = R(theta) * world_xy + [tx, ty]")
        # Inclinación en reposo de cada punto de la grilla respecto de la referencia (control de calidad)
        fit["tilt_deg_at_grid"] = [round(tilt_deg(fit["q_ref"], [float(r[k]) for k in ("qx", "qy", "qz", "qw")]), 3)
                                   for r in good]
        save_json(out / "world_to_link_base.json", fit)
        log.info("Mapeo: theta=%.3f deg t=(%.4f,%.4f) rms=%.4f m max=%.4f m z_rest=%.4f", fit["theta_deg"], fit["tx"],
                 fit["ty"], fit["rms_m"], fit["max_m"], fit["z_rest"])
        return 0
    finally:
        rig.shutdown()


def _load_map(out: Path) -> Dict:
    p = out / "world_to_link_base.json"
    if not p.exists():
        raise SystemExit(f"Falta {p}: corre primero el subcomando 'map'.")
    return load_json(p)


def cmd_edges(a) -> int:
    out = default_out_dir(a)
    mp = _load_map(out)
    rig = Rig(a)
    try:
        rig.wait_ready()
        center = list(a.center) if a.center else list(mp["box_center"])
        yaws = list(a.yaws)
        ang = [2 * math.pi * k / a.n_dirs for k in range(a.n_dirs)]
        n_max = a.n_dirs * len(yaws) * (2 + math.ceil(math.log2(max(a.r_max - a.r_min, a.res) / a.res)))
        pr = Prober(rig, a, out, {"z_rest": mp["z_rest"], "q_ref": mp["q_ref"]}, mp)
        pr.eta.total = n_max
        log.info("edges: %d rayos x %d yaws; <= %d sondas (~%d min a 10 s/sonda; se afina con las primeras).",
                 a.n_dirs, len(yaws), n_max, n_max * 10 // 60)
        res_rays = []
        for k, th in enumerate(ang):
            lim = {}
            info = {}
            for yw in yaws:
                def stable(r, k=k, th=th, yw=yw):
                    x, y = center[0] + r * math.cos(th), center[1] + r * math.sin(th)
                    return pr.probe("edge", k, yw, r, x, y)["outcome"] == "stable"
                b = bisect_boundary(stable, a.r_min, a.r_max, a.res)
                lim[yw] = b["limit"]
                info[str(yw)] = b
                log.info("rayo %d (%.1f deg) yaw=%.3f: límite %.3f m [%s]", k, math.degrees(th), yw, b["limit"],
                         b["status"])
            res_rays.append({"ray": k, "angle_rad": th, "limits": {str(y): l for y, l in lim.items()},
                             "detail": info})
        poly_w = feasible_polygon([{float(y): l for y, l in r["limits"].items()} for r in res_rays], ang, center,
                                  a.margin)
        poly_l = apply_rigid_2d(mp, poly_w)
        data = {"center_world": center, "n_dirs": a.n_dirs, "yaws": yaws, "margin_m": a.margin, "res_m": a.res,
                "r_max_m": a.r_max, "rays": res_rays, "polygon_world": poly_w.tolist(),
                "polygon_link_base": poly_l.tolist(), "z_rest": mp["z_rest"]}
        save_json(out / "edges.json", data)
        log.info("Polígono factible (mundo): %s", np.round(poly_w, 3).tolist())
        log.info("Polígono factible (link_base): %s", np.round(poly_l, 3).tolist())
        cmd_plot(a)
        return 0
    finally:
        rig.shutdown()


def cmd_reach(a) -> int:
    out = default_out_dir(a)
    mp = _load_map(out)
    ed = out / "edges.json"
    pts: List[Tuple[str, float, float]] = []
    if a.points:
        for s in a.points:
            x, y = [float(v) for v in s.split(",")]
            pts.append(("arg", x, y))
    else:
        if not ed.exists():
            raise SystemExit(f"Falta {ed}: corre 'edges' o pasa --points x,y ...")
        poly = np.array(load_json(ed)["polygon_link_base"])
        pts += [("vertex", float(x), float(y)) for x, y in poly]
        pts += [("grid", float(x), float(y)) for x, y in interior_grid(poly, a.grid_step)]
    # vértices coincidentes (radio 0) no aportan información nueva
    uniq, seen = [], set()
    for s, x, y in pts:
        kk = (round(x, 3), round(y, 3))
        if kk not in seen:
            seen.add(kk)
            uniq.append((s, x, y))
    skipped = [(s, x, y) for s, x, y in uniq if math.hypot(x, y) < a.min_radius]
    pts = [(s, x, y) for s, x, y in uniq if math.hypot(x, y) >= a.min_radius]
    if skipped:
        log.info("reach: %d puntos a < %.2f m del origen de link_base se omiten (dentro de la base del brazo): %s",
                 len(skipped), a.min_radius, [(round(x, 3), round(y, 3)) for _, x, y in skipped])
    done = {}
    csvp = out / "reach.csv"
    if csvp.exists():
        with open(csvp, newline="") as f:
            for r in csv.DictReader(f):
                done[(round(float(r["x"]), 3), round(float(r["y"]), 3), round(float(r["yaw"]), 4))] = r
    rig = Rig(a)
    try:
        rig.wait_ready()
        grid_world = [np.array(p) for p in grid_points({"x": mp["box"]["x"], "y": mp["box"]["y"]}, 3)]
        eta = Eta(len(pts) * len(a.yaws))
        eta.n = 0
        total_t0 = time.time()
        parked = None
        tcp_off = rig.cfg["tcp_offset_z"]
        for pid, (src, x, y) in enumerate(pts):
            # Parque: el punto de la grilla del mundo más lejano al punto (medido en link_base)
            lb_grid = apply_rigid_2d(mp, np.array(grid_world))
            far = int(np.argmax(np.linalg.norm(lb_grid - np.array([x, y]), axis=1)))
            park_w = grid_world[far]
            for yw in a.yaws:
                kk = (round(x, 3), round(y, 3), round(yw, 4))
                if kk in done:
                    eta.n += 1
                    continue
                t0 = time.time()
                if parked is None or np.linalg.norm(parked - park_w) > 1e-6:
                    rig.reset_to(float(park_w[0]), float(park_w[1]), a.spawn_z, 0.0)
                    parked = park_w
                else:
                    rig.go_home(a.hold_s)
                zb = mp["z_rest"] + a.dz + tcp_off
                q = euler_quat_xyzw(rig.cfg["home_roll"], rig.cfg["home_pitch"], yw)
                res = {}
                for name, zadd in (("approach", a.approach_dz), ("grasp", 0.0)):
                    tgt = np.array([x, y, zb + zadd])
                    rig.publish_pose(tgt, q, a.max_hold_s, stop_err=a.settle_frac * a.tol_pos)
                    cur = rig.brida_pose()
                    if cur is None:
                        res[name] = (float("nan"), float("nan"))
                    else:
                        res[name] = (float(np.linalg.norm(cur[0] - tgt)), rot_err_deg(q, cur[1]))
                rig.go_home(a.hold_s)
                ra = res["approach"][0] <= a.tol_pos and res["approach"][1] <= a.tol_rot_deg
                rg = res["grasp"][0] <= a.tol_pos and res["grasp"][1] <= a.tol_rot_deg
                row = {"pt_id": pid, "src": src, "x": x, "y": y, "yaw": yw, "park_x": park_w[0], "park_y": park_w[1],
                       "grasp_z_brida": zb, "approach_pos_err_m": res["approach"][0],
                       "approach_rot_err_deg": res["approach"][1], "grasp_pos_err_m": res["grasp"][0],
                       "grasp_rot_err_deg": res["grasp"][1], "reachable_approach": ra, "reachable_grasp": rg,
                       "reachable": ra and rg, "wall_s": round(time.time() - t0, 1)}
                append_row(csvp, REACH_COLS, row)
                log.info("reach pt%d %s (%.3f,%.3f) yaw=%.3f: aprox %.4f m/%.1f deg, agarre %.4f m/%.1f deg -> %s | %s",
                         pid, src, x, y, yw, res["approach"][0], res["approach"][1], res["grasp"][0], res["grasp"][1],
                         "REACHABLE" if ra and rg else "no", eta.tick())
        log.info("reach terminado en %.1f min", (time.time() - total_t0) / 60)
        cmd_plot(a)
        return 0
    finally:
        rig.shutdown()


VIS_COLS = ["pt_id", "src", "x", "y", "yaw", "world_x", "world_y", "area_px", "bbox_x0", "bbox_y0", "bbox_x1",
            "bbox_y1", "cx", "cy", "touches_border", "crop_frac", "visibility", "visible", "partially_visible",
            "in_v7_hull", "obj_dz", "wall_s", "image_source"]


def policy_view_u8(format_image: Callable[[np.ndarray], np.ndarray], img: np.ndarray) -> np.ndarray:
    """Vista de la política de un cuadro crudo: ``GymROS2Env._format_image`` devuelve float32 [3, S, S] en [0, 1]
    (RGB, mismo orden de canales que la entrada); se pasa a uint8 HxWx3 RGB."""
    t = np.asarray(format_image(img))
    if t.ndim != 3 or t.shape[0] != 3:
        raise ValueError(f"_format_image devolvió forma {t.shape}, se esperaba [3, S, S]")
    return np.clip(np.rint(t * 255.0), 0, 255).astype(np.uint8).transpose(1, 2, 0)


def image_source_tag(size: int, interp: str) -> str:
    """Identifica la imagen con que se mide la visibilidad (vista de la política)."""
    return f"policy_view_{int(size)}_{str(interp).lower()}"


def check_calib_source(calib: Dict, current: str, path) -> None:
    """Rechaza una calibración sin ``image_source`` o hecha con otra imagen: nunca se reutiliza en silencio."""
    got = calib.get("image_source")
    if got != current:
        raise RuntimeError(
            f"{path}: la calibración de visibilidad tiene image_source={got!r} y la actual es {current!r} "
            "(las calibraciones anteriores al 2026-12-17, con la cámara 256 cruda, no valen). "
            "Use --recalibrate o un --out-dir nuevo.")


def check_csv_header(path: Path, cols: List[str]) -> None:
    """Un CSV reanudable debe tener exactamente el encabezado actual (con ``image_source``); no se mezclan formatos."""
    if not Path(path).exists():
        return
    with open(path, newline="") as f:
        head = next(csv.reader(f), [])
    if head != list(cols):
        raise RuntimeError(f"{path}: encabezado de un formato anterior (falta 'image_source' u otras columnas); "
                           "use un CSV nuevo (otro --out-csv / --out-dir) para no mezclar formatos.")


def capture_median(rig: "Rig", n: int, timeout: float = 8.0) -> np.ndarray:
    """Mediana de ``n`` cuadros /rgb distintos en la vista de la política (uint8 RGB 256x256, interpolación del
    entorno). Guarda en ``rig.raw_shape`` la forma cruda del primer cuadro."""
    frames, last, t0 = [], None, time.time()
    while len(frames) < n and time.time() - t0 < timeout:
        img = rig.env.latest_cv_img
        if img is not None and img is not last:
            if getattr(rig, "raw_shape", None) is None:
                rig.raw_shape = tuple(img.shape)
            frames.append(policy_view_u8(rig.env._format_image, img))
            last = img
        time.sleep(0.02)
    if len(frames) < n:
        raise RuntimeError(f"Solo {len(frames)}/{n} cuadros de /rgb en {timeout:.0f} s")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def _imwrite_rgb(path: Path, img: np.ndarray) -> None:
    import cv2
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _imread_rgb(path: Path) -> np.ndarray:
    import cv2
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def visibility_mask(img: np.ndarray, ref: np.ndarray, thr: float, open_k: int) -> np.ndarray:
    import cv2
    d = np.abs(img.astype(np.float32) - ref.astype(np.float32)).max(axis=2)
    m = (d > thr).astype(np.uint8)
    if open_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    return m.astype(bool)


def visibility_points(a, out: Path) -> List[Tuple[str, float, float]]:
    """Grilla de ``a.grid`` m sobre el polígono factible y el casco de v7, más los vértices del casco (link_base)."""
    pts = []
    poly = np.array(load_json(out / "edges.json")["polygon_link_base"])
    pts += [("polygon", float(x), float(y)) for x, y in interior_grid(poly, a.grid)]
    cj = Path(a.coverage_json)
    cj = cj if cj.is_absolute() else REPO / cj
    hull = np.array(load_json(cj)["hull_xy_link_base"]) if cj.exists() else np.zeros((0, 2))
    if len(hull) >= 3:
        pts += [("v7_hull", float(x), float(y)) for x, y in interior_grid(hull, a.grid)]
        pts += [("v7_vertex", float(x), float(y)) for x, y in hull]
    uniq, seen = [], set()
    for src, x, y in pts:
        k = (round(x, 3), round(y, 3))
        if k not in seen:
            seen.add(k)
            uniq.append((src, x, y))
    return uniq


def visibility_plots(a, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    import cv2
    vp = out / "visibility.csv"
    if not vp.exists():
        log.warning("Sin visibility.csv")
        return
    with open(vp, newline="") as f:
        rows = list(csv.DictReader(f))
    calib = load_json(out / "visibility_calib.json")
    cj = Path(a.coverage_json)
    cj = cj if cj.is_absolute() else REPO / cj
    cov = load_json(cj) if cj.exists() else {}
    hull = np.array(cov.get("hull_xy_link_base", []))
    poly = np.array(load_json(out / "edges.json")["polygon_link_base"]) if (out / "edges.json").exists() else None
    yaws = sorted({round(float(r["yaw"]), 4) for r in rows})
    fig, axs = plt.subplots(1, len(yaws), figsize=(7.5 * len(yaws), 7.5), squeeze=False)
    col = {"visible": "tab:green", "partial": "gold", "none": "tab:red"}
    for ax, yw in zip(axs[0], yaws):
        sub = [r for r in rows if round(float(r["yaw"]), 4) == yw]
        for k, c in col.items():
            xy = np.array([[float(r["x"]), float(r["y"])] for r in sub if r["visibility"] == k]).reshape(-1, 2)
            if len(xy):
                ax.scatter(xy[:, 0], xy[:, 1], s=26, c=c, edgecolors="k", linewidths=0.3,
                           label={"visible": "Visible", "partial": "Partially visible", "none": "Not visible"}[k]
                           + f" (n={len(xy)})")
        if poly is not None:
            pc = np.vstack([poly, poly[:1]])
            ax.plot(pc[:, 0], pc[:, 1], "b-", lw=1.5, label="Feasible polygon")
        if len(hull) >= 3:
            hc = np.vstack([hull, hull[:1]])
            ax.plot(hc[:, 0], hc[:, 1], "--", color="tab:blue", lw=1.2,
                    label=f"Coverage hull: {cov.get('source_dataset', 'v7')}")
        ax.add_patch(Circle((0, 0), a.nominal_reach, fill=False, ls=":", color="k", label="Nominal reach"))
        ax.plot(0, 0, "k+", ms=10)
        ax.set_aspect("equal")
        ax.set_xlabel("x in link_base [m]")
        ax.set_ylabel("y in link_base [m]")
        ax.set_title(f"Tool visibility from Home (first observation), yaw={yw} rad\n"
                     f"thr={calib['threshold']:.1f}, min area {a.min_area_px} px")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "visibility_map.png", dpi=300)
    fig.savefig(out / "visibility_map.pdf")
    plt.close(fig)
    # Lámina de ejemplos: a.n_examples recortes repartidos entre clases (mediana de la pose + contorno de la máscara)
    ref = _imread_rgb(out / "visibility_frames" / "ref.png")
    rng = np.random.default_rng(0)
    per = max(1, a.n_examples // 3)
    chosen = []
    for k in ("visible", "partial", "none"):
        pool = [r for r in rows if r["visibility"] == k]
        if pool:
            order = sorted(pool, key=lambda r: float(r["area_px"]))
            idx = np.unique(np.linspace(0, len(order) - 1, min(per, len(order))).round().astype(int))
            chosen += [order[i] for i in idx]
    chosen = chosen[:a.n_examples]
    ncol = 4
    nrow = max(1, math.ceil(len(chosen) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.4 * nrow), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, r in zip(axs.ravel(), chosen):
        fp = out / "visibility_frames" / f"pt{int(r['pt_id']):04d}_y{round(float(r['yaw']), 2)}.png"
        if not fp.exists():
            continue
        img = _imread_rgb(fp)
        m = visibility_mask(img, ref, calib["threshold"], a.open_k).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        vis = img.copy()
        cv2.drawContours(vis, cnts, -1, (255, 0, 0), 1)
        ax.imshow(vis)
        ax.set_title(f"({float(r['x']):.2f}, {float(r['y']):.2f}) yaw {float(r['yaw']):.2f}\n{r['visibility']}, "
                     f"{r['area_px']} px", fontsize=8)
    fig.suptitle("Median first-observation frames with detected blob (red contour)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "visibility_examples.png", dpi=300)
    fig.savefig(out / "visibility_examples.pdf")
    plt.close(fig)
    # Resumen por región
    summ = {"threshold": calib["threshold"], "min_area_px": a.min_area_px, "n_rows": len(rows)}
    for yw in yaws + ["all"]:
        sub = [r for r in rows if yw == "all" or round(float(r["yaw"]), 4) == yw]
        d = {}
        for reg, f in (("in_v7_hull", lambda r: r["in_v7_hull"] == "True"),
                       ("outside_v7_hull", lambda r: r["in_v7_hull"] != "True")):
            ss = [r for r in sub if f(r)]
            d[reg] = {"n": len(ss), **{k: sum(1 for r in ss if r["visibility"] == k) for k in ("visible", "partial", "none")}}
        summ[str(yw)] = d
    save_json(out / "visibility_summary.json", summ)
    log.info("Resumen visibilidad: %s", json.dumps(summ))
    log.info("Figuras: %s, %s", out / "visibility_map.png", out / "visibility_examples.png")


def ensure_calibration(rig: "Rig", a, out: Path, place) -> Tuple[Dict, np.ndarray]:
    """Referencia sin objeto visible y umbral de ruido; reutiliza visibility_calib.json si existe (y --recalibrate no)."""
    fr = out / "visibility_frames"
    fr.mkdir(parents=True, exist_ok=True)
    cpath = out / "visibility_calib.json"
    if cpath.exists() and (fr / "ref.png").exists() and not a.recalibrate:
        calib = load_json(cpath)
        check_calib_source(calib, rig.image_source, cpath)
        ref = _imread_rgb(fr / "ref.png")
        log.info("Calibración existente: umbral %.2f", calib["threshold"])
    else:
        refs = [tuple(float(v) for v in s.split(",")) for s in a.ref_points]
        cand, dzs = [], []
        for k, rp in enumerate(refs):
            _, dzk = place(rp, 0.0, k == 0)
            cand.append(capture_median(rig, a.n_frames))
            dzs.append(dzk)
            log.info("candidato de referencia %d %s: dz objeto=%s", k, rp, _f(dzk))
        # El par de estaciones con menor diferencia mutua es el que no muestra el objeto (si se viera en una,
        # sus imágenes diferirían); sus diferencias dan además la comparación con el ruido.
        best, pairs = None, []
        for u in range(len(refs)):
            for v in range(u + 1, len(refs)):
                dd = np.abs(cand[u].astype(np.float32) - cand[v].astype(np.float32)).max(axis=2)
                pairs.append({"i": u, "j": v, "p999": float(np.percentile(dd, 99.9)), "max": float(dd.max())})
                if best is None or pairs[-1]["p999"] < pairs[best]["p999"]:
                    best = len(pairs) - 1
        bi, bj = pairs[best]["i"], pairs[best]["j"]
        _, dz_again = place(refs[bi], 0.0, True)  # reset completo: incluye la repetibilidad de Home
        Ai2 = capture_median(rig, a.n_frames)
        cal = calibrate_threshold(cand[bi], Ai2, a.thr_margin)
        ref = ((cand[bi].astype(np.float32) + Ai2.astype(np.float32)) / 2).round().astype(np.uint8)
        dJ = np.abs(cand[bj].astype(np.float32) - ref.astype(np.float32)).max(axis=2)
        calib = dict(cal, ref_points_lb=[list(r) for r in refs], ref_obj_dz=dzs, chosen_pair=[bi, bj],
                     pair_diffs=pairs, other_station_p999=float(np.percentile(dJ, 99.9)),
                     other_station_max=float(dJ.max()), other_station_frac_over_thr=float((dJ > cal["threshold"]).mean()),
                     n_frames=a.n_frames, image_shape=list(ref.shape), image_source=rig.image_source,
                     raw_image_wh=(None if rig.raw_shape is None else [int(rig.raw_shape[1]), int(rig.raw_shape[0])]))
        save_json(cpath, calib)
        _imwrite_rgb(fr / "ref.png", ref)
        for k, im in enumerate(cand):
            _imwrite_rgb(fr / f"refcand{k}.png", im)
        _imwrite_rgb(fr / "refrepeat.png", Ai2)
        log.info("Referencia: estaciones %s y %s; umbral calibrado: p%.1f de |ref-repetición| = %.2f (+%.1f) -> %.2f; "
                 "otra estación vs ref: p99.9 %.2f, máx %.1f, fracción sobre umbral %.2e; pares=%s", refs[bi],
                 refs[bj], cal["pct"], cal["p_value"], a.thr_margin, cal["threshold"], calib["other_station_p999"],
                 calib["other_station_max"], calib["other_station_frac_over_thr"],
                 [(q["i"], q["j"], round(q["p999"], 1)) for q in pairs])
        if calib["other_station_frac_over_thr"] > 1e-3:
            log.warning("Las dos estaciones de referencia difieren más que el ruido: el objeto podría verse.")
    return calib, ref


def cmd_visibility(a) -> int:
    out = default_out_dir(a)
    mp = _load_map(out)
    fr = out / "visibility_frames"
    fr.mkdir(parents=True, exist_ok=True)
    if a.plot_only:
        visibility_plots(a, out)
        return 0
    pts = visibility_points(a, out)
    cj = Path(a.coverage_json)
    cj = cj if cj.is_absolute() else REPO / cj
    hull = np.array(load_json(cj)["hull_xy_link_base"]) if cj.exists() else np.zeros((0, 2))
    vp = out / "visibility.csv"
    check_csv_header(vp, VIS_COLS)
    done = set()
    if vp.exists():
        with open(vp, newline="") as f:
            done = {(round(float(r["x"]), 3), round(float(r["y"]), 3), round(float(r["yaw"]), 4)) for r in csv.DictReader(f)}
    rig = Rig(a)
    try:
        rig.wait_ready()
        z_rest = mp["z_rest"]

        def place(lb_xy, yaw, full_reset):
            w = invert_rigid_2d(mp, np.array(lb_xy))
            if full_reset:
                rig.reset_to(float(w[0]), float(w[1]), a.spawn_z, yaw)
            else:
                rig.env._send_respawn_twist(float(w[0]), float(w[1]), a.spawn_z, float(yaw))
                time.sleep(a.settle_s)
            op = rig.object_pose()
            return w, (None if op is None else float(op[0][2] - z_rest))

        calib, ref = ensure_calibration(rig, a, out, place)
        todo = [(i, s, x, y, yw) for i, (s, x, y) in enumerate(pts) for yw in a.yaws
                if (round(x, 3), round(y, 3), round(float(yw), 4)) not in done]
        log.info("visibility: %d puntos x %d yaws = %d poses (%d pendientes); ~%.0f s/pose estimado "
                 "(se afina con las primeras)", len(pts), len(a.yaws), len(pts) * len(a.yaws), len(todo),
                 a.settle_s + 2.0)
        eta = Eta(len(todo))
        for n, (i, src, x, y, yw) in enumerate(todo):
            t0 = time.time()
            w, dz = place((x, y), yw, n % a.reset_every == 0)
            img = capture_median(rig, a.n_frames)
            m = visibility_mask(img, ref, calib["threshold"], a.open_k)
            st = blob_stats(m)
            cls = visibility_class(st, a.min_area_px, a.min_partial_px)
            bb = st["bbox"] or [None] * 4
            row = {"pt_id": i, "src": src, "x": x, "y": y, "yaw": yw, "world_x": w[0], "world_y": w[1],
                   "area_px": st["area_px"], "bbox_x0": bb[0], "bbox_y0": bb[1], "bbox_x1": bb[2], "bbox_y1": bb[3],
                   "cx": st["cx"], "cy": st["cy"], "touches_border": st["touches_border"],
                   "crop_frac": st["crop_frac"], "visibility": cls, "visible": cls == "visible",
                   "partially_visible": cls == "partial", "in_v7_hull": point_in_hull((x, y), hull),
                   "obj_dz": dz, "wall_s": round(time.time() - t0, 1), "image_source": rig.image_source}
            _imwrite_rgb(fr / f"pt{i:04d}_y{round(float(yw), 2)}.png", img)
            append_row(vp, VIS_COLS, row)
            if dz is None or abs(dz) > 0.05:
                log.warning("pt%d (%.3f,%.3f) yaw %.2f: objeto no está en reposo (dz=%s)", i, x, y, yw, _f(dz))
            log.info("vis pt%d %s (%.3f,%.3f) yaw=%.2f: %s area=%d crop=%.2f | %s", i, src, x, y, yw, cls,
                     st["area_px"], st["crop_frac"], eta.tick())
        visibility_plots(a, out)
        return 0
    finally:
        rig.shutdown()


VAL_COLS = ["pose_id", "tier", "split", "stable", "visible", "partially_visible", "dz", "tilt_deg", "disp_m",
            "area_px", "crop_frac", "x_meas_lb", "y_meas_lb", "wall_s", "image_source"]


def cmd_validate_poses(a) -> int:
    """Valida poses candidatas de evaluación: estabilidad del objeto y visibilidad desde Home (misma calibración)."""
    out = default_out_dir(a)
    mp = _load_map(out)
    poses = load_json(Path(a.poses))["poses"]
    outcsv = Path(a.out_csv)
    outcsv.parent.mkdir(parents=True, exist_ok=True)
    check_csv_header(outcsv, VAL_COLS)
    done = set()
    if outcsv.exists():
        with open(outcsv, newline="") as f:
            done = {str(r["pose_id"]) for r in csv.DictReader(f)}
    todo = [p for p in poses if str(p["pose_id"]) not in done]
    log.info("validate-poses: %d poses (%d pendientes); ~%.0f s/pose estimado", len(poses), len(todo),
             a.settle_s + 2.0)
    if not todo:
        return 0
    rig = Rig(a)
    try:
        rig.wait_ready()
        z_rest = mp["z_rest"]

        def place(lb_xy, yaw, full_reset):  # para la calibración (misma firma que en 'visibility')
            w = invert_rigid_2d(mp, np.array(lb_xy))
            if full_reset:
                rig.reset_to(float(w[0]), float(w[1]), a.spawn_z, yaw)
            else:
                rig.env._send_respawn_twist(float(w[0]), float(w[1]), a.spawn_z, float(yaw))
                time.sleep(a.settle_s)
            op = rig.object_pose()
            return w, (None if op is None else float(op[0][2] - z_rest))

        calib, ref = ensure_calibration(rig, a, out, place)
        eta = Eta(len(todo))
        for n, p in enumerate(todo):
            t0 = time.time()
            xw, yw_, zw, yaw = float(p["x_w"]), float(p["y_w"]), float(p["z_w"]), float(p["yaw"])
            if n % a.reset_every == 0:
                rig.reset_to(xw, yw_, zw, yaw)
            else:
                rig.env._send_respawn_twist(xw, yw_, zw, yaw)
                time.sleep(a.settle_s)
            op = rig.object_pose()
            row = {"pose_id": p["pose_id"], "tier": p.get("tier", ""), "split": p.get("split", "")}
            dz = tl = disp = None
            if op is not None:
                pos, q = op
                dz = float(pos[2] - z_rest)
                tl = tilt_deg(mp["q_ref"], q)
                disp = float(np.linalg.norm(pos[:2] - np.array([float(p["x_lb"]), float(p["y_lb"])])))
                row.update(x_meas_lb=pos[0], y_meas_lb=pos[1])
            img = capture_median(rig, a.n_frames)
            st = blob_stats(visibility_mask(img, ref, calib["threshold"], a.open_k))
            cls = visibility_class(st, a.min_area_px, a.min_partial_px)
            row.update(stable=pose_stable(dz, tl, disp, a.max_dz, a.max_tilt_deg, a.max_disp_m), visible=cls == "visible",
                       partially_visible=cls == "partial", dz=dz, tilt_deg=tl, disp_m=disp, area_px=st["area_px"],
                       crop_frac=st["crop_frac"], wall_s=round(time.time() - t0, 1), image_source=rig.image_source)
            append_row(outcsv, VAL_COLS, row)
            log.info("pose %s: stable=%s visible=%s dz=%s tilt=%s disp=%s area=%d | %s", p["pose_id"], row["stable"],
                     row["visible"], _f(dz), _f(tl), _f(disp), st["area_px"], eta.tick())
        return 0
    finally:
        rig.shutdown()


def cmd_plot(a) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    out = default_out_dir(a)
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = {"stable": "tab:green", "fell": "tab:red", "tilted": "tab:orange", "displaced": "tab:purple",
              "tf_missing": "gray", "unclassified": "gray"}
    pc = out / "probes.csv"
    if pc.exists():
        with open(pc, newline="") as f:
            rows = list(csv.DictReader(f))
        for oc, col in colors.items():
            xs = [float(r["meas_x"]) for r in rows if r["outcome"] == oc and r.get("meas_x")]
            ys = [float(r["meas_y"]) for r in rows if r["outcome"] == oc and r.get("meas_x")]
            if xs:
                ax.scatter(xs, ys, s=14, c=col, alpha=0.7, label=f"probe: {oc} (n={len(xs)})")
    ep = out / "edges.json"
    if ep.exists():
        poly = np.array(load_json(ep)["polygon_link_base"])
        pc2 = np.vstack([poly, poly[:1]])
        ax.plot(pc2[:, 0], pc2[:, 1], "b-", lw=1.8, label="Feasible polygon (link_base)")
    rp = out / "reach.csv"
    if rp.exists():
        with open(rp, newline="") as f:
            rr = list(csv.DictReader(f))
        by = {}
        for r in rr:
            k = (round(float(r["x"]), 3), round(float(r["y"]), 3))
            by.setdefault(k, []).append(r["reachable"] in ("True", "true", "1"))
        ok = [k for k, v in by.items() if all(v)]
        part = [k for k, v in by.items() if any(v) and not all(v)]
        bad = [k for k, v in by.items() if not any(v)]
        for pts_, mk, col, lb in ((ok, "o", "tab:cyan", "Reachable (all yaws)"),
                                  (part, "s", "gold", "Reachable (some yaws)"),
                                  (bad, "x", "black", "Not reachable")):
            if pts_:
                arr = np.array(pts_)
                ax.scatter(arr[:, 0], arr[:, 1], marker=mk, s=45, c=col, edgecolors="k" if mk != "x" else None,
                           label=f"{lb} (n={len(pts_)})", zorder=5)
    cj = Path(a.coverage_json)
    cj = cj if cj.is_absolute() else REPO / cj
    if cj.exists():
        cv = load_json(cj)
        h = np.array(cv.get("hull_xy_link_base", []))
        if len(h) >= 3:
            hc = np.vstack([h, h[:1]])
            ax.fill(hc[:, 0], hc[:, 1], color="tab:blue", alpha=0.12)
            ax.plot(hc[:, 0], hc[:, 1], "--", color="tab:blue", lw=1.2,
                    label=f"Coverage hull: {cv.get('source_dataset', 'v7')}")
    ax.add_patch(Circle((0, 0), a.nominal_reach, fill=False, ls=":", color="k", label=f"Nominal reach {a.nominal_reach} m"))
    ax.plot(0, 0, "k+", ms=10)
    ax.set_aspect("equal")
    ax.set_xlabel("x in link_base [m]")
    ax.set_ylabel("y in link_base [m]")
    ax.set_title("Object spawn feasibility and arm reach (link_base plane)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "feasibility.png", dpi=300)
    fig.savefig(out / "feasibility.pdf")
    plt.close(fig)
    log.info("Figura: %s", out / "feasibility.png")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["map", "edges", "reach", "plot", "visibility", "validate-poses"])
    ap.add_argument("--out-dir", default="", help="Por defecto experiments/rl_sim_v2/feasibility/<fecha>/")
    ap.add_argument("--params", default=str(REPO / "visuomotor_ros2/config/rl_training_params.yaml"))
    ap.add_argument("--stabilize-s", type=float, default=4.0, help="reset_stabilize_s del entorno")
    ap.add_argument("--spawn-z", type=float, default=0.44, help="z de aparición en el mundo (cae al soporte)")
    ap.add_argument("--box", type=float, nargs=4, default=[-0.42, -0.38, -0.95, -0.70],
                    metavar=("XMIN", "XMAX", "YMIN", "YMAX"), help="caja segura del mundo")
    ap.add_argument("--fall-dz", type=float, default=0.10)
    ap.add_argument("--max-tilt-deg", type=float, default=None, help="por defecto 25 (edges) o 5 (validate-poses)")
    ap.add_argument("--max-disp-m", type=float, default=None, help="por defecto 0.03 (edges) o 0.01 (validate-poses)")
    ap.add_argument("--center", type=float, nargs=2, default=None, help="centro de los rayos (mundo)")
    ap.add_argument("--n-dirs", type=int, default=16)
    ap.add_argument("--yaws", type=float, nargs="+", default=[0.0, 1.5708])
    ap.add_argument("--res", type=float, default=0.01)
    ap.add_argument("--r-min", type=float, default=0.02, help="primer radio de cada rayo (debe ser estable)")
    ap.add_argument("--r-max", type=float, default=0.45)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--points", nargs="*", default=None, help="puntos x,y en link_base para 'reach'")
    ap.add_argument("--grid-step", type=float, default=0.05)
    ap.add_argument("--min-radius", type=float, default=0.12,
                    help="radio mínimo al origen de link_base para sondear alcance (puntos más cerca se omiten)")
    ap.add_argument("--hold-s", type=float, default=6.0, help="espera al volver a Home entre puntos")
    ap.add_argument("--max-hold-s", type=float, default=25.0,
                    help="máximo publicando cada pose objetivo; el controlador converge despacio (~12 s) y se corta antes "
                         "si el error de posición baja de settle_frac*tol_pos")
    ap.add_argument("--settle-frac", type=float, default=0.4)
    ap.add_argument("--dz", type=float, default=0.03, help="TCP sobre la z de reposo del objeto")
    ap.add_argument("--approach-dz", type=float, default=0.15)
    ap.add_argument("--tol-pos", type=float, default=0.01)
    ap.add_argument("--tol-rot-deg", type=float, default=5.0)
    ap.add_argument("--coverage-json", default="experiments/rl_sim_v2/v7_coverage/coverage.json")
    ap.add_argument("--grid", type=float, default=0.03, help="paso de la grilla de 'visibility' (m)")
    ap.add_argument("--n-frames", type=int, default=5, help="cuadros por pose (mediana)")
    ap.add_argument("--min-area-px", type=int, default=40)
    ap.add_argument("--min-partial-px", type=int, default=10)
    ap.add_argument("--thr-margin", type=float, default=3.0, help="margen sobre el p99,9 del ruido (niveles de gris)")
    ap.add_argument("--open-k", type=int, default=3, help="lado del núcleo de apertura morfológica")
    ap.add_argument("--settle-s", type=float, default=3.0, help="espera tras el pulso de respawn en 'visibility'")
    ap.add_argument("--reset-every", type=int, default=50, help="reset completo del entorno cada N poses")
    ap.add_argument("--ref-points", nargs="+",
                    default=["-0.21,0.017", "-0.006,-0.227", "-0.083,-0.303", "-0.30,-0.40", "-0.40,0.0"],
                    help="estaciones candidatas (link_base) para la referencia sin objeto visible; se usa el par "
                         "de menor diferencia mutua")
    ap.add_argument("--n-examples", type=int, default=12)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--recalibrate", action="store_true", help="ignora visibility_calib.json y recalibra la referencia. La visibilidad se mide en la vista "
                         "de la política (256x256, interpolación del entorno); una calibración sin image_source o con "
                         "otro (anterior al 2026-12-17, cámara 256 cruda) se rechaza: use esto o un --out-dir nuevo")
    ap.add_argument("--poses", default="", help="validate-poses: JSON con lista 'poses'")
    ap.add_argument("--out-csv", default="", help="validate-poses: CSV de salida (reanudable)")
    ap.add_argument("--max-dz", type=float, default=0.005, help="validate-poses: |z - z_rest| máximo (m)")
    ap.add_argument("--nominal-reach", type=float, default=0.44)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    val = a.command == "validate-poses"
    a.max_tilt_deg = a.max_tilt_deg if a.max_tilt_deg is not None else (5.0 if val else 25.0)
    a.max_disp_m = a.max_disp_m if a.max_disp_m is not None else (0.01 if val else 0.03)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return {"map": cmd_map, "edges": cmd_edges, "reach": cmd_reach, "plot": cmd_plot, "visibility": cmd_visibility,
            "validate-poses": cmd_validate_poses}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
