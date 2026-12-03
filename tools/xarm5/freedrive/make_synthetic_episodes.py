#!/usr/bin/env python3
"""Episodios crudos de Free-Drive SINTÉTICOS (formato v1, sin ROS) para probar el armado del dataset y el estimador de desfase.

Escribe, por episodio, ``episode_NNNN.npz`` + ``.json`` + ``.sha256`` con el mismo esquema que el recolector de la Jetson
(``npz`` a un temporal y ``os.replace``; el JSON después del npz):

* robot a 100 Hz en modo 2 desde HOME3 (mm y rad, como ``RobotMsg.pose``): reposo de ``--rest-s``, movimiento de perfil
  mínimo jerk de ``--move-s`` hacia un objetivo dentro de la caja y el alcance del puente (perfiles ``translate``,
  ``twist`` con giro de la muñeca y ``tilt``), reposo final de ``--hold-s``;
* imágenes a ``--camera-hz`` (30) renderizadas a 640x480 con una textura fija desplazada/girada/escalada según la pose del
  TCP de hace ``--image-delay-s`` y con el CÓDIGO DE TIEMPO en las filas 0-47 (16 bloques de 40 px = bits del índice de
  imagen, MSB primero; ver ``decode_frame_index``); se reducen a 256x256 con INTER_AREA como el recolector;
* profundidad sintética (16UC1, mm) con la mesa a ``--table-z-m`` y una mancha elevada.

``--bad KIND[,KIND]`` inyecta casos de QC en los ÚLTIMOS episodios (uno por tipo): ``err`` (err != 0), ``mode`` (modo != 2),
``nohold`` (sin quietud final), ``camgap`` (hueco de cámara de 0,6 s), ``sha`` (sha256 que no coincide).
Escribe ``synthetic_truth.json`` con los parámetros de cada trayectoria (``Trajectory.from_dict`` la reconstruye).

    python3 tools/xarm5/freedrive/make_synthetic_episodes.py --out /tmp/fd_raw/demonstrations_freedrive_test \\
        --n 6 --bad err,mode [--image-delay-s 0.04] [--drop-prob 0.02] [--noise-mm 0.0] [--seed 0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_freedrive_dataset import DEFAULT_BRIDGE_PARAMS, DEFAULT_POLICY_PARAMS, REPO, Limits  # noqa: E402

HOME3_POSE = [150.09, 0.0, 750.0, 3.10176, -0.42961, -0.01136]           # mm y rad
HOME3_JOINTS = [-0.03414, -0.73289, -1.61376, 1.91852, -0.00825]
IMG_W, IMG_H, CODE_ROWS, CODE_BITS, BLOCK_W = 640, 480, 48, 16, 40
BAD_KINDS = ("err", "mode", "nohold", "camgap", "sha")


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


@dataclass
class Trajectory:
    """Trayectoria analítica: reposo, mínimo jerk de HOME3 al objetivo y reposo final (``drift_mps`` != 0 = sin quietud)."""
    t0: float
    rest_s: float
    move_s: float
    hold_s: float
    profile: str
    target_xyz_m: List[float]
    target_rpy: List[float]
    target_joints_delta: List[float]
    drift_mps: float = 0.0
    wobble_amp: float = 0.0          # oscilación (fracción del recorrido) sobre el mínimo jerk: perfiles de velocidad con varios picos
    wobble_hz: float = 0.0
    start_pose: List[float] = field(default_factory=lambda: list(HOME3_POSE))
    start_joints: List[float] = field(default_factory=lambda: list(HOME3_JOINTS))

    @property
    def t_end(self) -> float:
        return self.t0 + self.rest_s + self.move_s + self.hold_s

    def progress(self, t):
        u = (np.asarray(t, dtype=np.float64) - self.t0 - self.rest_s) / self.move_s
        wob = self.wobble_amp * np.sin(2 * np.pi * self.wobble_hz * np.clip(u, 0, 1) * self.move_s) * np.sin(np.pi * np.clip(u, 0, 1))
        return min_jerk(u) + wob

    def pose_at(self, t) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(xyz [m], rpy [rad], juntas [rad])`` en ``t`` (escalar o arreglo; devuelve arreglos [..., 3/3/5])."""
        s = self.progress(t)[..., None]
        p0, p1 = np.asarray(self.start_pose[:3]) / 1000.0, np.asarray(self.target_xyz_m)
        xyz = p0 + s * (p1 - p0)
        t_after = np.clip(np.asarray(t, dtype=np.float64) - (self.t0 + self.rest_s + self.move_s), 0.0, None)[..., None]
        xyz = xyz + np.array([1.0, 0.0, 0.0]) * self.drift_mps * t_after
        rpy = np.asarray(self.start_pose[3:]) + s * (np.asarray(self.target_rpy) - np.asarray(self.start_pose[3:]))
        jn = np.asarray(self.start_joints) + s * np.asarray(self.target_joints_delta)
        return xyz, rpy, jn

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Trajectory":
        return Trajectory(**d)


# ----------------------------------------------------------------------------------------------
# Imagen con código de tiempo
# ----------------------------------------------------------------------------------------------
def make_texture(seed: int = 12345, w: int = 1600, h: int = 1200) -> np.ndarray:
    """Textura fija (semilla fija) con estructura a varias escalas (el flujo óptico la sigue)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for sigma, amp in ((3, 1.0), (10, 1.4), (30, 1.8)):
        n = rng.random((h, w, 3)).astype(np.float32)
        img += amp * cv2.GaussianBlur(n, (0, 0), sigma) / n.std() * 0.02
    img = (img - img.min()) / (img.max() - img.min())
    return (60 + 150 * img).astype(np.uint8)


def render_image(texture: np.ndarray, frame_index: int, xyz_m, yaw_rad: float, px_per_mm: float = 0.8,
                 zoom_gain: float = 1.0) -> np.ndarray:
    """Imagen RGB 640x480: textura desplazada por (x, y), girada con el yaw y escalada con z; código de tiempo arriba."""
    th, tw = texture.shape[:2]
    scale = float(np.clip(1.0 + (0.75 - float(xyz_m[2])) * zoom_gain, 0.5, 2.5))
    m = cv2.getRotationMatrix2D((tw / 2.0, th / 2.0), float(np.degrees(yaw_rad)), scale)
    m[0, 2] += IMG_W / 2.0 - tw / 2.0 + float(xyz_m[0]) * 1000.0 * px_per_mm
    m[1, 2] += IMG_H / 2.0 - th / 2.0 + float(xyz_m[1]) * 1000.0 * px_per_mm
    img = cv2.warpAffine(texture, m, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    code = int(frame_index) & 0xFFFF
    for i in range(CODE_BITS):
        bit = (code >> (CODE_BITS - 1 - i)) & 1
        img[0:CODE_ROWS, BLOCK_W * i:BLOCK_W * (i + 1)] = 255 if bit else 0
    return img


def decode_frame_index(img256: np.ndarray) -> int:
    """Índice de imagen (módulo 65536) de una imagen ya reducida a 256x256 (parche 5x5 en el centro de cada bloque)."""
    gray = img256.astype(np.float64).mean(axis=2) if img256.ndim == 3 else img256.astype(np.float64)
    y = int(round(24 * 256 / IMG_H))
    code = 0
    for i in range(CODE_BITS):
        x = int(round((BLOCK_W * i + BLOCK_W / 2) * 256 / IMG_W))
        bit = int(gray[y - 2:y + 3, x - 2:x + 3].mean() > 127)
        code = (code << 1) | bit
    return code


def render_depth(xyz_m, table_z_m: float) -> np.ndarray:
    """Profundidad 256x256 uint16 en mm: mesa vista desde la altura del TCP con un leve gradiente y una mancha elevada."""
    base = (float(xyz_m[2]) - table_z_m) * 1000.0 + 60.0
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    d = base + 0.05 * (xx - 128.0) + 0.02 * (yy - 128.0)
    d -= 40.0 * np.exp(-(((xx - 150.0) ** 2 + (yy - 110.0) ** 2) / (2 * 20.0 ** 2)))
    return np.clip(d, 0, 65535).astype(np.uint16)


# ----------------------------------------------------------------------------------------------
# Escritura de un episodio
# ----------------------------------------------------------------------------------------------
def sample_target(rng, limits: Limits, profile: str) -> Tuple[List[float], List[float], List[float]]:
    """Objetivo (xyz, rpy, delta de juntas) dentro de la caja y el alcance del puente (con 1 cm de holgura)."""
    from visuomotor_bringup.xarm5_interface import rpy_to_quat
    for _ in range(500):
        xyz = [rng.uniform(0.30, 0.55), rng.uniform(-0.22, 0.22), rng.uniform(0.28, 0.45)]
        rpy = list(HOME3_POSE[3:])
        dj = [rng.uniform(-0.15, 0.15), rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10), 0.0]
        if profile == "twist":
            rpy[2] += rng.choice([-1, 1]) * rng.uniform(0.6, 1.3)
            dj[4] = rpy[2] - HOME3_POSE[5]
        elif profile == "tilt":
            rpy[1] += rng.uniform(-0.25, 0.25)
        if not limits.outside(xyz, rpy_to_quat(*rpy), 0.01):
            return xyz, rpy, dj
    raise RuntimeError("sin objetivo válido")


def write_episode(out_dir: Path, index: int, traj: Trajectory, limits_meta: dict, texture, a, rng, bad: Optional[str]) -> dict:
    t = traj.t0 + np.arange(0.0, traj.t_end - traj.t0, 0.01)
    xyz, rpy, jn = traj.pose_at(t)
    if a.noise_mm > 0:
        xyz = xyz + rng.normal(0.0, a.noise_mm / 1000.0, xyz.shape)
    pose = np.concatenate([xyz * 1000.0, rpy], axis=1)
    mode = np.full(len(t), 2, np.int16)
    err = np.zeros(len(t), np.int16)
    if bad == "err":
        err[len(t) // 2:len(t) // 2 + 20] = 12
    if bad == "mode":
        mode[len(t) // 3:len(t) // 3 + 30] = 0
    # cámara: empieza un poco después del robot y termina antes
    cam_t = np.arange(traj.t0 + 0.25, traj.t_end - 0.1, 1.0 / a.camera_hz)
    cam_t = cam_t + rng.uniform(-0.0005, 0.0005, len(cam_t))
    fidx = np.arange(len(cam_t))
    keep = rng.random(len(cam_t)) >= a.drop_prob
    if bad == "camgap":
        mid = traj.t0 + traj.rest_s + traj.move_s * 0.5
        keep &= ~((cam_t > mid) & (cam_t < mid + 0.6))
    cam_t, fidx = cam_t[keep], fidx[keep]
    imgs = np.zeros((len(cam_t), 256, 256, 3), np.uint8)
    depth = np.zeros((len(cam_t), 256, 256), np.uint16) if a.record_depth else np.zeros((0, 256, 256), np.uint16)
    for k, (tc, fi) in enumerate(zip(cam_t, fidx)):
        p, r, _ = traj.pose_at(tc - a.image_delay_s)
        imgs[k] = cv2.resize(render_image(texture, int(fi), p, float(r[2]), zoom_gain=a.zoom_gain), (256, 256), interpolation=cv2.INTER_AREA)
        if a.record_depth:
            depth[k] = render_depth(p, a.table_z_m)
    name = f"episode_{index:04d}"
    npz_tmp = out_dir / f".{name}.tmp.npz"
    np.savez_compressed(
        npz_tmp, image=imgs, image_stamp=cam_t, image_recv=cam_t + 0.01, depth=depth,
        depth_stamp=cam_t if a.record_depth else np.zeros(0), depth_recv=(cam_t + 0.012) if a.record_depth else np.zeros(0),
        robot_stamp=t, robot_recv=t + 0.002, robot_pose=pose, robot_joints=jn, robot_mode=mode,
        robot_state=np.full(len(t), 2, np.int16), robot_err=err, robot_warn=np.zeros(len(t), np.int16))
    npz = out_dir / f"{name}.npz"
    os.replace(npz_tmp, npz)
    h = hashlib.sha256(npz.read_bytes()).hexdigest()
    onset = traj.t0 + traj.rest_s
    sched = {"index": index, "cell": int(rng.integers(1, 10)), "yaw_deg": 0.0, "rep": 0, "description": f"#{index}: sintético"}
    meta = {
        "format": "xarm5_freedrive_episode", "format_version": 1, "recorder_version": 1, "dataset": out_dir.name,
        "episode": name, "index": index, "created_utc": "2026-12-02T12:00:00Z", "host": "synthetic", "git_commit": "",
        "t_start": traj.t0, "t_free_drive_confirmed": traj.t0, "t_onset": onset,
        "t_hold_start": None if bad == "nohold" else onset + traj.move_s, "t_stop": traj.t_end,
        "stop_reason": "auto_hold", "save_trigger": "auto", "qc_ok": bad is None,
        "qc": {"problems": [], "warnings": [], "metrics": {}}, "schedule": sched, "label": f"c{sched['cell']} 0",
        "camera": {"color_topic": "/camera/color/image_raw", "depth_topic": "/camera/aligned_depth_to_color/image_raw",
                   "frame_id": "camera_color_optical_frame", "width": IMG_W, "height": IMG_H,
                   "K": [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0], "D": [0.0] * 5, "distortion_model": "plumb_bob",
                   "image_size": 256, "image_resize": "cv2.INTER_AREA", "depth_resize": "cv2.INTER_NEAREST",
                   "depth_unit_m": 0.001, "record_depth": bool(a.record_depth)},
        "robot": {"robot_states_topic": "/xarm/robot_states", "dof": 5, "pose_units": "mm_rad"},
        "bridge": {"params_file": "xarm5_real_params.yaml", "home3_joints_rad": HOME3_JOINTS,
                   "free_drive": {"payload_measured": False, "set_tcp_load": False, "tcp_load_kg": 0.0,
                                  "tcp_load_cog_mm": [0.0, 0.0, 0.0], "teach_sensitivity": 3},
                   "status_at_start": "armed=False dry_run=True mode=0 synthetic"},
        "recorder_params": {"synthetic": True, "image_delay_s": a.image_delay_s, "bad": bad},
        "npz": npz.name, "npz_sha256": h, "npz_bytes": npz.stat().st_size,
    }
    if bad == "sha":
        h = hashlib.sha256(b"corrupto").hexdigest()                       # el .sha256 no coincide con el npz
    side_tmp = out_dir / f".{name}.sha256.tmp"
    side_tmp.write_text(f"{h}  {npz.name}\n")
    os.replace(side_tmp, out_dir / f"{name}.sha256")
    js_tmp = out_dir / f".{name}.json.tmp"
    js_tmp.write_text(json.dumps(meta, indent=1))
    os.replace(js_tmp, out_dir / f"{name}.json")
    return {"episode": name, "bad": bad, "trajectory": traj.to_dict()}


def generate(out_dir: Path, a) -> List[dict]:
    import yaml as _yaml
    rp = lambda s: Path(s) if Path(s).is_absolute() else REPO / s            # noqa: E731
    limits = Limits(_yaml.safe_load(open(rp(a.bridge_params)))["xarm5_bridge"]["ros__parameters"],
                    _yaml.safe_load(open(rp(a.policy_params)))["policy_node"]["ros__parameters"])
    rng = np.random.default_rng(a.seed)
    texture = make_texture()
    out_dir.mkdir(parents=True, exist_ok=True)
    start = 0
    existing = sorted(out_dir.glob("episode_[0-9][0-9][0-9][0-9].json"))
    if existing:
        start = int(existing[-1].stem.split("_")[1]) + 1
    kinds = [k for k in a.bad.split(",") if k]
    for k in kinds:
        if k not in BAD_KINDS:
            raise SystemExit(f"--bad: tipo desconocido {k!r}; opciones {BAD_KINDS}")
    bad_for = {a.n - len(kinds) + i: k for i, k in enumerate(kinds)} if kinds else {}
    profiles = ["translate", "twist", "tilt"]
    truth = []
    for i in range(a.n):
        profile = profiles[i % len(profiles)]
        xyz, rpy, dj = sample_target(rng, limits, profile)
        bad = bad_for.get(i)
        traj = Trajectory(t0=1_000_000.0 + 100.0 * (start + i) + float(rng.uniform(0, 5)), rest_s=a.rest_s, move_s=a.move_s,
                          hold_s=a.hold_s, profile=profile, target_xyz_m=xyz, target_rpy=rpy, target_joints_delta=dj,
                          drift_mps=0.05 if bad == "nohold" else 0.0,
                          wobble_amp=a.wobble_amp, wobble_hz=a.wobble_hz)
        truth.append(write_episode(out_dir, start + i, traj, {}, texture, a, rng, bad))
        print(f"{truth[-1]['episode']}: {profile}" + (f" [MALO: {bad}]" if bad else ""), flush=True)
    tp = out_dir / "synthetic_truth.json"
    old = json.loads(tp.read_text()) if tp.is_file() else []
    tp.write_text(json.dumps(old + truth, indent=1))
    return truth


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="carpeta cruda de salida (se continúa desde el mayor índice + 1)")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--rest-s", type=float, default=1.5)
    ap.add_argument("--move-s", type=float, default=6.0)
    ap.add_argument("--hold-s", type=float, default=3.0)
    ap.add_argument("--camera-hz", type=float, default=30.0)
    ap.add_argument("--image-delay-s", type=float, default=0.0, help="la imagen de sello t muestra la pose de t - delay")
    ap.add_argument("--drop-prob", type=float, default=0.0, help="probabilidad de perder cada imagen")
    ap.add_argument("--noise-mm", type=float, default=0.0)
    ap.add_argument("--wobble-amp", type=float, default=0.06, help="oscilación sobre el mínimo jerk (fracción del recorrido)")
    ap.add_argument("--wobble-hz", type=float, default=1.2)
    ap.add_argument("--zoom-gain", type=float, default=1.0, help="escala de la imagen por metro de descenso (0 = sin zoom)")
    ap.add_argument("--table-z-m", type=float, default=0.05)
    ap.add_argument("--no-depth", dest="record_depth", action="store_false")
    ap.add_argument("--bad", default="", help="tipos de episodio malo para los últimos episodios: " + ",".join(BAD_KINDS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policy-params", default=DEFAULT_POLICY_PARAMS)
    ap.add_argument("--bridge-params", default=DEFAULT_BRIDGE_PARAMS)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    generate(Path(a.out), a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
