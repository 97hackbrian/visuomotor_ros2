#!/usr/bin/env python3
"""Graba un video de un episodio de simulación: vista externa | cámara de la muñeca, con telemetría sobreimpresa.

Nodo ROS 2 que se suscribe a la cámara de la muñeca (`/rgb`), a la vista externa opcional (`/rgb_view`, ver
`VIEW_CAMERA` en `headless_autorun.py`), a `/joint_states` y a TF. Calcula como `GymROS2Env`:
  - TCP = brida + tcp_offset_z sobre su eje z (en `base_frame`);
  - distancia TCP - `object_frame`;
  - elevación del objeto respecto de su altura al aparecer (se reinicia si el objeto salta > `--respawn-jump-m`);
  - apertura de la pinza (junta cuyo nombre contiene `gripper_joint_name_pattern`).
Escribe un cuadro cada 1/`--fps` s de TIEMPO DE SIMULACIÓN (el video se ve en tiempo simulado, no de pared).
Termina con SIGINT/SIGTERM cerrando el MP4, y deja junto a él un CSV con la telemetría y un PNG del cuadro de menor
distancia TCP-objeto (solo desde la última aparición del objeto).

Los valores por defecto de marcos, tópicos y offset salen de `visuomotor_ros2/config/rl_training_params.yaml`.
El MP4 sale en mp4v (OpenCV); `tools/sim/record_policy_videos.sh` lo convierte a H.264 yuv420p con ffmpeg del host.
"""

from __future__ import annotations

import argparse
import csv
import math
import signal
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_common import tcp_from_pose  # noqa: E402,F401

REPO_ROOT = Path(__file__).resolve().parents[2]
PARAMS_YAML = REPO_ROOT / "visuomotor_ros2/config/rl_training_params.yaml"


# --------------------------------------------------------------------------- lógica pura (sin ROS)
class LiftTracker:
    """Elevación del objeto respecto de su altura en reposo (la mínima desde que aparece); un salto de posición se toma como respawn."""

    def __init__(self, jump_m: float):
        self.jump = float(jump_m)
        self.base_z: Optional[float] = None
        self.last: Optional[np.ndarray] = None
        self.respawns = 0

    def update(self, obj: np.ndarray) -> float:
        obj = np.asarray(obj, float)
        if self.last is None:
            self.base_z = float(obj[2])
        elif float(np.linalg.norm(obj[:2] - self.last[:2])) > self.jump:
            # Un salto de x/y no ocurre al levantar el objeto con la pinza (sube casi vertical): es un respawn.
            self.respawns += 1
            self.base_z = float(obj[2])
        else:
            # El objeto aparece en el aire y cae: la altura de referencia es la más baja vista desde la aparición.
            self.base_z = min(self.base_z, float(obj[2]))
        self.last = obj
        return float(obj[2] - self.base_z)


def overlay_lines(sim_t: float, dist_m: Optional[float], lift_m: Optional[float], grip: Optional[float],
                  label: str = "") -> List[str]:
    """Texto de la telemetría (cada elemento, una línea)."""
    f = lambda v, fmt: "n/d" if v is None else fmt.format(v)  # noqa: E731
    lines = [f"t sim {sim_t:7.2f} s",
             "dist TCP-objeto " + f(None if dist_m is None else dist_m * 1000.0, "{:6.1f} mm"),
             "elevacion objeto " + f(None if lift_m is None else lift_m * 100.0, "{:5.1f} cm"),
             "pinza " + f(grip, "{:+.4f}")]
    if label:
        lines.insert(0, label)
    return lines


def draw_text(img: np.ndarray, lines: Sequence[str], origin=(0, 0), scale: float = 0.45) -> np.ndarray:
    """Capa HUD con el estilo de `evaluate_convergence_checkpoints._draw_hud`: barra oscura translúcida y texto fino.

    Dibuja `lines` sobre `img` (BGR, uint8), en sitio, desde `origin` (esquina superior de la barra)."""
    import cv2
    x0, y0 = origin
    step = int(round(20 * scale / 0.45))
    h_bar = step * len(lines) + 6
    w_bar = min(img.shape[1] - x0, int(260 * scale / 0.45))
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + w_bar, y0 + h_bar), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.70, img, 0.30, 0, img)
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (x0 + 8, y0 + 16 + i * step), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return img


def _fit_height(img: np.ndarray, h: int) -> np.ndarray:
    import cv2
    if img.shape[0] == h:
        return img
    w = max(1, int(round(img.shape[1] * h / img.shape[0])))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def _panel(img: np.ndarray, h: int, w: Optional[int]) -> np.ndarray:
    """Panel de alto `h`; con `w` el ancho queda EXACTO (se recorta o se rellena de negro a la derecha)."""
    p = _fit_height(img, h)
    if w is None or p.shape[1] == w:
        return p
    if p.shape[1] > w:
        return p[:, :w].copy()
    pad = np.zeros((h, w - p.shape[1], 3), np.uint8)
    return np.hstack([p, pad])


def compose_frame(ext_bgr: Optional[np.ndarray], wrist_bgr: np.ndarray, lines: Sequence[str],
                  height: int = 480, with_external: Optional[bool] = None,
                  ext_width: Optional[int] = None, wrist_width: Optional[int] = None) -> np.ndarray:
    """Cuadro lado a lado (externa | muñeca) del mismo alto, con la telemetría sobre la vista de la muñeca.

    `with_external` (defecto: hay imagen externa) fija el diseño: con True y sin imagen externa, su panel va en negro,
    así el tamaño del cuadro no cambia. `ext_width` y `wrist_width` fijan el ancho de cada panel (recorte o relleno
    negro); sin ellos se usa el ancho natural. Con False solo sale la muñeca. Ambos paneles llevan su rótulo."""
    if with_external is None:
        with_external = ext_bgr is not None
    wrist = draw_text(_panel(wrist_bgr, height, wrist_width).copy(), ["WRIST CAMERA"], origin=(0, height - 28),
                      scale=0.45)
    if not with_external:
        return draw_text(wrist, lines)
    if ext_bgr is None:
        if ext_width is None:
            raise ValueError("with_external sin imagen externa exige ext_width")
        ext = np.zeros((height, ext_width, 3), np.uint8)
    else:
        ext = _panel(ext_bgr, height, ext_width).copy()
    ext = draw_text(ext, list(lines))
    ext = draw_text(ext, ["EXTERNAL VIEW"], origin=(0, height - 28), scale=0.45)
    sep = np.full((height, 4, 3), 255, np.uint8)
    return np.hstack([ext, sep, wrist])


# --------------------------------------------------------------------------- nodo ROS 2
def load_defaults(path: Path = PARAMS_YAML) -> Dict:
    import yaml
    return dict(yaml.safe_load(Path(path).read_text())["rl_train_node"]["ros__parameters"])


def build_parser(d: Dict) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="MP4 de salida (junto a él: .csv y _mindist.png)")
    ap.add_argument("--wrist-topic", default=d.get("camera_topic", "/rgb"))
    ap.add_argument("--view-topic", default="/rgb_view", help="vista externa; vacío = solo la muñeca")
    ap.add_argument("--joint-topic", default=d.get("joint_states_topic", "/joint_states"))
    ap.add_argument("--base-frame", default=d.get("base_frame", "link_base"))
    ap.add_argument("--ee-frame", default=d.get("ee_frame", "gripper_base_link"))
    ap.add_argument("--object-frame", default=d.get("object_frame", "pick_target"))
    ap.add_argument("--tcp-offset-z", type=float, default=float(d.get("tcp_offset_z", 0.079)))
    ap.add_argument("--gripper-pattern", default=d.get("gripper_joint_name_pattern", "gripper"))
    ap.add_argument("--fps", type=float, default=20.0, help="cuadros por segundo de SIMULACIÓN (y del video)")
    ap.add_argument("--ext-wait-s", type=float, default=15.0,
                    help="segundos de pared a esperar la primera imagen externa antes de grabar; si vence, solo la muñeca")
    ap.add_argument("--height", type=int, default=480, help="alto de cada panel")
    ap.add_argument("--respawn-jump-m", type=float, default=0.05, help="salto xy del objeto que cuenta como respawn")
    ap.add_argument("--label", default="", help="texto fijo en el cuadro (p. ej. pose y modelo)")
    return ap


def main(argv=None) -> int:
    defaults = load_defaults()
    a = build_parser(defaults).parse_args(argv)

    import cv2
    import rclpy
    import tf2_ros
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, JointState

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Node("record_episode_video")
    bridge = CvBridge()
    tf_buf = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf_buf, node)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)

    st = {"ext": None, "grip": None, "t0": None, "next_t": None, "writer": None, "n": 0,
          "best": (math.inf, None), "last_dist": None,
          "use_ext": None, "ext_w": None, "wrist_w": None, "wall0": time.monotonic()}
    lift = LiftTracker(a.respawn_jump_m)
    rows: List[List[float]] = []

    def view_cb(m):
        st["ext"] = bridge.imgmsg_to_cv2(m, desired_encoding="bgr8")

    def joint_cb(m):
        for n, p in zip(m.name, m.position):
            if a.gripper_pattern in n:
                st["grip"] = float(p)
                break

    def telemetry():
        """(dist TCP-objeto, elevación) o (None, None) si falta algún TF."""
        try:
            ee = tf_buf.lookup_transform(a.base_frame, a.ee_frame, rclpy.time.Time()).transform
            ob = tf_buf.lookup_transform(a.base_frame, a.object_frame, rclpy.time.Time()).transform
        except Exception:
            return None, None
        tcp = tcp_from_pose([ee.translation.x, ee.translation.y, ee.translation.z],
                            [ee.rotation.x, ee.rotation.y, ee.rotation.z, ee.rotation.w], a.tcp_offset_z)
        obj = np.array([ob.translation.x, ob.translation.y, ob.translation.z])
        before = lift.respawns
        lf = lift.update(obj)
        if lift.respawns != before:
            st["best"] = (math.inf, None)  # el mínimo cuenta solo desde la última aparición del objeto
        return float(np.linalg.norm(tcp - obj)), lf

    def wrist_cb(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if st["use_ext"] is None:
            # Con vista externa pedida no se escribe nada hasta tener su primera imagen: el tamaño del video se fija
            # con el primer cuadro y OpenCV descarta en silencio los que no coinciden.
            if not a.view_topic:
                st["use_ext"] = False
            elif st["ext"] is not None:
                st["use_ext"] = True
                st["ext_w"] = _fit_height(st["ext"], a.height).shape[1]
            elif time.monotonic() - st["wall0"] > a.ext_wait_s:
                node.get_logger().warning(
                    f"sin imagen en {a.view_topic} tras {a.ext_wait_s:.0f} s: se graba solo la camara de la muneca")
                st["use_ext"] = False
            else:
                return
            st["wrist_w"] = _fit_height(bridge.imgmsg_to_cv2(m, desired_encoding="bgr8"), a.height).shape[1]
        if st["t0"] is None:
            st["t0"], st["next_t"] = t, t
        if t < st["next_t"]:
            return
        st["next_t"] += 1.0 / a.fps
        if st["next_t"] < t:  # sin acumular atraso si la simulación saltó
            st["next_t"] = t + 1.0 / a.fps
        wrist = bridge.imgmsg_to_cv2(m, desired_encoding="bgr8")
        dist, lf = telemetry()
        sim_t = t - st["t0"]
        frame = compose_frame(st["ext"], wrist, overlay_lines(sim_t, dist, lf, st["grip"], a.label), a.height,
                              with_external=st["use_ext"], ext_width=st["ext_w"], wrist_width=st["wrist_w"])
        if st["writer"] is None:
            h, w = frame.shape[:2]
            st["size"] = (w, h)
            st["writer"] = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
            if not st["writer"].isOpened():
                raise RuntimeError(f"no se pudo abrir {out} para escribir")
        elif (w, h) != st["size"]:
            raise RuntimeError(f"tamano de cuadro {(w, h)} distinto del del video {st['size']}")
        st["writer"].write(frame)
        st["n"] += 1
        rows.append([sim_t, "" if dist is None else dist, "" if lf is None else lf,
                     "" if st["grip"] is None else st["grip"]])
        if dist is not None and dist < st["best"][0]:
            st["best"] = (dist, frame.copy())

    node.create_subscription(Image, a.wrist_topic, wrist_cb, qos)
    if a.view_topic:
        node.create_subscription(Image, a.view_topic, view_cb, qos)
    node.create_subscription(JointState, a.joint_topic, joint_cb, 10)

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    node.get_logger().info(f"grabando en {out} (vista externa: {a.view_topic or 'no'})")
    while rclpy.ok() and not stop["flag"]:
        rclpy.spin_once(node, timeout_sec=0.1)

    if st["writer"] is not None:
        st["writer"].release()
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sim_t_s", "dist_tcp_obj_m", "obj_lift_m", "gripper"])
        w.writerows(rows)
    if st["best"][1] is not None:
        cv2.imwrite(str(out.with_name(out.stem + "_mindist.png")), st["best"][1])
    node.get_logger().info(f"cerrado: {st['n']} cuadros, min dist {st['best'][0] * 1000:.1f} mm")
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
