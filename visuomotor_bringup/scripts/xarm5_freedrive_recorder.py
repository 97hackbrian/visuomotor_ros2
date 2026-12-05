#!/usr/bin/env python3
"""Recolector de demostraciones en Free-Drive del xArm5 (corre en la Jetson, Python 3.8 / ROS 2 Humble).

El operador mueve el brazo a mano (modo manual del controlador, pedido al puente con ``~/free_drive_on``) con la
D435i de la brida y lo deja quieto sobre la herramienta. El recolector graba imagen (+ profundidad) y la pose que
reporta el controlador (``/xarm/robot_states``), detecta la quietud final, pide salir del modo manual (el brazo queda
bloqueado en su posición) y guarda un episodio crudo versión 1 (``episode_NNNN.npz`` + ``.json`` + ``.sha256``).
NUNCA mueve el brazo por su cuenta: solo ``go_home3`` tras una doble pulsación de [H].

FSM: IDLE -> STARTING -> RECORDING -> STOPPING -> REVIEW -> SAVING -> IDLE.
Reposicionar a mano (sin grabar): IDLE -> REPOSITIONING -> RELEASING -> IDLE (tecla [R]).
Teclas: [B] confirmar frenos, [Espacio]/[Enter] empezar o parar, [I] empezar ignorando HOME3, [R] reposicionar el brazo
a mano sin grabar (cerca de HOME3; [R] o [Espacio] lo suelta), [S] guardar, [F] forzar, [D] descartar, [H][H] volver a
HOME3, [A] repetir el anuncio de la entrada, [N] saltar la entrada del programa, [U][U] deshacer la última demostración guardada, [Q] salir, [?] ayuda.
Servicios ``~/confirm_brakes``, ``~/start``, ``~/stop``, ``~/reposition``, ``~/save``, ``~/discard``, ``~/force_save``,
``~/undo_last``, ``~/cancel``; estado en ``~/state``.

Parada manual ([Espacio]): SIEMPRE queda en REVIEW ([S], [F] o [D]); solo ``auto_hold`` guarda solo (``auto_save``).
Cancelar ([D] o [C] grabando, o ``~/cancel``): sale del modo libre con el protocolo normal y descarta sin escribir nada;
la misma entrada del programa se anuncia de nuevo.

Deshacer ([U][U], dos pulsaciones dentro de ``undo_confirm_window_s``, solo en IDLE; o ``~/undo_last``): marca como
descartado el ÚLTIMO episodio guardado que no lo esté (también si se guardó en una corrida anterior) escribiendo un
archivo NUEVO ``episode_NNNN.discard.json``; nunca borra ni modifica el npz, el json ni el sha256. La entrada del
programa de ese episodio vuelve a ser la siguiente y se anuncia de nuevo. El armador excluye los marcados.

Inicio del episodio (``home3_start_mode``): ``joints`` (por defecto) exige las juntas a ``home3_joint_tol_rad`` de HOME3;
``near`` acepta además el TCP a ``home3_near_tol_m`` y la orientación a ``home3_near_tol_deg`` de HOME3 (variación
natural del inicio). Una entrada del programa con ``start == previous_end`` (reaproximación, D1) no exige HOME3 pero sí
el brazo quieto. El JSON guarda ``start_kind`` (``home3_exact``, ``home3_near``, ``previous_end``, ``override``,
``unchecked``) y la pose real de inicio (``start_pose``: TCP y juntas).

Frenos: antes de empezar, el operador debe liberar los frenos en RViz (Release brakes), comprobar de oído que se
sueltan las cinco juntas y pulsar [B] (``require_brake_confirmation``). La confirmación se invalida sola si aparece un
error del controlador, un freno o motor en 0 o se pierde robot_states. Manos fuera: al empezar, el recolector avisa
por voz, espera ``hands_off_delay_s`` y recién entonces pide el modo libre (con el brazo agarrado al entrar, el
controlador marca C37); luego comprueba ``entry_settle_s`` que el modo 2 se sostiene y solo entonces dice que se
puede tomar el brazo.

Seguridad: publica el latido (``heartbeat_topic``) SOLO en STARTING/RECORDING/STOPPING; si el recolector muere, el
puente sale solo del Free-Drive al cortarse el latido. El puente debe estar DESARMADO.

Uso (Jetson, en el contenedor de inferencia con la cámara y el puente en marcha):
    ros2 run visuomotor_bringup xarm5_freedrive_recorder.py --ros-args \\
        --params-file <share>/config/xarm5/xarm5_freedrive_recorder_params.yaml

Protocolo de voz (líneas de stdout para el anunciador del PC): ``[VOZ] <texto>`` y ``[BEEP] <tipo>``.
"""

from __future__ import annotations

import bisect
import collections
import datetime
import json
import os
import re
import select
import socket
import sys
import threading
import time
from pathlib import Path

import cv2

cv2.setNumThreads(1)  # con más hilos el pool de OpenCV/OpenMP giraba en espera (~450 % de CPU en la Orin)
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
try:  # Humble: spin() lanza esta excepción si el contexto se apaga desde fuera (Ctrl-C, señal)
    from rclpy.executors import ExternalShutdownException
except ImportError:  # pragma: no cover
    class ExternalShutdownException(Exception):
        pass
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Bool, Empty, String
from std_srvs.srv import Trigger

try:  # solo si hay TTY (en las pruebas sin terminal puede no importarse)
    import termios
    import tty
except ImportError:  # pragma: no cover
    termios = tty = None

try:  # xarm_msgs solo existe donde está compilado el driver (imagen Jetson)
    from xarm_msgs.msg import RobotMsg
    _XARM_MSGS_ERROR = None
except ImportError as exc:  # pragma: no cover - depende del entorno
    RobotMsg = None
    _XARM_MSGS_ERROR = exc

from visuomotor_bringup import freedrive_logic as fl

RECORDER_VERSION = 1
IDLE, STARTING, RECORDING, STOPPING, REVIEW, SAVING = "IDLE", "STARTING", "RECORDING", "STOPPING", "REVIEW", "SAVING"
REPOSITIONING, RELEASING = "REPOSITIONING", "RELEASING"
ACTIVE_STATES = (STARTING, RECORDING, STOPPING, REPOSITIONING, RELEASING)   # con latido

# (nombre, valor por defecto): también están en xarm5_freedrive_recorder_params.yaml con su explicación
PARAMS = [
    ("dataset_name", "demonstrations_freedrive_v1"), ("output_root", "/ros_ws/datasets/raw_freedrive"),
    ("bridge_params_file", ""), ("schedule_file", ""), ("label", ""),
    ("color_topic", "/camera/camera/color/image_raw"),
    ("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw"),
    ("camera_info_topic", "/camera/camera/color/camera_info"),
    ("robot_states_topic", "/xarm/robot_states"), ("bridge_ns", "/xarm5_bridge"),
    ("heartbeat_topic", "/xarm5_freedrive/heartbeat"), ("heartbeat_rate_hz", 10.0),
    ("record_depth", True), ("image_size", 256), ("require_home3_start", True), ("home3_joint_tol_rad", 0.03),
    ("auto_stop", True), ("auto_stop_hold_s", 4.0), ("min_hold_s", 2.0), ("min_travel_m", 0.10),
    ("static_speed_m_s", 0.005), ("static_window_s", 0.5), ("static_ang_speed_rad_s", 0.02),
    ("analysis_rate_hz", 20.0), ("max_episode_s", 90.0), ("auto_save", True), ("speed_warn_m_s", 0.15),
    ("joint_warn_margin_rad", 0.25), ("stream_timeout_s", 0.5), ("robot_gap_problem_s", 0.1),
    ("camera_gap_problem_s", 0.2), ("min_free_disk_gb", 3.0), ("keyboard", True),
    ("home_confirm_window_s", 3.0), ("undo_confirm_window_s", 3.0),
    ("reach_warn_margin_m", 0.02), ("start_warn_radius_m", 0.08), ("home_beep_delay_s", 1.0), ("service_timeout_s", 10.0),
    ("go_home_timeout_s", 60.0), ("executor_threads", 1), ("image_queue_depth", 30),
    ("preview_topic", "/camera_preview/image/compressed"), ("preview_hz", 5.0), ("preview_width", 320),
    ("preview_jpeg_quality", 40), ("bridge_status_timeout_s", 3.0),
    ("file_uid", 1000), ("file_gid", 1000), ("warn_repeat_s", 3.0),
    ("require_brake_confirmation", True), ("hands_off_delay_s", 2.0), ("entry_settle_s", 1.0),
    ("home3_start_mode", "joints"), ("home3_near_tol_m", 0.05), ("home3_near_tol_deg", 10.0),
    ("home3_tcp_xyz_m", [0.15005, -0.00004, 0.75001]),
    ("home3_tcp_quat_xyzw", [0.97678, -0.00980, 0.21219, 0.02808]),
    ("previous_end_still_s", 0.5), ("reposition_max_s", 60.0),
]

ARRAY_KEYS = ("image", "image_stamp", "image_recv", "depth", "depth_stamp", "depth_recv", "robot_stamp",
              "robot_recv", "robot_pose", "robot_joints", "robot_mode", "robot_state", "robot_err", "robot_warn")


def parse_status(text: str) -> dict:
    """Pares ``clave=valor`` del ``~/status`` del puente (los valores no llevan espacios salvo ``joints_rad``)."""
    return dict(re.findall(r"(\w+)=(\S+)", text))


def say(text: str) -> None:
    """Línea de voz para el anunciador del PC."""
    print("[VOZ] %s" % text, flush=True)


def beep(kind: str) -> None:
    print("[BEEP] %s" % kind, flush=True)


class FreeDriveRecorder(Node):
    def __init__(self):
        super().__init__("xarm5_freedrive_recorder")
        if _XARM_MSGS_ERROR is not None:
            raise RuntimeError("xarm_msgs no disponible (%s): ejecutar en la imagen de la Jetson." % _XARM_MSGS_ERROR)
        for name, default in PARAMS:
            self.declare_parameter(name, default)
        self.p = {name: self.get_parameter(name).value for name, _ in PARAMS}
        p = self.p
        self.p["analysis_rate_hz"] = float(p["analysis_rate_hz"])
        self._lock = threading.RLock()
        self._cv = CvBridge()
        self._uid, self._gid = int(p["file_uid"]), int(p["file_gid"])
        self._size = int(p["image_size"])

        # límites del puente (su YAML)
        params_file = str(p["bridge_params_file"]) or self._default_bridge_params()
        self.bridge_params_file = params_file
        self.limits = fl.load_bridge_limits(params_file)
        self.dof = self.limits.dof

        # dataset, bloqueo y programa
        self.dataset_dir = Path(str(p["output_root"])) / str(p["dataset_name"])
        self._ensure_dataset_dir()
        self._lock_fd = None
        try:
            self._lock_fd = fl.acquire_dataset_lock(self.dataset_dir, self._uid, self._gid)
        except fl.DatasetLocked as exc:
            raise RuntimeError(
                "Hay otro recolector escribiendo en el dataset '%s' (PID %s). Si quedó vivo tras cortarse el ssh, "
                "verlo con `pgrep -af xarm5_freedrive_recorder` dentro del contenedor y cerrarlo con `kill <PID>`."
                % (self.dataset_dir, exc.pid if exc.pid else "desconocido"))
        self.schedule = []
        self.schedule_sha = ""
        self._load_schedule()
        self._skipped = set()
        self._entry = None
        self._schedule_changed = False

        # estado compartido
        self.state = IDLE
        self._state_since = time.time()
        self._fd_requested = False        # se pidió Free-Drive y aún no se confirmó la salida
        self._fd_exit_failed = False
        self._quit = False
        self._t_quit = 0.0
        self._homing = False
        self._home_pending_t = 0.0
        self._undo_pending_t = 0.0
        self._warn_last = {}
        self._start_override = False
        self._start_info = {}             # start_kind y pose real de inicio del episodio en curso
        self._repo_ready = False          # el modo libre de [R] ya se sostuvo (se puede tomar el brazo)
        self._repo_then_record = False    # al salir del reposicionado, empezar la grabación
        self._t_repo_ready = 0.0
        self._recent_xyz = collections.deque(maxlen=400)   # (recv, xyz) recientes, para exigir quietud antes de D1
        self._brakes_confirmed = False    # el operador confirmó con [B] que los frenos se liberaron
        self._brakes_confirmed_t = 0.0
        self._brakes_notice = False       # falta avisar por voz que la confirmación se invalidó
        self._brakes_at_start = {}
        self._stop_reason = ""
        self._t_start = self._t_confirmed = self._t_stop = 0.0
        self._status_at_start = ""
        self._last_color = self._last_depth = self._last_robot = 0.0
        self._robot = None                # última muestra: dict mode, err, joints, pose, xyz, quat
        self._cam_info = None
        self._bridge_status = {}
        self._bridge_status_text = ""
        self._bridge_status_t = 0.0
        self._fd_active = False
        self._review = None               # dict con arrays, qc, meta
        self._last_msg = ""
        self._autostop_t = 0.0
        self._clear_buffers()

        # grupos de callbacks
        # Color y profundidad en grupos propios y exclusivos: con varios hilos cada flujo se atiende en orden (los sellos
        # no se desordenan) y los dos corren en paralelo; cada callback solo toca sus listas y bajo ``self._lock``.
        g_color = MutuallyExclusiveCallbackGroup()
        g_depth = MutuallyExclusiveCallbackGroup()
        g_info = MutuallyExclusiveCallbackGroup()
        # Mismo perfil de sensor (BEST_EFFORT, VOLATILE) con cola más profunda: un atraso transitorio no pierde cuadros.
        q_img = QoSProfile(depth=int(p["image_queue_depth"]), reliability=ReliabilityPolicy.BEST_EFFORT,
                           durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST)
        g_robot = MutuallyExclusiveCallbackGroup()
        g_state = MutuallyExclusiveCallbackGroup()
        g_timer = MutuallyExclusiveCallbackGroup()
        g_hb = MutuallyExclusiveCallbackGroup()
        g_srv = ReentrantCallbackGroup()
        g_clients = ReentrantCallbackGroup()

        self.create_subscription(Image, p["color_topic"], self._color_cb, q_img, callback_group=g_color)
        if p["record_depth"]:
            self.create_subscription(Image, p["depth_topic"], self._depth_cb, q_img, callback_group=g_depth)
        self.create_subscription(CameraInfo, p["camera_info_topic"], self._info_cb, q_img, callback_group=g_info)
        self.create_subscription(RobotMsg, p["robot_states_topic"], self._robot_cb, 10, callback_group=g_robot)
        ns = str(p["bridge_ns"]).rstrip("/")
        self.create_subscription(
            Bool, ns + "/free_drive_active", self._fd_active_cb,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE),
            callback_group=g_state)
        self.create_subscription(String, ns + "/status", self._status_cb, 10, callback_group=g_state)
        self._cli_on = self.create_client(Trigger, ns + "/free_drive_on", callback_group=g_clients)
        self._cli_off = self.create_client(Trigger, ns + "/free_drive_off", callback_group=g_clients)
        self._cli_home = self.create_client(Trigger, ns + "/go_home3", callback_group=g_clients)
        # Vista previa para el PC (rqt_image_view): solo se codifica si hay suscriptores; nunca demora la grabación.
        self._pub_preview = None
        self._preview_last = 0.0
        self._preview_n = 0
        if float(p["preview_hz"]) > 0 and str(p["preview_topic"]):
            self._pub_preview = self.create_publisher(
                CompressedImage, str(p["preview_topic"]),
                QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE))
        self._pub_hb = self.create_publisher(Empty, p["heartbeat_topic"], 10)
        self._pub_state = self.create_publisher(String, "~/state", 10)
        for name, fn in (("confirm_brakes", self._srv_confirm_brakes), ("start", self._srv_start), ("stop", self._srv_stop),
                         ("reposition", self._srv_reposition), ("save", self._srv_save),
                         ("discard", self._srv_discard), ("force_save", self._srv_force), ("cancel", self._srv_cancel),
                         ("undo_last", self._srv_undo)):
            self.create_service(Trigger, "~/" + name, fn, callback_group=g_srv)
        self.create_timer(1.0 / max(1.0, float(p["heartbeat_rate_hz"])), self._heartbeat_tick, callback_group=g_hb)
        self.create_timer(0.1, self._tick, callback_group=g_timer)
        self.create_timer(0.5, self._publish_state, callback_group=g_timer)

        self._kb_running = True
        self._old_term = None
        self._kb_thread = None
        if p["keyboard"] and sys.stdin.isatty() and termios is not None:
            self._kb_thread = threading.Thread(target=self._keyboard_loop, daemon=True)
            self._kb_thread.start()
        elif p["keyboard"]:
            self.get_logger().info("stdin no es una terminal: usar los servicios ~/start, ~/stop, ~/save...")

        n_eps = fl.next_episode_index(self.dataset_dir)
        self.get_logger().info("=" * 72)
        self.get_logger().info(" Free-Drive Recorder v%d | %s | %d episodios existentes" % (
            RECORDER_VERSION, self.dataset_dir, n_eps))
        self.get_logger().info(" [B] confirmar frenos  [Espacio] empezar/parar  [I] empezar sin HOME3  [R] reposicionar a mano  "
                               "[S] guardar  [F] forzar  [D] descartar (en grabación: cancelar; también [C])  [H][H] volver a HOME3  [U][U] deshacer la última  [A] repetir anuncio  [N] saltar  [Q] salir  [?] ayuda")
        self.get_logger().info("=" * 72)
        self._announce_next()
        self._say_brake_instructions()

    # ------------------------------------------------------------------ utilidades
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _default_bridge_params(self):
        try:
            from ament_index_python.packages import get_package_share_directory
            path = Path(get_package_share_directory("visuomotor_bringup")) / "config/xarm5/xarm5_real_params.yaml"
            if path.exists():
                return str(path)
        except Exception:  # noqa: BLE001
            pass
        return str(Path(__file__).resolve().parents[1] / "config/xarm5/xarm5_real_params.yaml")

    def _ensure_dataset_dir(self):
        created = []
        d = self.dataset_dir
        while not d.exists():
            created.append(d)
            d = d.parent
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        if os.geteuid() == 0 and self._uid >= 0 and self._gid >= 0:
            for c in created:
                os.chown(str(c), self._uid, self._gid)

    def _load_schedule(self):
        path = str(self.p["schedule_file"])
        if not path:
            return
        self.schedule = fl.load_schedule(path)
        data = Path(path).read_bytes()
        import hashlib
        self.schedule_sha = hashlib.sha256(data).hexdigest()
        dst = self.dataset_dir / "schedule.csv"
        if not dst.exists():
            dst.write_bytes(data)
            os.chmod(str(dst), 0o644)
            if os.geteuid() == 0 and self._uid >= 0 and self._gid >= 0:
                os.chown(str(dst), self._uid, self._gid)
        elif dst.read_bytes() != data:
            self._schedule_changed = True
            self.get_logger().warn("El programa indicado (%s) difiere del schedule.csv del dataset; se usa el "
                                   "indicado y se registra en cada episodio." % path)

    def _clear_buffers(self):
        self._img, self._img_stamp, self._img_recv = [], [], []
        self._dep, self._dep_stamp, self._dep_recv = [], [], []
        self._r_stamp, self._r_recv, self._r_pose, self._r_joints = [], [], [], []
        self._r_mode, self._r_state, self._r_err, self._r_warn = [], [], [], []
        self._r_xyz, self._r_quat = [], []

    def _voice_warn(self, key, text):
        now = time.time()
        if now - self._warn_last.get(key, 0.0) >= float(self.p["warn_repeat_s"]):
            self._warn_last[key] = now
            say(text)
            beep("warn")

    def _set_state(self, new):
        with self._lock:
            self.state = new
            self._state_since = time.time()
        self.get_logger().info("Estado: %s" % new)

    # ------------------------------------------------------------------ programa
    def _current_entry(self):
        done = fl.done_schedule_indices(self.dataset_dir)
        return fl.next_schedule_entry(self.schedule, done, self._skipped) if self.schedule else None

    def _label(self):
        e = self._entry
        if e is not None:
            return fl.episode_label_entry(e)
        return str(self.p["label"])

    def _announce_next(self, prefix=""):
        self._entry = self._current_entry()
        e = self._entry
        if e is not None:
            self.get_logger().info("Siguiente: #%d celda %d, hojas %s%s" % (
                e["index"], e["cell"], fl.yaw_words(e["yaw_deg"]), (" | " + str(e["description"])) if e.get("description") else ""))
            say(prefix + fl.entry_announcement(e))
        elif self.schedule:
            self.get_logger().info("Programa completo (o todas saltadas).")
            say("Programa completo. Espacio para empezar una demo extra.")
        else:
            say("Listo. Espacio para empezar.")

    # ------------------------------------------------------------------ callbacks de datos
    def _color_cb(self, msg):
        recv = self._now()
        self._last_color = recv
        self._publish_preview(msg)
        if self.state != RECORDING:
            return
        try:
            img = self._cv.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            img = cv2.resize(img, (self._size, self._size), interpolation=cv2.INTER_AREA)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error("imagen de color inválida: %s" % exc, throttle_duration_sec=5.0)
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self._lock:
            if self.state == RECORDING:
                self._img.append(img)
                self._img_stamp.append(stamp)
                self._img_recv.append(recv)

    def _publish_preview(self, msg):
        """Cuadro reducido en JPEG a ``preview_hz`` y solo con suscriptores. Cualquier fallo se ignora."""
        pub = self._pub_preview
        if pub is None:
            return
        try:
            now = time.monotonic()
            if now - self._preview_last < 1.0 / float(self.p["preview_hz"]) or pub.get_subscription_count() == 0:
                return
            self._preview_last = now
            img = self._cv.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            w = int(self.p["preview_width"])
            if w and img.shape[1] > w:
                img = cv2.resize(img, (w, int(round(img.shape[0] * w / img.shape[1]))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.p["preview_jpeg_quality"])])
            if not ok:
                return
            out = CompressedImage()
            out.header = msg.header
            out.format = "jpeg"
            out.data = buf.tobytes()
            pub.publish(out)
            self._preview_n += 1
        except Exception:  # noqa: BLE001
            pass

    def _depth_cb(self, msg):
        recv = self._now()
        self._last_depth = recv
        if self.state != RECORDING:
            return
        try:
            d = self._cv.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            d = cv2.resize(np.asarray(d, dtype=np.uint16), (self._size, self._size), interpolation=cv2.INTER_NEAREST)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error("profundidad inválida: %s" % exc, throttle_duration_sec=5.0)
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self._lock:
            if self.state == RECORDING:
                self._dep.append(d)
                self._dep_stamp.append(stamp)
                self._dep_recv.append(recv)

    def _info_cb(self, msg):
        self._cam_info = {
            "frame_id": msg.header.frame_id, "width": int(msg.width), "height": int(msg.height),
            "K": [float(v) for v in msg.k], "D": [float(v) for v in msg.d],
            "distortion_model": msg.distortion_model}

    def _robot_cb(self, msg):
        recv = self._now()
        pose = [float(v) for v in msg.pose]
        try:
            xyz, quat = fl.tcp_from_pose_mm_rad(pose)
        except ValueError:
            return
        joints = [float(v) for v in msg.angle][:self.dof]
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp <= 0.0:
            stamp = recv
        with self._lock:
            self._last_robot = recv
            self._recent_xyz.append((recv, xyz))
            self._robot = {"mode": int(msg.mode), "err": int(msg.err), "state": int(msg.state), "joints": joints,
                           "pose": pose, "xyz": xyz, "quat": quat, "mt_brake": int(msg.mt_brake),
                           "mt_able": int(msg.mt_able)}
            if self.state == RECORDING:
                self._r_stamp.append(stamp)
                self._r_recv.append(recv)
                self._r_pose.append(pose)
                self._r_joints.append(joints)
                self._r_mode.append(int(msg.mode))
                self._r_state.append(int(msg.state))
                self._r_err.append(int(msg.err))
                self._r_warn.append(int(msg.warn))
                self._r_xyz.append(xyz)
                self._r_quat.append(quat)

    def _fd_active_cb(self, msg):
        self._fd_active = bool(msg.data)

    def _status_cb(self, msg):
        self._bridge_status_text = msg.data
        self._bridge_status = parse_status(msg.data)
        self._bridge_status_t = time.time()

    # ------------------------------------------------------------------ latido
    def _heartbeat_tick(self):
        if self.state in ACTIVE_STATES:
            self._pub_hb.publish(Empty())

    # ------------------------------------------------------------------ inicio
    def _start_problem(self, override, for_reposition=False):
        """Motivo por el que no se puede empezar (None si se puede). ``for_reposition``: solo las condiciones de
        entrada al modo libre (sin cámara ni inicio)."""
        return self._evaluate_start(override, for_reposition)[0]

    def _evaluate_start(self, override, for_reposition=False):
        """``(problema | None, info)``. ``info`` lleva ``start_kind`` y la pose real de inicio (TCP y juntas)."""
        now, p = self._now(), self.p
        st = self._bridge_status
        if not st or time.time() - self._bridge_status_t > float(p["bridge_status_timeout_s"]):
            return "puente no disponible (sin ~/status reciente)", {}
        if st.get("armed") == "True":
            return "el puente está ARMADO: desármalo", {}
        if st.get("free_drive_enabled") != "True":
            return "Free-Drive no habilitado en el puente", {}
        if st.get("free_drive") == "True":
            return "el puente ya está en Free-Drive", {}
        if not for_reposition:
            if now - self._last_color > float(p["stream_timeout_s"]):
                return "sin imagen de color reciente", {}
            if p["record_depth"] and now - self._last_depth > float(p["stream_timeout_s"]):
                return "sin profundidad reciente", {}
            if self._cam_info is None:
                return "sin CameraInfo", {}
        r = self._robot
        if r is None or now - self._last_robot > float(p["stream_timeout_s"]):
            return "sin robot_states reciente", {}
        if r["err"] != 0:
            return "el controlador reporta error C%d" % r["err"], {}
        if p["require_brake_confirmation"] and not self._brakes_confirmed:
            return ("falta confirmar los frenos: en RViz Release brakes, escucha que se liberen las 5 juntas "
                    "y pulsa B"), {}
        info = {}
        if not for_reposition:
            kind, problem, info = self._evaluate_home3_start(r, override, now)
            if problem is not None:
                return problem, {}
            info["start_kind"] = kind
        if fl.free_disk_gb(self.dataset_dir) < float(p["min_free_disk_gb"]):
            return "poco disco libre (%.1f GB)" % fl.free_disk_gb(self.dataset_dir), {}
        return None, info

    def _evaluate_home3_start(self, r, override, now):
        """``(start_kind, problema | None, info)`` del inicio con el brazo en ``r``. D1 (``start == previous_end``):
        sin HOME3, pero con el brazo quieto. Si no, HOME3 por juntas o, en modo ``near``, por TCP y orientación."""
        p = self.p
        dev = fl.home3_deviation(r["joints"], r["xyz"], r["quat"], self.limits.home3_joints,
                                 p["home3_tcp_xyz_m"], p["home3_tcp_quat_xyzw"])
        info = {"start_pose": {
            "tcp_xyz_m": [float(v) for v in r["xyz"]], "tcp_quat_xyzw": [float(v) for v in r["quat"]],
            "joints_rad": [float(v) for v in r["joints"]], "dev_home3_joint_rad": dev["joint_rad"],
            "dev_home3_m": dev["pos_m"], "dev_home3_deg": dev["rot_deg"]}}
        if override:
            return "override", None, info
        entry = self._entry
        if entry is not None and fl.entry_start_mode(entry) == "previous_end":
            with self._lock:
                samples = list(self._recent_xyz)
            if not fl.is_still(samples, now, float(p["previous_end_still_s"]), float(p["static_speed_m_s"])):
                return "previous_end", "el brazo no está quieto (reaproximación: no lo muevas, mueve solo la herramienta)", info
            return "previous_end", None, info
        kind = fl.classify_home3_start(dev, str(p["home3_start_mode"]), float(p["home3_joint_tol_rad"]),
                                       float(p["home3_near_tol_m"]), float(p["home3_near_tol_deg"]))
        if kind is not None:
            return kind, None, info
        if not p["require_home3_start"]:
            return "unchecked", None, info
        return "", fl.home3_problem_text(dev, str(p["home3_start_mode"]), float(p["home3_joint_tol_rad"]),
                                         float(p["home3_near_tol_m"]), float(p["home3_near_tol_deg"])), info

    def action_start(self, override=False):
        with self._lock:
            if self._homing:
                return False, "volviendo a HOME3: espera"
            if self.state == REPOSITIONING:          # [Espacio] tras reposicionar: soltar y empezar
                if self._begin_reposition_exit("manual", True):
                    return True, "soltando el brazo para empezar"
                return False, "entrando al modo libre: espera"
            if self.state != IDLE:
                return False, "estado %s: no se puede empezar" % self.state
            problem, info = self._evaluate_start(override)
            if problem is not None:
                self.get_logger().error("No se puede empezar: %s" % problem)
                say("No se puede empezar: %s" % problem)
                beep("error")
                return False, problem
            self._start_info = info
            self.get_logger().info("Inicio: %s (a %s de HOME3)" % (
                info.get("start_kind"), ("%.1f cm, %.1f°" % (100.0 * info["start_pose"]["dev_home3_m"],
                                                             info["start_pose"]["dev_home3_deg"]))
                if info.get("start_pose", {}).get("dev_home3_m") is not None else "?"))
            self._start_override = bool(override)
            r0 = self._robot or {}
            self._brakes_at_start = {"brakes_confirmed_t": self._brakes_confirmed_t if self._brakes_confirmed else None,
                                     "mt_brake": r0.get("mt_brake"), "mt_able": r0.get("mt_able")}
            self._fd_requested = True
            self._fd_exit_failed = False
            self._status_at_start = self._bridge_status_text
            self._t_start = self._now()
            self._stop_reason = ""
            self._set_state(STARTING)
        threading.Thread(target=self._start_worker, daemon=True).start()
        return True, "iniciando Free-Drive"

    def _call_trigger(self, client, timeout):
        if not client.wait_for_service(timeout_sec=1.0):
            return False, "servicio %s no disponible" % client.srv_name
        future = client.call_async(Trigger.Request())
        t0 = time.time()
        while not future.done():
            if time.time() - t0 > timeout:
                return False, "sin respuesta de %s en %.0f s" % (client.srv_name, timeout)
            time.sleep(0.02)
        try:
            res = future.result()
        except Exception as exc:  # noqa: BLE001
            return False, "fallo en %s: %s" % (client.srv_name, exc)
        return bool(res.success), str(res.message)

    def _abort_start(self, call_off):
        """Vuelve a IDLE tras un intento de entrada fallido (``call_off``: pedir también free_drive_off)."""
        if call_off:   # por si el modo quedó medio activo, pedir la salida
            self._call_trigger(self._cli_off, float(self.p["service_timeout_s"]))
        self._fd_requested = False
        self._set_state(IDLE)

    def _entry_dropped(self, why):
        """El controlador sacó al brazo del modo libre justo al entrar: avisar y exigir confirmar los frenos de nuevo."""
        r = self._robot or {}
        err = int(r.get("err", 0))
        self.get_logger().error("El modo libre no se sostuvo al entrar: %s" % why)
        beep("error")
        say("El controlador salió del modo libre, error C%d. No toques el brazo. En RViz, Release brakes limpia el "
            "error; luego pulsa B." % err)
        self._brakes_confirmed = False
        self._brakes_notice = False

    def _enter_free_mode(self):
        """Protocolo de entrada al modo libre (grabar o reposicionar): manos fuera, ``free_drive_on``, modo 2 y
        ``entry_settle_s`` sostenido. True si queda listo; si no, avisa, vuelve a IDLE y devuelve False."""
        p = self.p
        # Manos fuera: con el brazo agarrado al entrar al modo 2 el controlador marca C37 (observado el 2026-12-03).
        short = fl.entry_short_spoken(self._entry)
        say((short + ". " if short else "") + "Suelta el brazo. Entro al modo libre.")
        t0 = time.time()
        while time.time() - t0 < float(p["hands_off_delay_s"]):
            if self._quit:
                self._abort_start(False)
                return False
            time.sleep(0.02)
        ok, msg = self._call_trigger(self._cli_on, float(p["service_timeout_s"]))
        if ok:
            t0 = time.time()
            while time.time() - t0 < 3.0:
                r = self._robot
                if r is not None and r["mode"] == 2:
                    break
                time.sleep(0.02)
            else:
                ok, msg = False, "el controlador no reportó modo 2 en 3 s"
        if not ok:
            self.get_logger().error("Free-Drive no iniciado: %s" % msg)
            if "dropped right after entry" in msg:
                self._entry_dropped(msg)
            else:
                say("No se puede empezar: %s" % msg)
                beep("error")
            self._abort_start(True)
            return False
        # Asentamiento: el modo 2 debe sostenerse sin error con robot_states nuevos antes de dejar tomar el brazo.
        t0 = time.time()
        while time.time() - t0 < float(p["entry_settle_s"]):
            with self._lock:
                r = self._robot
                age = self._now() - self._last_robot
            why = fl.entry_settle_problem(r, age, float(p["stream_timeout_s"]))
            if why is not None:
                self._entry_dropped(why)
                self._abort_start(True)
                return False
            time.sleep(0.02)
        return True

    def _start_worker(self):
        if not self._enter_free_mode():
            return
        with self._lock:
            self._clear_buffers()
            self._t_confirmed = self._now()
            self._warn_last = {}
            self._set_state(RECORDING)
        beep("start")
        say("Libre. Ahora puedes tomar el brazo.")

    # ------------------------------------------------------------------ reposicionar a mano ([R])
    def action_reposition(self):
        """[R]: entra al modo libre SIN grabar (mismo protocolo de entrada) para llevar el brazo a mano cerca de HOME3.
        Con el modo activo, [R] lo suelta. Solo en IDLE (tras guardar o descartar); nunca durante la grabación."""
        with self._lock:
            if self.state == REPOSITIONING:
                if not self._repo_ready:
                    return False, "entrando al modo libre: espera"
                return self._begin_reposition_exit("manual", False), "soltando el brazo"
            if self._homing:
                return False, "volviendo a HOME3: espera"
            if self.state != IDLE:
                return False, "estado %s: [R] solo en IDLE (guarda o descarta antes; no durante la grabación)" % self.state
            problem = self._start_problem(True, for_reposition=True)
            if problem is not None:
                self.get_logger().error("No se puede reposicionar: %s" % problem)
                say("No se puede reposicionar: %s" % problem)
                beep("error")
                return False, problem
            self._fd_requested = True
            self._fd_exit_failed = False
            self._repo_ready = False
            self._repo_then_record = False
            self._status_at_start = self._bridge_status_text
            self._set_state(REPOSITIONING)
        threading.Thread(target=self._reposition_worker, daemon=True).start()
        return True, "reposicionando: entrando al modo libre"

    def _reposition_worker(self):
        if not self._enter_free_mode():
            return
        with self._lock:
            self._t_repo_ready = self._now()
            self._repo_ready = True
        beep("start")
        say("Libre. Lleva el brazo cerca de HOME3. R o espacio al terminar.")

    def _begin_reposition_exit(self, reason, then_record):
        with self._lock:
            if self.state != REPOSITIONING or not self._repo_ready:
                return False
            self._repo_then_record = bool(then_record)
            self._repo_ready = False
            self._set_state(RELEASING)
        self.get_logger().info("Soltando el brazo (%s)" % reason)
        threading.Thread(target=self._release_worker, args=(reason,), daemon=True).start()
        return True

    def _release_worker(self, reason):
        """Sale del modo libre (``free_drive_off``), confirma el modo 0 y vuelve a IDLE; con ``then_record``, empieza."""
        then_record = self._repo_then_record
        beep("stop")
        say("Suelte el brazo." if reason != "timeout" else "Tiempo agotado. Suelte el brazo.")
        ok, msg = self._call_trigger(self._cli_off, float(self.p["service_timeout_s"]))
        if ok:
            t0 = time.time()
            while time.time() - t0 < 3.0:
                r = self._robot
                if r is not None and r["mode"] == 0:
                    break
                time.sleep(0.02)
            else:
                ok, msg = False, "el controlador no reportó modo 0 en 3 s"
        if ok:
            self.get_logger().info("Free-Drive off (reposicionado): %s" % msg)
            self._fd_requested = False
        else:
            self._fd_exit_failed = True
            self.get_logger().error(
                "Free-Drive NO confirmó la salida: %s. El latido se corta ahora y el puente sale solo en ~1 s. "
                "Sujeta el brazo; si sigue flojo: UFACTORY Studio (apagar Manual Mode), parada de emergencia o "
                "tools/xarm5/freedrive/fd_session.sh emergency-exit." % msg)
            beep("error")
            say("Atención: sujeta el brazo, no salió del modo libre.")
        self._set_state(IDLE)
        if ok and then_record:
            t0 = time.time()
            while time.time() - t0 < 3.0 and self._bridge_status.get("free_drive") == "True":
                time.sleep(0.05)               # el ~/status del puente llega a 1 Hz
            self.action_start(False)

    # ------------------------------------------------------------------ parada
    def action_stop(self, reason="manual"):
        return self._begin_stop(reason)

    def _begin_stop(self, reason):
        with self._lock:
            if self.state != RECORDING:
                return False
            self._t_stop = self._now()
            self._stop_reason = reason
            self._set_state(STOPPING)
        self.get_logger().info("Parando (%s)" % reason)
        beep("stop")
        threading.Thread(target=self._stop_worker, daemon=True).start()
        return True

    def _stop_worker(self):
        timeout = float(self.p["service_timeout_s"])
        if self._stop_reason == "bridge_lost":      # el puente probablemente no responde: no esperar los 10 s
            timeout = min(timeout, 3.0)
        ok, msg = self._call_trigger(self._cli_off, timeout)
        if ok:
            self.get_logger().info("Free-Drive off: %s" % msg)
            self._fd_requested = False
        else:
            self._fd_exit_failed = True
            if self._stop_reason == "bridge_lost":
                why = "El puente no responde: su vigilante NO está activo y el brazo puede seguir en modo manual."
            else:
                why = "El latido se corta ahora y el puente sale solo en ~1 s."
            self.get_logger().error(
                "Free-Drive NO confirmó la salida: %s. %s "
                "Sujeta el brazo; si sigue flojo: UFACTORY Studio (apagar Manual Mode), parada de emergencia o "
                "tools/xarm5/freedrive/fd_session.sh emergency-exit." % (msg, why))
            beep("error")
            say("Atención: sujeta el brazo, no salió del modo libre.")
        if self._stop_reason == "cancel":
            # Cancelada por el operador: no se arma ni se escribe nada; la misma entrada del programa vuelve a tocar.
            self._clear_buffers()
            self._review = None
            self._set_state(IDLE)
            self.get_logger().info("Grabación cancelada: no se guardó nada")
            self._announce_next("Demostración cancelada. Se repite: ")
            return
        try:
            self._enter_review()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error("Error al revisar el episodio: %s" % exc)
            self._review = None
            self._set_state(IDLE)

    # ------------------------------------------------------------------ revisión
    def _build_arrays(self):
        s = self._size
        with self._lock:
            n_i, n_d = len(self._img), len(self._dep)
            arrays = {
                "image": np.stack(self._img).astype(np.uint8) if n_i else np.zeros((0, s, s, 3), np.uint8),
                "image_stamp": np.asarray(self._img_stamp, dtype=np.float64),
                "image_recv": np.asarray(self._img_recv, dtype=np.float64),
                "depth": np.stack(self._dep).astype(np.uint16) if n_d else np.zeros((0, s, s), np.uint16),
                "depth_stamp": np.asarray(self._dep_stamp, dtype=np.float64),
                "depth_recv": np.asarray(self._dep_recv, dtype=np.float64),
                "robot_stamp": np.asarray(self._r_stamp, dtype=np.float64),
                "robot_recv": np.asarray(self._r_recv, dtype=np.float64),
                "robot_pose": np.asarray(self._r_pose, dtype=np.float64).reshape(-1, 6),
                "robot_joints": np.asarray(self._r_joints, dtype=np.float64).reshape(len(self._r_joints), -1),
                "robot_mode": np.asarray(self._r_mode, dtype=np.int16),
                "robot_state": np.asarray(self._r_state, dtype=np.int16),
                "robot_err": np.asarray(self._r_err, dtype=np.int16),
                "robot_warn": np.asarray(self._r_warn, dtype=np.int16),
            }
            self._clear_buffers()
        return arrays

    def _enter_review(self):
        arrays = self._build_arrays()
        rec = dict(arrays)
        rec["stop_reason"] = self._stop_reason
        qc = fl.episode_qc(rec, self.p, self.limits)
        t_onset, t_hold = fl.onset_hold_times(arrays["robot_stamp"], arrays["robot_pose"], self.p)
        self._review = {"arrays": arrays, "qc": qc, "t_onset": t_onset, "t_hold": t_hold,
                        "stop_reason": self._stop_reason, "t_start": self._t_start,
                        "t_confirmed": self._t_confirmed, "t_stop": self._t_stop,
                        "override": self._start_override, "entry": self._entry, "label": self._label(),
                        "status": self._status_at_start, "brakes": dict(self._brakes_at_start),
                        "start": dict(self._start_info)}
        m = qc["metrics"]
        lines = ["Resumen: motivo=%s duración=%.1f s recorrido=%.3f m quietud final=%.2f s vel.máx=%.3f m/s "
                 "imágenes=%d (perdidas %d de %d esperadas por los sellos) profundidades=%d (perdidas %d de %d) muestras=%d huecos (sellos) robot=%.3f s cámara=%.3f s, profundidad=%.3f s" % (
                     self._stop_reason, m.get("duration_s", 0.0), m.get("travel_m", 0.0),
                     m.get("final_static_s", 0.0), m.get("max_speed_m_s", 0.0), m.get("n_images", 0),
                     m.get("img_lost", 0), m.get("img_expected", 0), m.get("n_depth", 0), m.get("depth_lost", 0),
                     m.get("depth_expected", 0), m.get("n_robot", 0), m.get("max_robot_gap_s", 0.0),
                     m.get("max_camera_gap_s", 0.0), m.get("max_depth_gap_s", 0.0))]
        for w in qc["warnings"]:
            lines.append("  advertencia: %s" % w)
        for pr in qc["problems"]:
            lines.append("  PROBLEMA: %s" % pr)
        for ln in lines:
            self.get_logger().info(ln)
        # Solo la parada automática guarda sola; la manual ([Espacio]) siempre queda en REVIEW ([S], [F] o [D]).
        auto = (qc["ok"] and bool(self.p["auto_save"]) and self._stop_reason == "auto_hold"
                and not self._fd_exit_failed)
        if auto:
            self._start_save("auto")
        else:
            self._set_state(REVIEW)
            if qc["problems"]:
                say("Revisar: hay problemas. S guarda, F fuerza, D descarta.")
            else:
                say("Demo lista. S guarda, D descarta.")
            self.get_logger().info("REVIEW: [S] guardar%s  [F] forzar  [D] descartar" % (
                "" if qc["ok"] else " (hay problemas: usar [F])"))

    def action_save(self, force=False):
        with self._lock:
            if self.state != REVIEW or self._review is None:
                return False, "no hay episodio en revisión"
            qc = self._review["qc"]
            if not force and qc["problems"]:
                return False, "hay problemas (%s): usar [F] para forzar o [D] para descartar" % "; ".join(qc["problems"])
        self._start_save("forced" if force else "manual")
        return True, "guardando"

    def action_cancel(self):
        """[D]/[C] en RECORDING: para, sale del modo libre y descarta sin escribir nada."""
        with self._lock:
            if self.state != RECORDING:
                return False, "no hay grabación en curso"
        say("Cancelando. Suelta el brazo.")
        return (True, "cancelando") if self._begin_stop("cancel") else (False, "no hay grabación en curso")

    def action_discard(self):
        if self.state == RECORDING:
            return self.action_cancel()
        with self._lock:
            if self.state != REVIEW:
                return False, "no hay episodio en revisión"
            self._review = None
        say("Descartada")
        self._set_state(IDLE)
        self._announce_next()
        return True, "descartada"

    def _start_save(self, trigger):
        self._set_state(SAVING)
        threading.Thread(target=self._save_worker, args=(trigger,), daemon=True).start()

    def _save_worker(self, trigger):
        rv = self._review
        try:
            index = fl.next_episode_index(self.dataset_dir)
            stem = fl.episode_stem(index)
            meta = self._build_meta(rv, stem, index, trigger)
            npz, sha, size = fl.write_episode(self.dataset_dir, stem, rv["arrays"], meta, self._uid, self._gid)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error("No se pudo guardar el episodio: %s. Reintentar con [S]/[F] o descartar con [D]."
                                    % exc)
            beep("error")
            say("Error al guardar.")
            self._set_state(REVIEW)
            return
        n = len(fl.episode_jsons(self.dataset_dir)) - len(fl.discarded_stems(self.dataset_dir))
        self.get_logger().info("Guardado %s (%.1f MB, sha256 %s...)" % (npz, size / 1e6, sha[:12]))
        self._review = None
        beep("saved")
        say("Guardada la demo %d. Van %d." % (index, n))
        self._set_state(IDLE)
        self._announce_next()

    def _build_meta(self, rv, stem, index, trigger):
        p = self.p
        info = self._cam_info or {}
        e = rv["entry"]
        sched = None
        if e is not None:
            sched = {k: v for k, v in e.items()}
        qc = rv["qc"]
        meta = {
            "format": "xarm5_freedrive_episode", "format_version": fl.FORMAT_VERSION,
            "recorder_version": RECORDER_VERSION, "dataset": str(p["dataset_name"]), "episode": stem,
            "index": int(index), "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": socket.gethostname(), "git_commit": os.environ.get("VISUOMOTOR_GIT_COMMIT", ""),
            "t_start": rv["t_start"], "t_free_drive_confirmed": rv["t_confirmed"], "t_onset": rv["t_onset"],
            "t_hold_start": rv["t_hold"], "t_stop": rv["t_stop"], "stop_reason": rv["stop_reason"],
            "save_trigger": trigger, "start_override": bool(rv["override"]),
            "start_kind": (rv.get("start") or {}).get("start_kind", ""),
            "start_pose": (rv.get("start") or {}).get("start_pose"),
            "qc_ok": bool(qc["ok"]),
            "qc": {"problems": qc["problems"], "warnings": qc["warnings"], "metrics": qc["metrics"]},
            "schedule": sched, "label": rv["label"],
            "schedule_source": str(p["schedule_file"]), "schedule_sha256": self.schedule_sha,
            "schedule_differs_from_dataset": bool(self._schedule_changed),
            "camera": {"color_topic": p["color_topic"], "depth_topic": p["depth_topic"],
                       "frame_id": info.get("frame_id", ""), "width": info.get("width", 0),
                       "height": info.get("height", 0), "K": info.get("K", []), "D": info.get("D", []),
                       "distortion_model": info.get("distortion_model", ""), "image_size": self._size,
                       "image_resize": "cv2.INTER_AREA", "depth_resize": "cv2.INTER_NEAREST",
                       "depth_unit_m": 0.001, "record_depth": bool(p["record_depth"])},
            "robot": {"robot_states_topic": p["robot_states_topic"], "dof": self.dof, "pose_units": "mm_rad"},
            "bridge": {"params_file": self.bridge_params_file, "home3_joints_rad": self.limits.home3_joints,
                       "free_drive": {
                           "payload_measured": self.limits.free_drive["payload_measured"],
                           "set_tcp_load": self.limits.free_drive["set_tcp_load"],
                           "tcp_load_kg": self.limits.free_drive["tcp_load_kg"],
                           "tcp_load_cog_mm": self.limits.free_drive["tcp_load_cog_mm"],
                           "teach_sensitivity": self.limits.free_drive["teach_sensitivity"]},
                       "status_at_start": rv["status"]},
            "brakes": rv.get("brakes", {}),
            "recorder_params": dict(p),
            "npz": stem + ".npz",
        }
        return meta

    # ------------------------------------------------------------------ frenos
    def _say_brake_instructions(self):
        if self.p["require_brake_confirmation"] and not self._brakes_confirmed:
            say("Antes de empezar: en RViz, Release brakes. Escucha que se liberen las cinco juntas. Si alguna no se "
                "liberó, Engage brakes y Release brakes otra vez hasta que se liberen todas. Luego pulsa B.")

    def action_confirm_brakes(self):
        """[B]: el operador confirma que oyó liberarse los frenos; se acepta solo si robot_states lo respalda."""
        with self._lock:
            if self.state not in (IDLE, REVIEW):
                return False, "estado %s: solo en IDLE o REVIEW" % self.state
            r = self._robot
            age = self._now() - self._last_robot
            if r is None or age > float(self.p["stream_timeout_s"]):
                why = "sin robot_states reciente"
            else:
                why = fl.brakes_problem_text(r["mt_brake"], r["mt_able"], self.dof, r["err"])
            if why is not None:
                self.get_logger().error("Frenos NO confirmados: %s" % why)
                say(why if r is not None and age <= float(self.p["stream_timeout_s"])
                    else "No hay estado del robot. Revisa el puente y la conexión.")
                beep("error")
                return False, why
            self._brakes_confirmed = True
            self._brakes_confirmed_t = self._now()
            self._brakes_notice = False
        self.get_logger().info("Frenos confirmados (mt_brake=0b%s, mt_able=0b%s)" % (
            format(r["mt_brake"], "0%db" % self.dof), format(r["mt_able"], "0%db" % self.dof)))
        say("Frenos confirmados. Pulsa espacio para empezar.")
        self._announce_next()          # repite dónde poner la herramienta (el anuncio inicial sale antes de [B])
        return True, "frenos confirmados"

    def _check_brakes_validity(self):
        """Invalida la confirmación si el robot ya no la respalda; la voz sale una vez, en IDLE o REVIEW."""
        if not self.p["require_brake_confirmation"]:
            return
        with self._lock:
            if self._brakes_confirmed:
                age = self._now() - self._last_robot
                if fl.brakes_should_invalidate(self._robot, age, float(self.p["stream_timeout_s"]), self.dof):
                    self._brakes_confirmed = False
                    self._brakes_notice = True
                    self.get_logger().warn("Confirmación de frenos invalidada (error, freno/motor en 0 o sin estado).")
            notify = self._brakes_notice and self.state in (IDLE, REVIEW)
            if notify:
                self._brakes_notice = False
        if notify:
            beep("warn")
            say("Los frenos o los motores cambiaron: vuelve a confirmar los frenos con B.")

    # ------------------------------------------------------------------ otras acciones
    def action_skip(self):
        with self._lock:
            if self.state != IDLE or self._entry is None:
                return False, "solo en IDLE con programa"
            self._skipped.add(int(self._entry["index"]))
        self._announce_next()
        return True, "saltada"

    def action_home(self):
        with self._lock:
            if self.state not in (IDLE, REVIEW, SAVING):
                return False, "solo en IDLE, REVIEW o SAVING"
            if self._homing:
                return False, "ya volviendo a HOME3"
            now = time.time()
            if now - self._home_pending_t > float(self.p["home_confirm_window_s"]):
                self._home_pending_t = now
                say("Para volver a HOME3 presiona H otra vez")
                return True, "confirmar con otra pulsación"
            self._home_pending_t = 0.0
            self._homing = True
        threading.Thread(target=self._home_worker, daemon=True).start()
        return True, "volviendo a HOME3"

    def action_repeat(self):
        """[A]: repite el anuncio de la entrada actual del programa (solo en IDLE)."""
        with self._lock:
            if self.state != IDLE:
                return False, "solo en IDLE"
        self._announce_next()
        return True, "anuncio repetido"

    def action_undo(self):
        """[U][U]: marca como descartado el último episodio guardado no descartado (solo en IDLE)."""
        with self._lock:
            if self.state != IDLE:
                return False, "solo en IDLE"
            target = fl.last_undoable_episode(self.dataset_dir)
            if target is None:
                self._undo_pending_t = 0.0
                say("No hay demostraciones para deshacer")
                return False, "no hay episodios sin descartar"
            try:
                meta = json.loads(target.read_text()) or {}
            except (OSError, ValueError):
                meta = {}
            sch = meta.get("schedule") if isinstance(meta.get("schedule"), dict) else None
            label = str(meta.get("label") or "")
            number = int(target.stem.split("_")[1])
            now = time.time()
            if now - self._undo_pending_t > float(self.p["undo_confirm_window_s"]):
                self._undo_pending_t = now
                say("Deshacer la demostración número %d, %s. Pulse U otra vez para confirmar" % (number, label))
                return True, "confirmar con otra pulsación (%s)" % target.stem
            self._undo_pending_t = 0.0
            try:
                path = fl.write_discard_marker(
                    self.dataset_dir, target.stem, "deshecho por el operador ([U][U])",
                    None if sch is None else sch.get("index"), label, RECORDER_VERSION,
                    os.environ.get("VISUOMOTOR_GIT_COMMIT", ""), self._uid, self._gid)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error("No se pudo deshacer %s: %s" % (target.stem, exc))
                beep("error")
                say("Error al deshacer.")
                return False, "error: %s" % exc
        self.get_logger().info("Descartado %s (%s): %s" % (target.stem, label, path.name))
        beep("saved")
        self._announce_next("Demostración %d descartada. Se repite: " % number)
        return True, "descartado %s" % target.stem

    def _home_worker(self):
        try:
            beep("motion")
            say("Volviendo a HOME3")
            time.sleep(float(self.p["home_beep_delay_s"]))
            ok, msg = self._call_trigger(self._cli_home, float(self.p["go_home_timeout_s"]))
            if ok:
                self.get_logger().info("go_home3: %s" % msg)
                say("En HOME3")
            else:
                self.get_logger().error("go_home3 falló: %s" % msg)
                beep("error")
                say("No pude volver a HOME3: %s" % msg)
        finally:
            self._homing = False

    def action_quit(self):
        self._quit = True
        self.get_logger().info("Saliendo...")
        self._begin_stop("manual")

    def action_toggle(self):
        """[Espacio]/[Enter]: empezar en IDLE, parar en RECORDING."""
        if self.state == IDLE:
            return self.action_start(False)
        if self.state == RECORDING:
            return self._begin_stop("manual"), "parando"
        if self.state == REPOSITIONING:
            return self.action_start(False)
        return False, "estado %s" % self.state

    # ------------------------------------------------------------------ servicios
    def _srv_confirm_brakes(self, _req, res):
        res.success, res.message = self.action_confirm_brakes()
        return res

    def _srv_start(self, _req, res):
        res.success, res.message = self.action_start(False)
        return res

    def _srv_reposition(self, _req, res):
        res.success, res.message = self.action_reposition()
        return res

    def _srv_stop(self, _req, res):
        ok = self._begin_stop("manual")
        res.success, res.message = ok, "parando" if ok else "no está grabando"
        return res

    def _srv_save(self, _req, res):
        res.success, res.message = self.action_save(False)
        return res

    def _srv_force(self, _req, res):
        res.success, res.message = self.action_save(True)
        return res

    def _srv_undo(self, _req, res):
        # El servicio equivale a la doble pulsación: confirma de inmediato (el llamador ya decidió).
        self._undo_pending_t = time.time()
        res.success, res.message = self.action_undo()
        return res

    def _srv_cancel(self, _req, res):
        res.success, res.message = self.action_cancel()
        return res

    def _srv_discard(self, _req, res):
        res.success, res.message = self.action_discard()
        return res

    # ------------------------------------------------------------------ temporizador de estado
    def _publish_state(self):
        e = self._entry
        nxt = "#%d" % e["index"] if e is not None else "none"
        msg = "state=%s episodes=%d next=%s label=%s reason=%s brakes_confirmed=%s preview=%d" % (
            self.state, fl.next_episode_index(self.dataset_dir), nxt, (self._label() or "none").replace(" ", "_"),
            self._stop_reason or "none", self._brakes_confirmed, self._preview_n)
        self._pub_state.publish(String(data=msg))

    def _tick(self):
        if self._quit:
            if self.state == RECORDING:
                self._begin_stop("manual")
            elif self.state == REPOSITIONING:
                self._begin_reposition_exit("quit", False)
            if self._t_quit == 0.0:
                self._t_quit = time.time()
            if self.state in (IDLE, REVIEW) or time.time() - self._t_quit > 30.0:
                rclpy.try_shutdown()                 # termina executor.spin() en main
                return
        self._check_brakes_validity()
        if self.state == REPOSITIONING:
            self._tick_reposition()
            return
        if self.state != RECORDING:
            return
        now, p = self._now(), self.p
        with self._lock:
            r = self._robot
            n = len(self._r_stamp)
            t_rec = self._t_confirmed
        reason = None
        if r is not None and r["mode"] != 2:
            reason = "mode_changed"
        elif r is not None and r["err"] != 0:
            reason = "controller_error"
        elif now - self._last_robot > float(p["stream_timeout_s"]):
            reason = "robot_states_lost"
        elif now - self._last_color > float(p["stream_timeout_s"]):
            reason = "camera_lost"
        elif time.time() - self._bridge_status_t > float(p["bridge_status_timeout_s"]):
            reason = "bridge_lost"
            self.get_logger().error(
                "El puente dejó de publicar ~/status: su vigilante del Free-Drive NO está activo. Si free_drive_off "
                "falla, sujeta el brazo y usa tools/xarm5/freedrive/fd_session.sh emergency-exit.")
        elif not self._fd_active and now - t_rec > 1.0:   # margen: el Bool puede llegar un poco después
            reason = "bridge_lost"
        elif now - t_rec > float(p["max_episode_s"]):
            reason = "timeout"
        if reason is None:
            self._live_warnings(r)
            if p["auto_stop"] and n > 10 and self._auto_stop_due():
                reason = "auto_hold"
        if reason is not None:
            if reason not in ("auto_hold", "timeout", "manual"):
                self.get_logger().error("Parada por %s" % reason)
                beep("error")
                if reason == "controller_error":
                    say("Error del controlador. Suelta el brazo. En RViz, Release brakes y luego B.")
            self._begin_stop(reason)

    def _tick_reposition(self):
        """Vigila el modo libre del reposicionado ([R]): modo, error, flujo de robot, puente y ``reposition_max_s``."""
        if not self._repo_ready:
            return
        now, p = self._now(), self.p
        with self._lock:
            r = self._robot
            t_ready = self._t_repo_ready
        reason = None
        if r is not None and r["mode"] != 2:
            reason = "mode_changed"
        elif r is not None and r["err"] != 0:
            reason = "controller_error"
        elif now - self._last_robot > float(p["stream_timeout_s"]):
            reason = "robot_states_lost"
        elif time.time() - self._bridge_status_t > float(p["bridge_status_timeout_s"]):
            reason = "bridge_lost"
        elif not self._fd_active and now - t_ready > 1.0:
            reason = "bridge_lost"
        elif now - t_ready > float(p["reposition_max_s"]):
            reason = "timeout"
        if reason is None:
            self._live_warnings(r)
            return
        if reason == "timeout":
            self.get_logger().warn("Reposicionado: se agotó reposition_max_s (%.0f s); se suelta el brazo."
                                   % float(p["reposition_max_s"]))
        else:
            self.get_logger().error("Reposicionado interrumpido por %s" % reason)
            beep("error")
            if reason == "controller_error":
                say("Error del controlador. Suelta el brazo. En RViz, Release brakes y luego B.")
        self._begin_reposition_exit(reason, False)

    def _auto_stop_due(self):
        """Evalúa la quietud final a ~4 Hz (con un filtro barato antes del análisis completo)."""
        now = time.time()
        if now - self._autostop_t < 0.25:
            return False
        self._autostop_t = now
        p = self.p
        with self._lock:
            t = np.asarray(self._r_stamp, dtype=np.float64)
            xyz = np.asarray(self._r_xyz, dtype=np.float64)
            quat = np.asarray(self._r_quat, dtype=np.float64)
        if len(t) < 10 or t[-1] - t[0] < float(p["auto_stop_hold_s"]):
            return False
        tail = t >= t[-1] - float(p["auto_stop_hold_s"])
        if float(np.ptp(xyz[tail], axis=0).max()) > 0.05:
            return False
        ready, _info = fl.auto_stop_ready(t, xyz, quat, p)
        return bool(ready)

    def _live_warnings(self, r):
        if r is None:
            return
        p = self.p
        try:
            warns = fl.sample_warnings(r["xyz"], r["quat"], r["joints"], self.limits, float(p["joint_warn_margin_rad"]),
                                       reach_margin_m=float(p["reach_warn_margin_m"]))
        except Exception:  # noqa: BLE001
            warns = []
        # Cerca de la pose de inicio (HOME3 está justo sobre la caja) se callan solo los avisos de caja y alcance.
        with self._lock:
            x0 = self._r_xyz[0] if self._r_xyz else None
        if x0 is not None and float(np.linalg.norm(np.asarray(r["xyz"], dtype=np.float64) - x0)) < float(p["start_warn_radius_m"]):
            warns = [w for w in warns if w not in ("box", "reach")]
        for w in warns:
            if w == "box":
                self._voice_warn("box", "Fuera de la caja")
            elif w == "reach":
                self._voice_warn("reach", "Fuera del alcance")
            elif w == "pitch":
                self._voice_warn("pitch", "Inclinación al límite")
            elif w == "yaw":
                self._voice_warn("yaw", "Giro al límite")
            elif w.startswith("joint_J"):
                self._voice_warn(w, "Junta %s cerca del límite" % w[len("joint_J"):])
        with self._lock:
            if len(self._r_stamp) < 3:
                return
            t_last = self._r_stamp[-1]
            i = bisect.bisect_left(self._r_stamp, t_last - 0.25)
            i = min(i, len(self._r_stamp) - 2)
            dt = t_last - self._r_stamp[i]
            v = float(np.linalg.norm(self._r_xyz[-1] - self._r_xyz[i]) / dt) if dt > 1e-3 else 0.0
        if v > float(p["speed_warn_m_s"]):
            self._voice_warn("speed", "Más lento")

    # ------------------------------------------------------------------ teclado
    def _keyboard_loop(self):
        try:
            self._old_term = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn("no se pudo configurar el teclado: %s" % exc)
            return
        try:
            while self._kb_running and rclpy.ok():
                if not select.select([sys.stdin], [], [], 0.1)[0]:
                    continue
                ch = sys.stdin.read(1)
                low = ch.lower()
                if ch in (" ", "\n", "\r"):
                    self.action_toggle()
                elif low == "b":
                    self._report(self.action_confirm_brakes())
                elif low == "i":
                    self.action_start(True)
                elif low == "r":
                    self._report(self.action_reposition())
                elif low == "s":
                    self._report(self.action_save(False))
                elif low == "f":
                    self._report(self.action_save(True))
                elif low == "c":
                    self._report(self.action_cancel())
                elif low == "d":
                    self._report(self.action_discard())
                elif low == "h":
                    self._report(self.action_home())
                elif low == "a":
                    self._report(self.action_repeat())
                elif low == "u":
                    self._report(self.action_undo())
                elif low == "n":
                    self._report(self.action_skip())
                elif low == "q":
                    self.action_quit()
                    break
                elif ch == "?":
                    self.get_logger().info(
                        "[B] confirmar frenos | [Espacio/Enter] empezar o parar | [I] empezar sin HOME3 | "
                        "[R] reposicionar a mano sin grabar ([R]/[Espacio] lo suelta) | [S] guardar | [F] forzar | "
                        "[D] descartar o, grabando, cancelar | [C] cancelar la grabación | [H][H] volver a HOME3 | [U][U] deshacer la última guardada | [A] repetir anuncio | "
                        "[N] saltar entrada | [Q] salir")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error("teclado: %s" % exc)
        finally:
            self.restore_terminal()

    def _report(self, res):
        if res and not res[0]:
            self.get_logger().warn(str(res[1]))

    def restore_terminal(self):
        self._kb_running = False
        if self._old_term is not None and termios is not None:
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_term)
            except Exception:  # noqa: BLE001
                pass
            self._old_term = None


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = None
    try:
        node = FreeDriveRecorder()
        threads = int(node.p["executor_threads"])
        # Medido (PC, driver falso a 100 Hz + cámara a 30 Hz): con MultiThreadedExecutor de 8 hilos hubo paradas de
        # 0,3-0.8 s del proceso entero (huecos de robot y cámara a la vez); con un hilo, huecos máximos de 14 y 40 ms.
        executor = MultiThreadedExecutor(num_threads=threads) if threads > 1 else SingleThreadedExecutor()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as exc:
        if node is None:                       # falló el arranque (p. ej. otro recolector en el dataset)
            print("ERROR: %s" % exc, file=sys.stderr, flush=True)
            rclpy.try_shutdown()
            sys.exit(1)
        if rclpy.ok():
            print("ERROR: %s" % exc, file=sys.stderr, flush=True)
    finally:
        if node is not None:
            node.restore_terminal()
            if node.state == REVIEW and node._review is not None:
                node.get_logger().warn("Se sale con un episodio sin guardar en revisión: se descarta.")
            if node._fd_requested:
                node.get_logger().error(
                    "El recolector sale con el Free-Drive posiblemente ACTIVO: el latido se cortó y el puente sale "
                    "solo en ~1 s. Compruébalo con `ros2 topic echo --once /xarm5_bridge/free_drive_active` y "
                    "sujeta el brazo; si sigue flojo: tools/xarm5/freedrive/fd_session.sh emergency-exit.")
            fl.release_dataset_lock(node._lock_fd)
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
