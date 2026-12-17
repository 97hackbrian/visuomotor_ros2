"""
GymROS2Env — Gymnasium Environment que conecta Isaac Sim vía ROS 2 para entrenamiento DPPO.

Características Principales:
1. Sincronización Estricta (Lockstep): step() envía comandos y espera la llegada síncrona
   del nuevo frame de cámara y TF mediante threading.Event.
2. Pseudo-Sensor de Fuerza: F_pseudo = p_actual - p_cmd, con filtro de velocidad articular
   para evitar falsos positivos durante el recorrido en el aire.
3. Validación de Agarre en Dos Capas: F_pseudo >= umbral (presión mecánica) + Delta z_obj >= 8cm (TF).
4. Recompensa FSM-Aligned: Reproduce exactamente los hitos, tolerancias y parámetros de pickup_approximate.py.
5. Auto-Stop Neuronal con Crédito Temporal: Premia la predicción action[8] >= neural_auto_stop_threshold (0.50 por defecto) en la meta y castiga paradas en falso.
6. Canonicidad de Cuaterniones: Fuerza q_w >= 0 en todas las observaciones y comandos.
7. Recompensa configurable (`reward_mode`): "dense_legacy" (la FSM densa original) o "sparse"
   (solo `reward_success` en el paso de éxito). La densa se reporta siempre en info["r_dense"].
8. Terminaciones opcionales (apagadas con umbral 0): objeto caído y objeto fuera del espacio de
   trabajo. `info["outcome"]` = success | dropped | out_of_workspace | time_limit | sim_timeout.
9. Muestreo de poses de respawn en `spawn_sampler.py` (regiones, semillas y estado reanudable).
"""

import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv_bridge
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    try:
        import gym
        from gym import spaces
    except ImportError:
        gym = None
        spaces = None
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Twist
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Empty, Float64MultiArray
import tf2_ros
from tf2_ros import TransformException

from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters

from controller_manager_msgs.srv import ListControllers, SwitchController
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration as DurationMsg

from visuomotor_ros2.control_schedule import ControlSchedule
from visuomotor_ros2.env_logic import (SpawnInvalidError, check_spawn_rest, HomeConvergence, wrap_joint_targets, home_unwind_needed, joint_unwind_error_deg, apply_quaternion_hemisphere, quat_angle_deg, should_publish,
                                       validate_controller_params, wall_cap_s)
from visuomotor_ros2.spawn_sampler import SpawnSampler


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convierte ángulos de Euler a cuaternión [qx, qy, qz, qw] con qw >= 0."""
    qx = np.sin(roll / 2) * np.cos(pitch / 2) * np.cos(yaw / 2) - np.cos(roll / 2) * np.sin(pitch / 2) * np.sin(yaw / 2)
    qy = np.cos(roll / 2) * np.sin(pitch / 2) * np.cos(yaw / 2) + np.sin(roll / 2) * np.cos(pitch / 2) * np.sin(yaw / 2)
    qz = np.cos(roll / 2) * np.cos(pitch / 2) * np.sin(yaw / 2) - np.sin(roll / 2) * np.sin(pitch / 2) * np.cos(yaw / 2)
    qw = np.cos(roll / 2) * np.cos(pitch / 2) * np.cos(yaw / 2) + np.sin(roll / 2) * np.sin(pitch / 2) * np.sin(yaw / 2)
    q = np.array([qx, qy, qz, qw], dtype=np.float32)
    if q[3] < 0.0:
        q = -q
    return q


ENV_BASE = gym.Env if gym is not None else object


RESIZE_INTERPOLATIONS = ("linear", "area")   # linear = cv2.INTER_LINEAR; area = cv2.INTER_AREA (como el recolector de v7)


class GymROS2Env(ENV_BASE):
    """
    Entorno Gymnasium compatible con Gym/Isaac Sim gobernado por tópicos de ROS 2.
    """
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, node: Node, config: Dict[str, Any]):
        if gym is not None:
            super().__init__()
        self.node = node
        self.cfg = config
        self.bridge = cv_bridge.CvBridge()

        # Dimensiones y Parámetros
        self.obs_dim = self.cfg.get("obs_dim", 8)
        self.act_dim = self.cfg.get("act_dim", 9)
        self.image_size = self.cfg.get("image_size", 256)
        self.n_obs_steps = self.cfg.get("n_obs_steps", 2)
        self.image_resize_interpolation = str(self.cfg.get("image_resize_interpolation", "linear")).lower()
        if self.image_resize_interpolation not in RESIZE_INTERPOLATIONS:
            raise ValueError(f"image_resize_interpolation inválido: {self.image_resize_interpolation!r} "
                             f"(use {' | '.join(RESIZE_INTERPOLATIONS)})")
        self.max_episode_steps = self.cfg.get("max_episode_steps", 1200)
        self.step_timeout_s = self.cfg.get("step_timeout_s", 1.5)
        # Hemisferio del cuaternión del estado: none (TF crudo) | qw_positive (como v7 y policy_node)
        self.state_quaternion_hemisphere = str(self.cfg.get("state_quaternion_hemisphere", "none")).lower()
        apply_quaternion_hemisphere([0, 0, 0, 1], self.state_quaternion_hemisphere)      # valida el valor
        # Parámetros del controlador cartesiano (vacío = no tocar nada); se verifican al iniciar y en cada reset
        self.controller_node = str(self.cfg.get("controller_node", "/cartesian_motion_controller"))
        self.controller_params = validate_controller_params(self.cfg.get("controller_param_names", []),
                                                            self.cfg.get("controller_param_values", []))
        self.controller_service_timeout_s = float(self.cfg.get("controller_service_timeout_s", 10.0))
        self._ctrl_clients = None
        self._svc_node = self._svc_executor = self._svc_thread = None
        # Reset en tiempo de simulación (stamp de las imágenes como reloj)
        self.reset_home_tol_m = float(self.cfg.get("reset_home_tol_m", 0.005))
        self.reset_home_tol_deg = float(self.cfg.get("reset_home_tol_deg", 2.0))
        self.reset_home_settle_s = float(self.cfg.get("reset_home_settle_s", 0.3))
        self.reset_home_timeout_s = float(self.cfg.get("reset_home_timeout_s", 20.0))
        # Desenrollado de juntas (J4/J6 se enrollan con los episodios): none | wrap
        self.joint_unwind_mode = str(self.cfg.get("joint_unwind_mode", "none")).lower()
        if self.joint_unwind_mode not in ("none", "wrap", "home"):
            raise ValueError(f"joint_unwind_mode inválido: {self.joint_unwind_mode!r} (none | wrap | home)")
        hj = [float(v) for v in (self.cfg.get("home_joint_positions_deg") or [])]
        self.home_joint_positions_deg = [] if hj == [0.0] else hj      # [0.0] = centinela de ROS 2 (sin definir)
        if self.joint_unwind_mode == "home" and len(self.home_joint_positions_deg) != 6:
            raise ValueError("joint_unwind_mode 'home' exige home_joint_positions_deg con 6 valores [grados]")
        self.joint_unwind_trigger_deg = float(self.cfg.get("joint_unwind_trigger_deg", 2.0))
        self.joint_home_warn_deg = float(self.cfg.get("joint_home_warn_deg", 5.0))
        self.arm_joint_names = [str(n) for n in (self.cfg.get("arm_joint_names") or [f"joint{i}" for i in range(1, 7)])
                                if str(n)]
        self.joint_trajectory_controller_name = str(self.cfg.get("joint_trajectory_controller_name",
                                                                  "joint_trajectory_controller"))
        self.cartesian_controller_name = str(self.cfg.get("cartesian_controller_name", "cartesian_motion_controller"))
        self.switch_controller_service = str(self.cfg.get("switch_controller_service",
                                                          "/controller_manager/switch_controller"))
        self.list_controllers_service = str(self.cfg.get("list_controllers_service",
                                                         "/controller_manager/list_controllers"))
        self.joint_trajectory_topic = str(self.cfg.get("joint_trajectory_topic",
                                                       "/joint_trajectory_controller/joint_trajectory"))
        self.joint_unwind_duration_s = float(self.cfg.get("joint_unwind_duration_s", 6.0))
        self.joint_unwind_tol_deg = float(self.cfg.get("joint_unwind_tol_deg", 1.0))
        self.joint_unwind_timeout_s = float(self.cfg.get("joint_unwind_timeout_s", 30.0))
        self._arm_joint_pos: Dict[str, float] = {}
        self._unwind_clients = None
        self._unwind_pub = None
        if self.joint_unwind_mode in ("wrap", "home"):
            # Se crea ya: un publicador nuevo pierde el primer mensaje si el JTC aún no lo descubrió (DDS)
            self._unwind_pub = self.node.create_publisher(JointTrajectory, self.joint_trajectory_topic, 10)
        self._reset_diag = {}
        # Período de control en tiempo de simulación (0 = avanza con cada imagen nueva, como antes)
        self.control_period_s = float(self.cfg.get("control_period_s", 0.0))
        self.schedule = ControlSchedule(self.control_period_s)
        self.latest_stamp = None
        self.reset_stabilize_s = self.cfg.get("reset_stabilize_s", 2.0)

        # Marcos de Referencia y Geometría (heredados de data_collection_params.yaml)
        self.base_frame = self.cfg.get("base_frame", "link_base")
        self.ee_frame = self.cfg.get("ee_frame", "gripper_base_link")
        self.object_frame = self.cfg.get("object_frame", "pick_target")
        self.tcp_offset_z = self.cfg.get("tcp_offset_z", 0.079)
        self.hover_z_offset = self.cfg.get("hover_z_offset", 0.15)
        self.lift_required_z = self.cfg.get("lift_required_z", 0.08)
        self.done_threshold = float(self.cfg.get("neural_auto_stop_threshold", 0.50))

        # Destino oficial
        self.target_pos = np.array([
            self.cfg.get("target_x", 0.25),
            self.cfg.get("target_y", 0.0),
            self.cfg.get("target_z", 0.40)
        ], dtype=np.float32)

        # Parámetros del Gripper y Pseudo-Sensor
        self.gripper_open_pos = self.cfg.get("gripper_open_pos", 0.0)
        self.gripper_closed_pos = self.cfg.get("gripper_closed_pos", -0.01)
        self.pseudo_force_thresh = float(self.cfg.get("pseudo_force_clamped_threshold", 0.0007))
        self.gripper_closed_thresh = float(self.cfg.get("gripper_binary_closed_threshold", -0.001))
        self.gripper_joint_pattern = self.cfg.get("gripper_joint_name_pattern", "gripper")

        # Estado interno del Pseudo-Sensor
        self.current_gripper_pos = 0.0
        self.prev_gripper_pos = 0.0
        self.last_gripper_update_time = time.time()
        self.gripper_velocity = 0.0
        self.last_cmd_gripper_pos = 0.0
        self.pseudo_force = 0.0

        # Espacios de Gymnasium (opcionales si gymnasium está instalado)
        if spaces is not None:
            self.observation_space = spaces.Dict({
                "observation.state": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(self.n_obs_steps, self.obs_dim), dtype=np.float32
                ),
                "observation.image": spaces.Box(
                    low=0.0, high=1.0, shape=(self.n_obs_steps, 3, self.image_size, self.image_size), dtype=np.float32
                ),
            })
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(self.act_dim,), dtype=np.float32
            )
        else:
            self.observation_space = None
            self.action_space = None

        # Infraestructura de ROS 2
        self._obs_event = threading.Event()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self.node)

        # QoS Profiles
        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        control_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        # Suscripciones
        camera_topic = self.cfg.get("camera_topic", "/rgb")
        joint_topic = self.cfg.get("joint_states_topic", "/joint_states")
        self.node.create_subscription(Image, camera_topic, self._img_cb, image_qos)
        self.node.create_subscription(JointState, joint_topic, self._joint_cb, 10)

        # Cuadrícula y Límites de Respawn Aleatorio (Halton Quasi-Monte Carlo)
        self.random_spawn = bool(self.cfg.get("random_spawn", True))
        self.respawn_mode = str(self.cfg.get("respawn_mode", "on_success"))  # "on_success", "always", "fixed"
        self.spawn_x_min = float(self.cfg.get("spawn_x_min", -0.35))
        self.spawn_x_max = float(self.cfg.get("spawn_x_max", -0.52))
        self.spawn_y_min = float(self.cfg.get("spawn_y_min", -0.56))
        self.spawn_y_max = float(self.cfg.get("spawn_y_max", -1.08))
        self.spawn_z = float(self.cfg.get("spawn_z", 0.44))
        self.spawn_yaw_min = float(self.cfg.get("spawn_yaw_min", -3.1415))
        self.spawn_yaw_max = float(self.cfg.get("spawn_yaw_max", 3.1415))
        self.spawn_safe_margin_x = float(self.cfg.get("spawn_safe_margin_x", 0.02))
        self.spawn_safe_margin_y = float(self.cfg.get("spawn_safe_margin_y", 0.02))
        self.reset_stabilize_s = float(self.cfg.get("reset_stabilize_s", 2.0))
        self.reset_duration_s = float(self.cfg.get("reset_duration_s", 4.0))
        self.object_pose_retry_s = float(self.cfg.get("object_pose_retry_s", 2.0))
        self.spawn_tolerance_xy = float(self.cfg.get("spawn_tolerance_xy", 0.035))
        self.spawn_tolerance_z = float(self.cfg.get("spawn_tolerance_z", 0.05))   # con spawn_check: |dz| máximo
        # Comprobación de apoyo tras el respawn (apagada por defecto: comportamiento anterior)
        self.spawn_check_enabled = bool(self.cfg.get("spawn_check_enabled", False))
        self.spawn_rest_z_m = float(self.cfg.get("spawn_rest_z_m", 0.013667))
        self.spawn_rest_quat_xyzw = [float(v) for v in self.cfg.get("spawn_rest_quat_xyzw", [0.99998, 0.000991, 0.001676, 0.006080])]
        self.spawn_check_max_tilt_deg = float(self.cfg.get("spawn_check_max_tilt_deg", 5.0))
        self.spawn_check_max_retries = int(self.cfg.get("spawn_check_max_retries", 5))
        self.spawn_seed = int(self.cfg.get("spawn_seed", -1))
        self.spawn_regions_file = str(self.cfg.get("spawn_regions_file", "") or "")
        self.sampler = SpawnSampler.from_config(self.cfg)
        # Generator propio (no el global de numpy) para el micro-jitter del respawn
        self._jitter_rng = np.random.default_rng(self.spawn_seed + 100000 if self.spawn_seed >= 0 else None)
        self.current_spawn_pose = None
        self.current_spawn_region = ""
        self.last_episode_success = False

        # Recompensa y terminaciones adicionales
        self.reward_mode = str(self.cfg.get("reward_mode", "dense_legacy"))
        if self.reward_mode not in ("dense_legacy", "sparse"):
            raise ValueError(f"reward_mode inválido: {self.reward_mode!r} (dense_legacy | sparse)")
        self.reward_success = float(self.cfg.get("reward_success", 1.0))
        self.object_drop_z_threshold_m = float(self.cfg.get("object_drop_z_threshold_m", 0.0))
        self.workspace_max_radius_m = float(self.cfg.get("workspace_max_radius_m", 0.0))

        # Publicadores
        target_topic = self.cfg.get("target_frame_topic", "/target_frame_raw")
        gripper_topic = self.cfg.get("gripper_command_topic", "/position_controller/commands")
        respawn_topic = self.cfg.get("respawn_topic", "/respawn")
        self.pose_pub = self.node.create_publisher(PoseStamped, target_topic, control_qos)
        self.gripper_pub = self.node.create_publisher(Float64MultiArray, gripper_topic, control_qos)
        self.respawn_pub = self.node.create_publisher(Twist, respawn_topic, 10)

        # Buffers temporales de observación
        self.latest_cv_img = None
        self.latest_state = None
        self.obs_state_history = []
        self.obs_image_history = []

        # Estado del Episodio
        self.current_step = 0
        self.initial_obj_pos = None
        self.prev_action_real = None

        if self.controller_params:
            self._ensure_controller_params(initial=True)

    # ------------------------------------------------------------------
    # Parámetros del controlador cartesiano
    # ------------------------------------------------------------------
    def _service_node(self) -> Node:
        """Nodo interno ``<nombre>_svc`` (mismo contexto que ``self.node``) con su propio executor en un hilo daemon:
        las llamadas a servicios no dependen de quién haga girar el nodo principal."""
        if self._svc_node is None:
            ctx = self.node.context
            self._svc_node = Node(f"{self.node.get_name()}_svc", context=ctx)
            self._svc_executor = SingleThreadedExecutor(context=ctx)
            self._svc_executor.add_node(self._svc_node)
            self._svc_thread = threading.Thread(target=self._svc_executor.spin, name="env_svc_exec", daemon=True)
            self._svc_thread.start()
        return self._svc_node

    def close(self) -> None:
        """Detiene el executor del nodo de servicios y lo destruye (idempotente)."""
        ex, node, th = self._svc_executor, self._svc_node, self._svc_thread
        self._svc_executor = self._svc_node = self._svc_thread = None
        self._ctrl_clients = None
        self._unwind_clients = None
        try:
            if ex is not None:
                ex.shutdown()
            if th is not None:
                th.join(timeout=5.0)
            if node is not None:
                node.destroy_node()
        except Exception:
            pass

    def _call_service(self, client, request, timeout: float):
        """Llama a un servicio (cliente del nodo interno) y espera la respuesta sondeando hasta ``timeout``."""
        fut = client.call_async(request)
        t_end = time.time() + timeout
        while not fut.done() and time.time() < t_end:
            time.sleep(0.01)
        if not fut.done():
            raise RuntimeError(f"sin respuesta del servicio {client.srv_name} en {timeout:.1f} s")
        return fut.result()

    def _controller_clients(self):
        if self._ctrl_clients is None:
            get_c = self._service_node().create_client(GetParameters, f"{self.controller_node}/get_parameters")
            set_c = self._service_node().create_client(SetParameters, f"{self.controller_node}/set_parameters")
            for c in (get_c, set_c):
                if not c.wait_for_service(timeout_sec=self.controller_service_timeout_s):
                    raise RuntimeError(f"servicio {c.srv_name} no disponible tras {self.controller_service_timeout_s:.1f} s")
            self._ctrl_clients = (get_c, set_c)
        return self._ctrl_clients

    def read_controller_params(self) -> Dict[str, Optional[float]]:
        """Valores actuales (double) de los parámetros configurados del controlador (``None`` si no existe o no es double)."""
        if not self.controller_params:
            return {}
        names = [n for n, _ in self.controller_params]
        get_c, _ = self._controller_clients()
        res = self._call_service(get_c, GetParameters.Request(names=names), self.controller_service_timeout_s)
        return {n: (float(v.double_value) if v.type == ParameterType.PARAMETER_DOUBLE else None)
                for n, v in zip(names, res.values)}

    def _ensure_controller_params(self, initial: bool = False) -> bool:
        """Aplica y verifica los parámetros del controlador; devuelve True si tuvo que reaplicarlos."""
        cur = self.read_controller_params()
        diff = [(n, v) for n, v in self.controller_params if cur.get(n) is None or abs(cur[n] - v) > 1e-9]
        if not diff:
            return False
        _, set_c = self._controller_clients()
        req = SetParameters.Request(parameters=[
            Parameter(name=n, value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(v)))
            for n, v in diff])
        res = self._call_service(set_c, req, self.controller_service_timeout_s)
        bad = [n for (n, _), r in zip(diff, res.results) if not r.successful]
        if bad:
            raise RuntimeError(f"el controlador {self.controller_node} rechazó los parámetros {bad}")
        after = self.read_controller_params()
        still = [n for n, v in self.controller_params if after.get(n) is None or abs(after[n] - v) > 1e-9]
        if still:
            raise RuntimeError(f"los parámetros {still} no quedaron aplicados en {self.controller_node}")
        msg = f"Parámetros del controlador {'aplicados' if initial else 'reaplicados (diferían, ¿controlador relanzado?)'}: {dict(diff)}"
        if initial:
            self.node.get_logger().info(msg)
        else:
            self.node.get_logger().warn(msg)
        return True

    def _joint_cb(self, msg: JointState):
        """Monitorea la posición del gripper y calcula en tiempo real la Pseudo-Fuerza."""
        for name, pos in zip(msg.name, msg.position):
            if name in self.arm_joint_names:
                self._arm_joint_pos[name] = float(pos)
        now = time.time()
        dt = max(now - self.last_gripper_update_time, 1e-4)
        for name, pos in zip(msg.name, msg.position):
            if self.gripper_joint_pattern in name:
                current_p = float(pos)
                self.gripper_velocity = (current_p - self.current_gripper_pos) / dt
                self.prev_gripper_pos = self.current_gripper_pos
                self.current_gripper_pos = current_p
                self.last_gripper_update_time = now
                # Pseudo-fuerza propioceptiva:
                self.pseudo_force = self.current_gripper_pos - self.last_cmd_gripper_pos
                break

    def _img_cb(self, msg: Image):
        """Recibe la imagen RGB y sincroniza la pose del TCP desde el árbol TF."""
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            t_ee = self.tf_buffer.lookup_transform(self.base_frame, self.ee_frame, rclpy.time.Time())

            ee_pose = np.array([
                t_ee.transform.translation.x,
                t_ee.transform.translation.y,
                t_ee.transform.translation.z,
                t_ee.transform.rotation.x,
                t_ee.transform.rotation.y,
                t_ee.transform.rotation.z,
                t_ee.transform.rotation.w,
                self.current_gripper_pos
            ], dtype=np.float32)

            stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            self.schedule.observe(stamp)
            ee_pose[3:7] = apply_quaternion_hemisphere(ee_pose[3:7], self.state_quaternion_hemisphere)
            self.latest_cv_img = cv_img
            self.latest_state = ee_pose
            self.latest_stamp = stamp

            # Disparar evento de sincronización si estamos esperando un paso
            self._obs_event.set()

        except TransformException:
            pass

    def _get_object_pose(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Extrae la posición y orientación del objeto pick_target desde TF."""
        try:
            t_obj = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.object_frame,
                rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05)
            )
            pos = np.array([
                t_obj.transform.translation.x,
                t_obj.transform.translation.y,
                t_obj.transform.translation.z
            ], dtype=np.float32)
            q = np.array([
                t_obj.transform.rotation.x,
                t_obj.transform.rotation.y,
                t_obj.transform.rotation.z,
                t_obj.transform.rotation.w
            ], dtype=np.float32)
            if q[3] < 0.0:
                q = -q
            return pos, q
        except Exception:
            return None

    def _format_image(self, img_np: np.ndarray) -> np.ndarray:
        """Convierte una imagen NumPy [H, W, 3] a tensor float normalizado [3, size, size]."""
        import cv2
        interp = cv2.INTER_AREA if self.image_resize_interpolation == "area" else cv2.INTER_LINEAR
        resized = cv2.resize(img_np, (self.image_size, self.image_size), interpolation=interp)
        tensor = resized.transpose(2, 0, 1).astype(np.float32) / 255.0
        return tensor

    def _get_current_obs(self) -> Dict[str, np.ndarray]:
        """Empaqueta el historial de observaciones [T_o, ...] para la política."""
        state_arr = np.stack(self.obs_state_history, axis=0)
        img_arr = np.stack(self.obs_image_history, axis=0)
        return {
            "observation.state": state_arr,
            "observation.image": img_arr,
        }

    def _generate_halton_spawn_pose(self) -> Tuple[float, float, float, float]:
        """Genera una nueva pose con el SpawnSampler y guarda la etiqueta de su región."""
        x, y, z, yaw, region = self.sampler.sample()
        self.current_spawn_region = region
        return float(x), float(y), float(z), float(yaw)

    def get_sampler_state(self) -> Dict[str, Any]:
        """Estado del muestreador de poses (para reanudar el entrenamiento)."""
        return self.sampler.get_state()

    def set_sampler_state(self, state: Dict[str, Any]) -> None:
        self.sampler.set_state(state)

    def _send_respawn_twist(self, tx: float, ty: float, tz: float, tyaw: float):
        """
        Dispara un pulso bifásico con micro-jitter para forzar al OmniGraph de Isaac Sim
        a actualizar la transformación del USD prim incluso en reintentos idénticos.
        """
        micro_dx, micro_dy = self._jitter_rng.uniform(-0.0005, 0.0005, size=2)

        # Fase 1: Pre-pulso elevado para romper el dirty check de OmniGraph
        pre_twist = Twist()
        pre_twist.linear.x = float(tx + micro_dx)
        pre_twist.linear.y = float(ty + micro_dy)
        pre_twist.linear.z = float(tz + 0.04)
        pre_twist.angular.z = float(tyaw)
        self.respawn_pub.publish(pre_twist)
        time.sleep(0.08)

        # Fase 2: Ráfaga de 5 pulsos a la cota real de la mesa a 20 Hz
        target_twist = Twist()
        target_twist.linear.x = float(tx)
        target_twist.linear.y = float(ty)
        target_twist.linear.z = float(tz)
        target_twist.angular.z = float(tyaw)

        for _ in range(5):
            self.respawn_pub.publish(target_twist)
            time.sleep(0.05)

    def _respawn_object_in_sim(self):
        """Gestiona la generación de pose y el comando inicial de respawn en Isaac Sim."""
        if not self.random_spawn:
            return

        should_generate_new = True
        if self.respawn_mode == "manual":
            should_generate_new = (self.current_spawn_pose is None)
        elif self.respawn_mode == "on_success":
            # Si el episodio anterior fue exitoso o es el primero, generamos una nueva pose
            # Si falló, repetimos la misma pose para que el RL aprenda a corregir ese punto difícil
            should_generate_new = self.last_episode_success or (self.current_spawn_pose is None)
        elif self.respawn_mode == "fixed":
            should_generate_new = (self.current_spawn_pose is None)

        if should_generate_new:
            self.current_spawn_pose = self._generate_halton_spawn_pose()

        tx, ty, tz, tyaw = self.current_spawn_pose
        self._send_respawn_twist(tx, ty, tz, tyaw)

        mode_desc = "Nueva pose (éxito previo)" if should_generate_new else "Misma pose (reintento por fallo)"
        self.node.get_logger().info(
            f"[RESPAWN ORDENADO] Comando emitido a Isaac Sim: X={tx:.3f}, Y={ty:.3f}, Z={tz:.3f}, Yaw={tyaw:.2f} rad | {mode_desc}"
        )

    def _build_home_msg(self):
        """Mensaje de pose HOME (en base_frame), su cuaternión y su posición."""
        hpos = np.array([float(self.cfg.get("home_x", 0.25)), float(self.cfg.get("home_y", 0.0)),
                         float(self.cfg.get("home_z", 0.40))])
        home_q = euler_to_quat(float(self.cfg.get("home_roll", 3.14159)), float(self.cfg.get("home_pitch", 0.0)),
                               float(self.cfg.get("home_yaw", 0.0)))
        msg = PoseStamped()
        msg.header.frame_id = self.base_frame
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in hpos)
        (msg.pose.orientation.x, msg.pose.orientation.y,
         msg.pose.orientation.z, msg.pose.orientation.w) = (float(v) for v in home_q)
        return msg, np.asarray(home_q, float), hpos

    def _wait_new_stamp(self, prev_stamp, wall_end: float) -> None:
        """Espera (pared, acotada por ``wall_end``) una imagen con stamp distinto de ``prev_stamp``."""
        while self.latest_stamp == prev_stamp:
            remaining = wall_end - time.time()
            if remaining <= 0.0:
                return
            self._obs_event.clear()
            if self.latest_stamp != prev_stamp:
                return
            self._obs_event.wait(timeout=min(remaining, 0.05))

    def _go_home_sim(self) -> Dict[str, float]:
        """Va a HOME con el stamp de las imágenes como reloj: publica HOME cada período de control hasta que posición y
        ángulo estén dentro de la tolerancia durante ``reset_home_settle_s`` (tope ``reset_home_timeout_s`` sim)."""
        home_msg, home_q, hpos = self._build_home_msg()
        grip_msg = Float64MultiArray()
        grip_msg.data = [float(self.gripper_open_pos)]
        period = self.control_period_s if self.control_period_s > 0 else 0.05
        conv = HomeConvergence(self.reset_home_tol_m, self.reset_home_tol_deg, self.reset_home_settle_s,
                               self.reset_home_timeout_s)
        wall_end = time.time() + wall_cap_s(self.reset_home_timeout_s)
        last_pub, t_start, pos_err, ang_err = None, None, float("nan"), float("nan")
        self.node.get_logger().info(f"Retornando manipulador a Home [{hpos[0]:.2f}, {hpos[1]:.2f}, {hpos[2]:.2f}] (tiempo sim)...")
        while True:
            stamp = self.latest_stamp
            if stamp is not None and self.latest_state is not None:
                if t_start is None:
                    t_start = stamp
                if should_publish(stamp, last_pub, period, 0.45 * period):
                    home_msg.header.stamp = self.node.get_clock().now().to_msg()
                    self.pose_pub.publish(home_msg)
                    self.gripper_pub.publish(grip_msg)
                    last_pub = stamp
                pos_err = float(np.linalg.norm(self.latest_state[:3] - hpos))
                ang_err = quat_angle_deg(self.latest_state[3:7], home_q)
                status = conv.update(stamp, pos_err, ang_err)
                if status == "converged":
                    break
                if status == "timeout":
                    self.node.get_logger().warn(
                        f"Home no alcanzado en {self.reset_home_timeout_s:.0f} s sim (error {pos_err*1000:.1f} mm, "
                        f"{ang_err:.1f}°); se continúa.")
                    break
            if time.time() > wall_end:
                raise RuntimeError("reset: sin imágenes nuevas de la cámara (¿simulación caída?) yendo a Home")
            self._wait_new_stamp(stamp, wall_end)
        sim_s = 0.0 if t_start is None else float(self.latest_stamp - t_start)
        self.node.get_logger().info(f"Home alcanzado (error {pos_err*1000:.1f} mm, {ang_err:.2f}°, {sim_s:.2f} s sim).")
        return {"reset_home_err_mm": pos_err * 1000.0, "reset_home_err_deg": ang_err, "reset_home_sim_s": sim_s}

    def _arm_joints(self) -> Optional[np.ndarray]:
        """Posiciones [rad] de ``arm_joint_names`` o ``None`` si aún no llegaron todas."""
        if not all(n in self._arm_joint_pos for n in self.arm_joint_names):
            return None
        return np.array([self._arm_joint_pos[n] for n in self.arm_joint_names], dtype=float)

    def _switch_controllers(self, activate, deactivate) -> bool:
        if self._unwind_clients is None:
            sw = self._service_node().create_client(SwitchController, self.switch_controller_service)
            ls = self._service_node().create_client(ListControllers, self.list_controllers_service)
            for c in (sw, ls):
                if not c.wait_for_service(timeout_sec=self.controller_service_timeout_s):
                    raise RuntimeError(f"servicio {c.srv_name} no disponible tras {self.controller_service_timeout_s:.1f} s")
            self._unwind_clients = (sw, ls)
        req = SwitchController.Request()
        req.activate_controllers = list(activate)
        req.deactivate_controllers = list(deactivate)
        req.strictness = SwitchController.Request.STRICT
        return bool(self._call_service(self._unwind_clients[0], req, self.controller_service_timeout_s).ok)

    def _controller_states(self) -> Dict[str, str]:
        res = self._call_service(self._unwind_clients[1], ListControllers.Request(), self.controller_service_timeout_s)
        return {c.name: c.state for c in res.controller}

    def _unwind_joints_sim(self, targets: np.ndarray) -> float:
        """Lleva las juntas a ``targets`` con el controlador de trayectoria (espera en tiempo sim) y SIEMPRE vuelve al
        cartesiano. Devuelve el error máximo final [grados] sin módulo."""
        jtc, cart = self.joint_trajectory_controller_name, self.cartesian_controller_name
        if not self._switch_controllers([jtc], [cart]):
            try:
                self._switch_controllers([cart], [jtc])
            except Exception:
                pass
            raise RuntimeError(f"no se pudo activar {jtc} (desactivando {cart})")
        err = float("nan")
        try:
            if self._unwind_pub is None:
                self._unwind_pub = self.node.create_publisher(JointTrajectory, self.joint_trajectory_topic, 10)
            traj = JointTrajectory()
            traj.joint_names = list(self.arm_joint_names)
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in targets]
            sec = float(self.joint_unwind_duration_s)
            pt.time_from_start = DurationMsg(sec=int(sec), nanosec=int((sec - int(sec)) * 1e9))
            traj.points = [pt]
            t_sub = time.time() + self.controller_service_timeout_s
            while self._unwind_pub.get_subscription_count() == 0 and time.time() < t_sub:
                time.sleep(0.05)
            if self._unwind_pub.get_subscription_count() == 0:
                raise RuntimeError(f"nadie suscrito a {self.joint_trajectory_topic} (¿{jtc} cargado?)")
            self._unwind_pub.publish(traj)
            conv = HomeConvergence(1e9, self.joint_unwind_tol_deg, self.reset_home_settle_s, self.joint_unwind_timeout_s)
            wall_end = time.time() + wall_cap_s(self.joint_unwind_timeout_s)
            self.node.get_logger().info(f"Desenrollando juntas (tiempo sim, destino {np.degrees(targets).round(1).tolist()}°)...")
            while True:
                stamp = self.latest_stamp
                q = self._arm_joints()
                if stamp is not None and q is not None:
                    err = joint_unwind_error_deg(q, targets)
                    status = conv.update(stamp, 0.0, err)
                    if status == "converged":
                        break
                    if status == "timeout":
                        self.node.get_logger().warn(
                            f"Juntas no desenrolladas en {self.joint_unwind_timeout_s:.0f} s sim (error {err:.2f}°); se continúa.")
                        break
                if time.time() > wall_end:
                    raise RuntimeError("reset: sin imágenes nuevas de la cámara (¿simulación caída?) desenrollando juntas")
                self._wait_new_stamp(stamp, wall_end)
        finally:
            ok = self._switch_controllers([cart], [jtc])
            states = self._controller_states()
            if not ok or states.get(cart) != "active" or states.get(jtc) != "inactive":
                raise RuntimeError(f"tras desenrollar, {cart}={states.get(cart)} y {jtc}={states.get(jtc)} "
                                   f"(se esperaba active/inactive)")
        return err

    def _maybe_unwind_joints(self) -> Dict[str, Any]:
        """Desenrolla las juntas según ``joint_unwind_mode``: ``wrap`` las lleva a (-pi, pi]; ``home`` a la solución de
        muñeca ``home_joint_positions_deg`` (sin módulo). Devuelve el info."""
        info: Dict[str, Any] = {"joint_unwound": False}
        if self.joint_unwind_mode not in ("wrap", "home"):
            return info
        q = self._arm_joints()
        if q is None:
            self.node.get_logger().warn("Sin posiciones de las juntas del brazo; no se desenrolla.")
            return info
        if self.joint_unwind_mode == "home":
            targets = np.radians(np.asarray(self.home_joint_positions_deg, dtype=float))
            needed = home_unwind_needed(q, targets, math.radians(self.joint_unwind_trigger_deg))
        else:
            targets, needed = wrap_joint_targets(q)
        info["joints_before_deg"] = np.degrees(q).round(2).tolist()
        if not needed:
            return info
        info["joint_unwind_err_deg"] = self._unwind_joints_sim(targets)
        info["joint_unwound"] = True
        self._go_home_sim()                                # asienta con el cartesiano
        qa = self._arm_joints()
        info["joints_after_deg"] = None if qa is None else np.degrees(qa).round(2).tolist()
        if self.joint_unwind_mode == "home" and qa is not None:
            dev = float(np.max(np.abs(np.degrees(qa) - np.asarray(self.home_joint_positions_deg))))
            if dev > self.joint_home_warn_deg:
                self.node.get_logger().warn(
                    f"Tras desenrollar, las juntas {np.degrees(qa).round(1).tolist()}° difieren {dev:.1f}° de "
                    f"home_joint_positions_deg {self.home_joint_positions_deg}: no corresponde a la pose HOME.")
        return info

    def _hold_home_sim(self, duration_s: float) -> None:
        """Mantiene HOME con la pinza abierta ``duration_s`` segundos de SIMULACIÓN (stamp de las imágenes)."""
        home_msg, _, _ = self._build_home_msg()
        grip_msg = Float64MultiArray()
        grip_msg.data = [float(self.gripper_open_pos)]
        period = self.control_period_s if self.control_period_s > 0 else 0.05
        wall_end = time.time() + wall_cap_s(duration_s)
        t0, last_pub = None, None
        while True:
            stamp = self.latest_stamp
            if stamp is not None:
                if t0 is None:
                    t0 = stamp
                if should_publish(stamp, last_pub, period, 0.45 * period):
                    home_msg.header.stamp = self.node.get_clock().now().to_msg()
                    self.pose_pub.publish(home_msg)
                    self.gripper_pub.publish(grip_msg)
                    last_pub = stamp
                if stamp - t0 >= duration_s:
                    return
            if time.time() > wall_end:
                raise RuntimeError("reset: sin imágenes nuevas de la cámara (¿simulación caída?) en el asentamiento")
            self._wait_new_stamp(stamp, wall_end)

    def _wait_and_stabilize_at_home(self):
        """
        Mantiene al robot inmóvil en Home con la pinza abierta durante el tiempo de reposo
        (reset_stabilize_s), permitiendo que el objeto caiga y se asiente físicamente en la mesa
        antes de permitir cualquier movimiento de la política en RL.
        """
        self.node.get_logger().info(
            f"[RESPAWN ASENTAMIENTO] Esperando {self.reset_stabilize_s:.1f}s a que el objeto asiente en la mesa antes de mover el robot..."
        )
        if self.latest_stamp is not None:
            self._hold_home_sim(self.reset_stabilize_s)
            self._log_settled()
            return
        stabilize_steps = int(self.reset_stabilize_s * 20.0)
        hx = float(self.cfg.get("home_x", 0.25))
        hy = float(self.cfg.get("home_y", 0.0))
        hz = float(self.cfg.get("home_z", 0.40))
        hr = float(self.cfg.get("home_roll", 3.14159))
        hp = float(self.cfg.get("home_pitch", 0.0))
        hyaw = float(self.cfg.get("home_yaw", 0.0))
        home_q = euler_to_quat(hr, hp, hyaw)

        home_hold_msg = PoseStamped()
        home_hold_msg.header.frame_id = self.base_frame
        home_hold_msg.pose.position.x = hx
        home_hold_msg.pose.position.y = hy
        home_hold_msg.pose.position.z = hz
        home_hold_msg.pose.orientation.x = float(home_q[0])
        home_hold_msg.pose.orientation.y = float(home_q[1])
        home_hold_msg.pose.orientation.z = float(home_q[2])
        home_hold_msg.pose.orientation.w = float(home_q[3])

        grip_msg = Float64MultiArray()
        grip_msg.data = [float(self.gripper_open_pos)]

        for _ in range(stabilize_steps):
            home_hold_msg.header.stamp = self.node.get_clock().now().to_msg()
            self.pose_pub.publish(home_hold_msg)
            self.gripper_pub.publish(grip_msg)
            time.sleep(0.05)
        self._log_settled()

    def _log_settled(self) -> None:
        """Confirmación final de la pose del objeto ya asentado desde TF."""
        obj_data = self._get_object_pose()
        if obj_data is not None:
            self.initial_obj_pos = obj_data[0].copy()
            self.node.get_logger().info(
                f"[RESPAWN ASENTADO] pick_target verificado en TF: X={self.initial_obj_pos[0]:.3f}, "
                f"Y={self.initial_obj_pos[1]:.3f}, Z={self.initial_obj_pos[2]:.3f}. ¡Iniciando ejecución de política!"
            )
        elif self.current_spawn_pose is not None:
            tx, ty, tz, _ = self.current_spawn_pose
            self.initial_obj_pos = np.array([tx, ty, tz], dtype=np.float32)
            self.node.get_logger().info(
                f"[RESPAWN ASENTADO] pick_target en X={tx:.3f}, Y={ty:.3f}, Z={tz:.3f}. ¡Iniciando ejecución de política!"
            )

    def _wait_scheduled_image(self, deadline: float) -> bool:
        """Espera (tiempo de pared acotado por ``deadline``) la primera imagen que cumple el calendario de control."""
        while True:
            if self.schedule.accept(self.latest_stamp):
                return True
            self._obs_event.clear()
            remaining = deadline - time.time()
            if remaining <= 0.0:
                return False
            self._obs_event.wait(timeout=min(remaining, 0.05))

    def _confirm_initial_obj_pos(self) -> np.ndarray:
        """Pose inicial del objeto en link_base (TF), reintentando cada 0,1 s hasta ``object_pose_retry_s``.

        Sin pose no hay respaldo: ``current_spawn_pose`` está en el mundo de Isaac, no en link_base, y daría una caída
        falsa en el primer paso. Se lanza ``RuntimeError`` (el nodo RL y el evaluador reintentan el reset y luego cortan).
        """
        deadline = time.time() + self.object_pose_retry_s
        while True:
            obj_data = self._get_object_pose()
            if obj_data is not None:
                return np.asarray(obj_data[0]).copy()
            if time.time() >= deadline:
                raise RuntimeError(f"sin pose del objeto ({self.object_frame}) en {self.object_pose_retry_s:.1f} s tras el respawn")
            time.sleep(0.1)

    def _respawn_settle_confirm(self) -> None:
        """Pasos 3-5 del reset: respawn, asentamiento en HOME, imagen fresca, ancla del calendario y pose confirmada."""
        self._respawn_object_in_sim()
        self._wait_and_stabilize_at_home()

        self._obs_event.clear()
        arrived = self._obs_event.wait(timeout=2.0)
        if not arrived:
            self.node.get_logger().warn("Timeout esperando nuevo stream de /rgb y TF tras asentamiento.")

        if self.latest_stamp is not None:
            self.schedule.anchor(self.latest_stamp)      # T_0 = stamp de la imagen de la observación del reset

        # Registrar posición inicial de reposo confirmada del objeto
        self.initial_obj_pos = self._confirm_initial_obj_pos()

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
             ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        Reinicio completo de episodio:
        1. Apertura inmediata del gripper y regreso del manipulador a la postura de Home.
        2. Respawn del objeto en la mesa vía OmniGraph en Isaac Sim mediante Twist (Halton QMC),
           garantizando que el robot ya esté arriba en Home y libre de contacto.
        3. Espera de reposo físico (`reset_stabilize_s`) para asentamiento gravitacional del objeto.
        El info devuelve `spawn_pose` (tx, ty, tz, tyaw en el mundo de Isaac) y `spawn_region`.
        `options["spawn_pose"]` fija la pose (evaluación manual) y `options["spawn_region"]` su etiqueta.
        """
        if gym is not None:
            try:
                super().reset(seed=seed)
            except Exception:
                pass
        if options and "spawn_pose" in options:
            self.current_spawn_pose = tuple(options["spawn_pose"])
            self.current_spawn_region = str(options.get("spawn_region", "manual"))
            self.respawn_mode = "manual"
        if self.controller_params:
            self._ensure_controller_params()          # reaplica si el controlador se relanzó con otros valores
        self.current_step = 0
        self.prev_action_real = None
        self.obs_state_history.clear()
        self.obs_image_history.clear()

        # 1. Abrir gripper de inmediato para liberar cualquier objeto sostenido
        grip_msg = Float64MultiArray()
        grip_msg.data = [float(self.gripper_open_pos)]
        self.last_cmd_gripper_pos = self.gripper_open_pos
        self.gripper_pub.publish(grip_msg)

        # 2. Mover manipulador a Home transmitiendo continuamente a 20 Hz
        hx = float(self.cfg.get("home_x", 0.25))
        hy = float(self.cfg.get("home_y", 0.0))
        hz = float(self.cfg.get("home_z", 0.40))
        hr = float(self.cfg.get("home_roll", 3.14159))
        hp = float(self.cfg.get("home_pitch", 0.0))
        hyaw = float(self.cfg.get("home_yaw", 0.0))
        home_q = euler_to_quat(hr, hp, hyaw)

        home_msg = PoseStamped()
        home_msg.header.frame_id = self.base_frame
        home_msg.pose.position.x = hx
        home_msg.pose.position.y = hy
        home_msg.pose.position.z = hz
        home_msg.pose.orientation.x = float(home_q[0])
        home_msg.pose.orientation.y = float(home_q[1])
        home_msg.pose.orientation.z = float(home_q[2])
        home_msg.pose.orientation.w = float(home_q[3])

        reset_duration = float(self.cfg.get("reset_duration_s", 4.0))
        rate_hz = 20.0
        dt = 1.0 / rate_hz
        total_steps = int(reset_duration * rate_hz)

        self._reset_diag = {}
        if self.latest_stamp is None:
            # Primer reset del proceso: esperar la primera imagen para que también use el reloj sim y el desenrollado
            t_first = time.time() + float(self.cfg.get("first_image_wait_s", 15.0))
            while self.latest_stamp is None and time.time() < t_first:
                time.sleep(0.05)
        if self.latest_stamp is not None:
            self._reset_diag = self._go_home_sim()
            total_steps = 0                               # el respaldo por pared solo corre sin stamps de imagen
            self._reset_diag.update(self._maybe_unwind_joints())
        else:
            self.node.get_logger().info(f"Retornando manipulador a Home [{hx:.2f}, {hy:.2f}, {hz:.2f}] a 20 Hz...")
        for step_idx in range(total_steps):
            home_msg.header.stamp = self.node.get_clock().now().to_msg()
            self.pose_pub.publish(home_msg)
            self.gripper_pub.publish(grip_msg)
            time.sleep(dt)

            # Si ya pasaron al menos 2.5s y el error cartesiano es mínimo (<2.5cm), Home alcanzado
            if step_idx > int(2.5 * rate_hz) and self.latest_state is not None:
                cur_pos = self.latest_state[:3]
                err = np.linalg.norm(cur_pos - np.array([hx, hy, hz]))
                if err < 0.025:
                    self.node.get_logger().info(f"Home alcanzado correctamente (error residual: {err*100:.1f} cm).")
                    break

        # 3-5. Respawn, asentamiento y observación fresca; con spawn_check se verifica el apoyo y se reintenta sin volver a HOME
        prereg = bool(options and "spawn_pose" in options)
        check = self.spawn_check_enabled and self.random_spawn
        rejections = 0
        spawn_dz = float("nan")
        spawn_tilt = float("nan")
        spawn_status = "ok" if check else "disabled"
        while True:
            self._respawn_settle_confirm()
            if not check:
                break
            obj_data = self._get_object_pose()
            if obj_data is None:
                self.node.get_logger().warn("spawn_check: sin pose del objeto para comprobar el apoyo; no se rechaza.")
                spawn_status = "no_pose"
                break
            ok, spawn_dz, spawn_tilt, reason = check_spawn_rest(
                obj_data[0], obj_data[1], self.spawn_rest_z_m, self.spawn_rest_quat_xyzw,
                self.spawn_tolerance_z, self.spawn_check_max_tilt_deg)
            if ok:
                break
            rejections += 1
            limit = 1 if prereg else self.spawn_check_max_retries
            self.node.get_logger().warn(
                f"spawn_check: objeto mal apoyado ({reason}) pose={self.current_spawn_pose} "
                f"dz={spawn_dz:+.3f} m tilt={spawn_tilt:.1f} deg | rechazo {rejections}")
            if rejections > limit:
                raise SpawnInvalidError(self.current_spawn_pose, spawn_dz, spawn_tilt, reason)
            if not prereg:
                self.current_spawn_pose = None        # pose NUEVA del muestreador en el reintento

        # Pre-llenar historial con la observación inicial confirmada
        init_img = self._format_image(self.latest_cv_img)
        init_state = self.latest_state.copy()
        for _ in range(self.n_obs_steps):
            self.obs_state_history.append(init_state)
            self.obs_image_history.append(init_img)

        spawn_pose = None if self.current_spawn_pose is None else tuple(float(v) for v in self.current_spawn_pose)
        return self._get_current_obs(), {
            "initial_obj_pos": self.initial_obj_pos,
            "spawn_pose": spawn_pose,
            "spawn_region": self.current_spawn_region,
            "spawn_rejections": rejections,
            "spawn_dz_m": spawn_dz,
            "spawn_tilt_deg": spawn_tilt,
            "spawn_check": spawn_status,
            **self._reset_diag,
        }

    def step(self, action_real: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """
        Ejecuta la acción en Isaac Sim de forma síncrona y calcula la recompensa alineada con la FSM.
        action_real: vector desnormalizado [9] -> [X, Y, Z, qx, qy, qz, qw, gripper, done_flag].
        """
        self.current_step += 1

        # 1. Enviar comando cinemático a pose_smoother -> IK
        target_msg = PoseStamped()
        target_msg.header.stamp = self.node.get_clock().now().to_msg()
        target_msg.header.frame_id = self.base_frame
        target_msg.pose.position.x = float(action_real[0])
        target_msg.pose.position.y = float(action_real[1])
        target_msg.pose.position.z = float(action_real[2])

        q = action_real[3:7]
        norm = np.linalg.norm(q)
        if norm > 1e-6:
            q = q / norm
        target_msg.pose.orientation.x = float(q[0])
        target_msg.pose.orientation.y = float(q[1])
        target_msg.pose.orientation.z = float(q[2])
        target_msg.pose.orientation.w = float(q[3])
        self.pose_pub.publish(target_msg)

        # 2. Enviar comando del Gripper
        cmd_gripper = float(action_real[7])
        # Binarizador de control
        binary_cmd = self.gripper_closed_pos if cmd_gripper <= self.gripper_closed_thresh else self.gripper_open_pos
        self.last_cmd_gripper_pos = binary_cmd
        grip_msg = Float64MultiArray()
        grip_msg.data = [binary_cmd]
        self.gripper_pub.publish(grip_msg)

        # 3. Esperar síncronamente nuevo frame de cámara y TF (Lockstep)
        if self.schedule.enabled and self.schedule.t_k is not None:
            self.schedule.begin_step(self.latest_stamp)
            arrived = self._wait_scheduled_image(time.time() + self.step_timeout_s)
        else:
            self._obs_event.clear()
            arrived = self._obs_event.wait(timeout=self.step_timeout_s)

        if not arrived:
            self.node.get_logger().warn("Timeout de simulación en step(): Isaac Sim no respondió a tiempo.")
            # Un timeout del simulador no es éxito ni fallo de la política: se trunca sin recompensa.
            return self._get_current_obs(), 0.0, False, True, {
                "timeout": True, "outcome": "sim_timeout", "task_success": False,
            }

        # Actualizar ventana rodante de observaciones
        cur_img = self._format_image(self.latest_cv_img)
        cur_state = self.latest_state.copy()
        obs_stamp = self.latest_stamp
        if self.schedule.enabled and self.schedule.t_k is not None:
            obs_dt_sim = self.schedule.commit(obs_stamp)
        else:
            obs_dt_sim = (obs_stamp - self.schedule.last_obs_stamp) if (
                obs_stamp is not None and self.schedule.last_obs_stamp is not None) else 0.0
            self.schedule.last_obs_stamp = obs_stamp
        self.obs_state_history.append(cur_state)
        self.obs_image_history.append(cur_img)
        if len(self.obs_state_history) > self.n_obs_steps:
            self.obs_state_history.pop(0)
            self.obs_image_history.pop(0)

        obs = self._get_current_obs()

        # 4. Calcular Recompensa FSM-Aligned con Pseudo-Sensor de Fuerza
        reward, terminated, info = self._compute_reward_and_termination(action_real, cur_state)
        truncated = (self.current_step >= self.max_episode_steps)
        if truncated and not terminated:
            info["outcome"] = "time_limit"

        info["obs_stamp"] = obs_stamp
        info["obs_dt_sim"] = obs_dt_sim
        info["schedule_reanchors"] = self.schedule.reanchors

        if terminated or truncated:
            self.last_episode_success = bool(info.get("task_success", False))

        self.prev_action_real = action_real.copy()
        return obs, reward, terminated, truncated, info

    def _check_object_termination(self, obj_pos: np.ndarray) -> Optional[str]:
        """
        Terminaciones por posición del objeto (umbral 0 = apagada). Devuelve "dropped",
        "out_of_workspace" o None. Requiere initial_obj_pos para decidir la caída.
        """
        if self.object_drop_z_threshold_m > 0.0 and self.initial_obj_pos is not None:
            if float(obj_pos[2]) < float(self.initial_obj_pos[2]) - self.object_drop_z_threshold_m:
                return "dropped"
        if self.workspace_max_radius_m > 0.0:
            if float(np.hypot(obj_pos[0], obj_pos[1])) > self.workspace_max_radius_m:
                return "out_of_workspace"
        return None

    def _compute_reward_and_termination(
        self, action_real: np.ndarray, current_state: np.ndarray
    ) -> Tuple[float, bool, Dict[str, Any]]:
        """
        Computa la función de recompensa por fases basada en la FSM de pickup_approximate.py.
        """
        ee_pos = current_state[:3]
        ee_quat = current_state[3:7]
        done_flag = float(action_real[8]) if len(action_real) >= 9 else 0.0

        obj_data = self._get_object_pose()
        if obj_data is not None:
            obj_pos, obj_quat = obj_data
        else:
            obj_pos = self.initial_obj_pos.copy()
            obj_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

        # 1. Hito 1: Aproximación en Embudo hacia (pick_target + hover_z) y proyección TCP
        # Proyección cinemática al Tool Center Point (TCP / Centro de contacto de las pinzas)
        qx, qy, qz, qw = ee_quat
        norm_q = np.linalg.norm([qx, qy, qz, qw])
        if norm_q > 1e-6:
            qx, qy, qz, qw = qx / norm_q, qy / norm_q, qz / norm_q, qw / norm_q

        vz_x = 2.0 * (qx * qz + qw * qy)
        vz_y = 2.0 * (qy * qz - qw * qx)
        vz_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        tcp_pos = ee_pos + np.array([vz_x, vz_y, vz_z], dtype=np.float32) * self.tcp_offset_z

        # Distancia real entre la superficie de contacto del gripper y el objeto
        dist_tcp_obj = float(np.linalg.norm(tcp_pos - obj_pos))
        dist_ee_obj = float(np.linalg.norm(ee_pos - obj_pos))

        p_hover = obj_pos + np.array([0.0, 0.0, self.tcp_offset_z + self.hover_z_offset], dtype=np.float32)
        dist_hover = float(np.linalg.norm(ee_pos - p_hover))
        r_approach = self.cfg.get("reward_approach_weight", 1.0) * np.exp(-dist_hover / self.cfg.get("reward_dist_sigma", 0.05))

        # 2. Hito 2: Alineación de Orientación
        dot_q = float(np.abs(np.dot(ee_quat, obj_quat)))
        r_orient = self.cfg.get("reward_orient_weight", 0.2) * (dot_q ** 2)

        # 3. Hito 3: Agarre Propioceptivo con Pseudo-Sensor de Fuerza + Elevación TF
        delta_z_obj = float(obj_pos[2] - self.initial_obj_pos[2])
        is_closing = (self.last_cmd_gripper_pos <= self.gripper_closed_thresh)
        is_stationary = (abs(self.gripper_velocity) < 0.0015)

        # En vuelo (elevación confirmada >= 8 cm) con pinza cerrada, el objeto está sostenido contra la gravedad
        if delta_z_obj >= self.lift_required_z and is_closing:
            is_clamped = True
        else:
            is_clamped = (self.pseudo_force >= self.pseudo_force_thresh) and is_closing and is_stationary

        r_grasp = 0.0
        if is_clamped:
            if delta_z_obj >= self.lift_required_z:
                # Agarre perfecto: compresión mecánica + elevación confirmada >= 8 cm
                r_grasp = self.cfg.get("reward_grasp_lifted_bonus", 5.0)
            else:
                # Contacto firme en la mesa antes de despegar
                r_grasp = self.cfg.get("reward_grasp_clamped_bonus", 1.0)
        elif is_closing and self.pseudo_force < 0.001:
            # Penalización por cerrar las pinzas al aire sin objeto
            r_grasp = self.cfg.get("reward_empty_grasp_penalty", -0.5)

        # 4. Hito 4: Transporte del Objeto al Destino (Home)
        # La pose esperada del cubo sostenido en Home considera el offset vertical de las pinzas
        expected_obj_target = self.target_pos - np.array([0.0, 0.0, self.tcp_offset_z], dtype=np.float32)
        dist_target = float(np.linalg.norm(obj_pos - expected_obj_target))
        dist_ee_home = float(np.linalg.norm(ee_pos - self.target_pos))

        r_transport = 0.0
        if is_clamped and (delta_z_obj >= self.lift_required_z):
            transport_sigma = self.cfg.get("reward_transport_sigma", 0.20)
            r_transport = self.cfg.get("reward_transport_weight", 2.0) * np.exp(-dist_target / transport_sigma)

        # 5. Hito 5: Auto-Stop Terminal o Conclusión Exitosa
        r_done = 0.0
        terminated = False
        task_success = False

        # Validación integral de tarea completada:
        # El objeto está aprisionado, fue elevado >= 8 cm y llegó a Home (error <= 8 cm en objeto o <= 6 cm en TCP)
        at_home = (dist_target < 0.08 or dist_ee_home < 0.06)
        if is_clamped and at_home and (delta_z_obj >= self.lift_required_z):
            task_success = True

        if done_flag >= self.done_threshold or task_success:
            if task_success:
                # ¡Éxito Total de la Tarea!
                time_bonus = self.cfg.get("reward_early_stop_bonus", 0.05) * max(0, self.max_episode_steps - self.current_step)
                r_done = self.cfg.get("reward_done_success_bonus", 20.0) + time_bonus
                terminated = True
                self.node.get_logger().info(f"[ÉXITO VALIDADO] ¡Tarea completada y validada en Home! (Paso {self.current_step}, Dist Obj: {dist_target*100:.1f}cm).")
            else:
                # Parada prematura en falso (señaló done sin haber completado el transporte)
                r_done = self.cfg.get("reward_false_done_penalty", -5.0)

        # 6. Penalización de Aceleración Brusca
        r_accel = 0.0
        if self.prev_action_real is not None:
            accel_sq = float(np.sum((action_real[:3] - self.prev_action_real[:3]) ** 2))
            r_accel = self.cfg.get("reward_accel_penalty", 0.005) * accel_sq

        r_dense = float(r_approach + r_orient + r_grasp + r_transport + r_done - r_accel)

        # 7. Terminaciones por objeto caído / fuera del espacio de trabajo (solo con TF disponible)
        outcome = None
        if task_success:
            outcome = "success"
        elif obj_data is not None:
            outcome = self._check_object_termination(obj_pos)
            if outcome is not None:
                terminated = True
                self.node.get_logger().info(
                    f"[FIN DE EPISODIO] {outcome} (paso {self.current_step}, obj={obj_pos.tolist()}).")

        if self.reward_mode == "sparse":
            # Señal done de la red solo se registra; la recompensa es 1 en éxito y 0 en lo demás
            total_reward = self.reward_success if task_success else 0.0
        else:
            total_reward = r_dense

        info = {
            "step": self.current_step,
            "dist_tcp_obj": dist_tcp_obj,
            "dist_ee_obj": dist_ee_obj,
            "dist_hover": dist_hover,
            "dist_target": dist_target,
            "dist_ee_home": dist_ee_home,
            "delta_z_obj": delta_z_obj,
            "pseudo_force": self.pseudo_force,
            "is_clamped": is_clamped,
            "done_flag": done_flag,
            "task_success": task_success,
            "terminated": terminated,
            "r_approach": r_approach,
            "r_orient": r_orient,
            "r_grasp": r_grasp,
            "r_transport": r_transport,
            "r_done": r_done,
            "r_dense": r_dense,
            "outcome": outcome,
        }
        return total_reward, terminated, info
