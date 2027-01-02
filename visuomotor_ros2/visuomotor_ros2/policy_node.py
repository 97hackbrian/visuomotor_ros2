from __future__ import annotations
# Tiempos de arranque: _T0 se toma antes de importar torch y el resto de dependencias pesadas
import time
_T0 = time.monotonic()

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from collections import deque
from sensor_msgs.msg import CameraInfo, Image, JointState
from visuomotor_msgs.msg import ActionChunk
from visuomotor_ros2.action_executors import ActionExecutor
import torch
import numpy as np
import cv_bridge
from geometry_msgs.msg import Pose, PointStamped
from std_msgs.msg import Float32, String
from std_srvs.srv import Trigger
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.executors import SingleThreadedExecutor
import tf2_ros
from tf2_ros import TransformException

# Import real policy
from visuomotor_core.geometry.pointcloud import (PointCloudParams, build_cloud_frame, empty_cloud, resize_depth,
                                                 scale_intrinsics)
from visuomotor_core.models.diffusion_policy import DiffusionPolicy
from pathlib import Path

def euler_to_quat(roll, pitch, yaw):
    qx = np.sin(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) - np.cos(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
    qy = np.cos(roll/2) * np.sin(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.cos(pitch/2) * np.sin(yaw/2)
    qz = np.cos(roll/2) * np.cos(pitch/2) * np.sin(yaw/2) - np.sin(roll/2) * np.sin(pitch/2) * np.cos(yaw/2)
    qw = np.cos(roll/2) * np.cos(pitch/2) * np.cos(yaw/2) + np.sin(roll/2) * np.sin(pitch/2) * np.sin(yaw/2)
    return [qx, qy, qz, qw]

class PolicyNode(Node):
    def __init__(self):
        super().__init__('policy_node')
        t_ctor = time.monotonic()
        t_imports = t_ctor - _T0          # fin de los imports del módulo (torch incluido) hasta entrar al constructor
        t_model = t_gpu = t_graph = 0.0
        self.cbg = ReentrantCallbackGroup()
        self.bridge = cv_bridge.CvBridge()
        
        self.declare_parameter('model_type', 'diffusion')
        self.declare_parameter('checkpoint_path', '')
        self.declare_parameter('inference_hz', 20.0)
        self.declare_parameter('camera_topic', '/rgb')
        self.declare_parameter('ee_frame', 'gripper_base_link')
        self.declare_parameter('base_frame', 'link_base')
        self.declare_parameter('num_inference_steps', 16)
        # CUDA Graphs: encoder + bucle DDIM en un grafo (mismo resultado, ~2x más rápido en la Jetson Orin Nano)
        self.declare_parameter('use_cuda_graph', False)
        self.declare_parameter('n_action_steps', 8)
        self.declare_parameter('use_temporal_ensemble', True)
        self.declare_parameter('temporal_ensemble_k', 0.01)
        self.declare_parameter('home_x', 0.25)
        self.declare_parameter('home_y', 0.0)
        self.declare_parameter('home_z', 0.40)
        self.declare_parameter('home_roll', 3.14159)
        self.declare_parameter('home_pitch', 0.0)
        self.declare_parameter('home_yaw', 0.0)
        self.declare_parameter('relative_coordinates', True)
        
        # --- Configuración de Sensores, Topics y TF ---
        self.declare_parameter('joint_states_topic', '/joint_states')
        self.declare_parameter('action_chunk_topic', 'policy/action_chunk')
        
        # --- Configuración de Preprocesamiento de Imagen ---
        self.declare_parameter('image_size', 256)
        
        # --- Configuración del Gripper ---
        self.declare_parameter('gripper_open_pos', 0.0)
        self.declare_parameter('gripper_closed_pos', -0.01)
        self.declare_parameter('gripper_binary_threshold', -0.001)
        self.declare_parameter('gripper_joint_name_pattern', 'gripper')
        
        # --- Configuración de Reset ---
        # Con reset_adaptive=True, reset_duration_s es el máximo y el RESET termina antes si el TCP medido está en HOME.
        self.declare_parameter('reset_duration_s', 5.0)
        self.declare_parameter('reset_adaptive', False)
        self.declare_parameter('reset_min_s', 0.5)
        self.declare_parameter('reset_pos_tol_m', 0.005)
        self.declare_parameter('reset_rot_tol_deg', 2.0)
        self.declare_parameter('reset_settle_s', 0.3)
        # 'auto': el primer episodio empieza solo al terminar el arranque. 'service': queda en IDLE hasta ~/start_episode.
        self.declare_parameter('episode_mode', 'auto')
        
        # --- Parámetros de Auto-Stop ---
        self.declare_parameter('enable_neural_auto_stop', True)
        self.declare_parameter('neural_auto_stop_threshold', 0.5)
        # Pasos de inferencia CONSECUTIVOS con la 9ª dimensión >= umbral antes de detener (1 = comportamiento histórico)
        self.declare_parameter('neural_auto_stop_patience_steps', 1)
        self.declare_parameter('enable_heuristic_auto_stop', False)
        self.declare_parameter('enable_auto_stop', True)  # Retrocompatibilidad / interruptor general
        self.declare_parameter('auto_stop_variance_threshold', 0.0000001)
        self.declare_parameter('auto_stop_patience_steps', 20)

        # Convención de signo del cuaternión (estado observado y acciones): 'auto' = la del checkpoint (config.json),
        # 'qw_positive' (histórica) o 'home' (dot(q, q_home) >= 0, continua con la garra hacia abajo).
        self.declare_parameter('quaternion_hemisphere', 'auto')
        # Redimensionado de la imagen: 'torchvision' (histórico: bilineal con antialias) o 'cv2_area'
        # (cv2.INTER_AREA, idéntico a vo_collector_node para datasets reales).
        self.declare_parameter('image_resize_method', 'torchvision')

        # --- Nube de puntos de entrada (5b): SOLO se usa si el checkpoint la declara (config.json: point_cloud_input) ---
        # La geometría (puntos, rango z, escala) sale del checkpoint; aquí solo los tópicos y el emparejamiento por sello.
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('depth_info_topic', '/camera/camera/aligned_depth_to_color/camera_info')
        self.declare_parameter('depth_match_tolerance_s', 0.02)   # máx. |sello color - sello profundidad|
        self.declare_parameter('depth_buffer_size', 10)           # profundidades recientes guardadas para emparejar
        self.declare_parameter('point_cloud_seed', -1)            # semilla del muestreo; -1 = aleatoria

        # --- Tool selector: ONLY used if the checkpoint has one (config.json: selector_tools) ---
        # Which tool to go to, by its name; "" = nothing asked for. It is read when an episode starts: in the middle of one it does not change.
        self.declare_parameter('tool', '')
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.current_gripper_state = 0.0
        joint_topic = self.get_parameter('joint_states_topic').value
        self.create_subscription(JointState, joint_topic, self._joint_cb, 10, callback_group=self.cbg)

        camera_topic = self.get_parameter('camera_topic').value
        self.create_subscription(Image, camera_topic, self._img_cb, 10, callback_group=self.cbg)
        
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        ckpt_path = self.get_parameter('checkpoint_path').value
        if ckpt_path:
            t_a = time.monotonic()
            self.policy = DiffusionPolicy.from_pretrained(Path(ckpt_path))
            t_model = time.monotonic() - t_a
            self.policy.diffusion.num_inference_steps = self.get_parameter('num_inference_steps').value
            
            # Sobreescribir el n_action_steps para controlar la reactividad (pasos ejecutados antes de replanificar)
            self.policy.config.n_action_steps = self.get_parameter('n_action_steps').value
            self.policy.config.use_temporal_ensemble = self.get_parameter('use_temporal_ensemble').value
            self.policy.config.temporal_ensemble_k = self.get_parameter('temporal_ensemble_k').value
            self.policy.reset() # Re-inicializar las colas con el nuevo tamaño
            
            t_a = time.monotonic()
            self.policy.eval()
            self.policy.to(self.device)
            t_gpu = time.monotonic() - t_a
            self.policy.reset()
            self.get_logger().info(f"Loaded {self.get_parameter('model_type').value} model from {ckpt_path}")
            if self.get_parameter('use_cuda_graph').value:
                t0 = time.perf_counter()
                t_a = time.monotonic()
                try:
                    ok = self.policy.enable_cuda_graph(batch_size=1)
                    self.get_logger().info(
                        f"CUDA Graph {'capturado' if ok else 'NO disponible (sin CUDA): inferencia normal'} "
                        f"({self.policy.diffusion.num_inference_steps} pasos DDIM, "
                        f"{(time.perf_counter() - t0) * 1000:.0f} ms)")
                except Exception as e:  # noqa: BLE001 - fail-safe: la política sigue en modo normal
                    self.policy.diffusion.disable_cuda_graph()
                    self.get_logger().warn(f"No se pudo capturar el CUDA Graph ({e}); inferencia normal.")
                t_graph = time.monotonic() - t_a
        else:
            self.policy = None
            self.get_logger().warn("No checkpoint_path provided. Running in dummy mode.")

        self._setup_point_cloud()
        self.tools = list(self.policy.config.selector_tools) if self.policy is not None else []
        self.selector = None
        problem = self._read_tool()
        if problem:
            raise ValueError(problem)
        self.q_mode, self.q_ref = self._resolve_quaternion_convention()
        self.last_valid_cmd_quat = None
        rep_mode = getattr(self.policy.config, 'action_representation', 'absolute') if self.policy is not None else '-'
        self.get_logger().info(f"Acción del checkpoint: {rep_mode} | cuaternión: {self.q_mode}"
                               + (f" ref={np.round(self.q_ref, 4).tolist()}" if self.q_ref is not None else ""))
        
        self.action_executor = ActionExecutor(self)
        chunk_topic = self.get_parameter('action_chunk_topic').value
        self.action_pub = self.create_publisher(ActionChunk, chunk_topic, 10)

        # --- Telemetría y Métricas en Tiempo Real (para rqt_plot) ---
        self.declare_parameter('enable_metrics_publish', True)
        self.declare_parameter('metrics_prefix', '/policy/metrics')
        self.enable_metrics = self.get_parameter('enable_metrics_publish').value
        prefix = self.get_parameter('metrics_prefix').value
        self.pub_done_flag = self.create_publisher(Float32, f'{prefix}/done_flag', 10)
        self.pub_done_threshold = self.create_publisher(Float32, f'{prefix}/done_threshold', 10)
        self.pub_gripper_cmd = self.create_publisher(Float32, f'{prefix}/gripper_cmd', 10)
        self.pub_gripper_state = self.create_publisher(Float32, f'{prefix}/gripper_state', 10)
        self.pub_tracking_error = self.create_publisher(Float32, f'{prefix}/tracking_error_xyz', 10)
        self.pub_tcp_speed = self.create_publisher(Float32, f'{prefix}/tcp_speed_m_s', 10)
        self.pub_action_variance = self.create_publisher(Float32, f'{prefix}/action_variance', 10)
        self.pub_dist_home = self.create_publisher(Float32, f'{prefix}/dist_to_home', 10)
        self.pub_tcp_cmd = self.create_publisher(PointStamped, f'{prefix}/tcp_cmd_xyz', 10)
        self.pub_tcp_actual = self.create_publisher(PointStamped, f'{prefix}/tcp_actual_xyz', 10)

        self.last_ee_pos = None
        self.last_pose_time = time.time()
        
        self.latest_img = None
        self.latest_state = None
        
        # State machine: IDLE (solo modo 'service') -> RESET -> INFERENCE -> DONE
        self.episode_mode = self.get_parameter('episode_mode').value
        if self.episode_mode not in ('auto', 'service'):
            raise ValueError(f"episode_mode inválido: {self.episode_mode!r} (auto|service)")
        self._tf_ok = False                    # el TF funcionó al menos una vez (antes solo se espera, no es un fallo)
        self.reset_start = None                # inicio del RESET del episodio (primer tick con imagen y estado)
        self.reset_in_tol_since = None
        self.episode_t0 = time.monotonic()     # inicio del episodio (start_episode o fin del arranque)
        self.first_action_logged = False
        state_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                               durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.episode_state_pub = self.create_publisher(String, '~/episode_state', state_qos)
        self.create_service(Trigger, '~/start_episode', self._start_episode_cb, callback_group=self.cbg)
        self.create_service(Trigger, '~/stop_episode', self._stop_episode_cb, callback_group=self.cbg)
        if self.episode_mode == 'service':
            self.state, self.episode_id = 'IDLE', 0
        else:
            self.state, self.episode_id = 'RESET', 1
        
        # Historial para detectar inactividad y hacer auto-stop
        self.action_history = []
        self.frozen_pose = None
        self.frozen_gripper = None
        self.done_trigger_value = None
        self.done_trigger_reason = ""
        self.done_streak = 0
        
        rate = self.get_parameter('inference_hz').value
        self.timer = self.create_timer(1.0 / rate, self._inference_step, callback_group=self.cbg)

        t_end = time.monotonic()
        self.episode_t0 = t_end
        self._publish_episode_state()
        self.get_logger().info(f"Arranque: imports {t_imports:.1f} s | modelo {t_model:.1f} s | GPU {t_gpu:.1f} s | "
                               f"CUDA Graph {t_graph:.1f} s | total {t_end - _T0:.1f} s")
        if self.episode_mode == 'service':
            self.get_logger().info("Servidor de política listo (episode_mode=service): esperando ~/start_episode")

    def _setup_point_cloud(self):
        """Prepara la nube de entrada (5b) si el checkpoint la usa; si no, no se suscribe a nada nuevo."""
        self.use_point_cloud = self.policy is not None and bool(self.policy.config.point_cloud_input)
        self._depth_buffer = deque(maxlen=int(self.get_parameter('depth_buffer_size').value))
        self._cloud_k256 = None
        self.latest_img_stamp = None
        if not self.use_point_cloud:
            return
        size = int(self.get_parameter('image_size').value)
        if size != 256:
            raise ValueError(f"La nube de puntos exige image_size = 256 (la profundidad se reduce a 256 x 256); got {size}")
        self.cloud_params = PointCloudParams.from_config(self.policy.config)
        seed = int(self.get_parameter('point_cloud_seed').value)
        self._cloud_rng = np.random.default_rng(seed if seed >= 0 else None)
        self.create_subscription(Image, self.get_parameter('depth_topic').value, self._depth_cb, 10,
                                 callback_group=self.cbg)
        self.create_subscription(CameraInfo, self.get_parameter('depth_info_topic').value, self._depth_info_cb, 10,
                                 callback_group=self.cbg)
        self.get_logger().info(f"Nube de puntos de entrada activa: {self.cloud_params} | "
                               f"{self.get_parameter('depth_topic').value}")

    def _depth_info_cb(self, msg):
        """K de la profundidad alineada llevada a la imagen de 256 x 256 (misma convención que el dataset)."""
        if self._cloud_k256 is None:
            self._cloud_k256 = scale_intrinsics(msg.k, msg.width, msg.height, int(self.get_parameter('image_size').value))

    def _depth_cb(self, msg):
        """Guarda la profundidad (uint16 mm) reducida a 256 x 256 con la función del armado del dataset."""
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        if depth.dtype != np.uint16:
            self.get_logger().warn(f"Profundidad con tipo {depth.dtype}, se esperaba uint16 (16UC1, mm).",
                                   throttle_duration_sec=2.0)
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self._depth_buffer.append((stamp, resize_depth(depth, int(self.get_parameter('image_size').value))))

    def _matched_depth(self):
        """Profundidad cuyo sello está a <= ``depth_match_tolerance_s`` del de la imagen actual, o None."""
        if self.latest_img_stamp is None or not self._depth_buffer:
            return None
        stamp, depth = min(list(self._depth_buffer), key=lambda e: abs(e[0] - self.latest_img_stamp))
        if abs(stamp - self.latest_img_stamp) > float(self.get_parameter('depth_match_tolerance_s').value):
            return None
        return depth

    def _cloud_observation(self):
        """Nube del cuadro actual como tensores ``([1, N, 3], [1, N])``. Sin profundidad o sin K: nube vacía (indicador 0)."""
        depth = self._matched_depth()
        if depth is None or self._cloud_k256 is None:
            self.get_logger().warn("Sin profundidad emparejada con la imagen o sin camera_info: la política sigue "
                                   "sin nube (indicador 0).", throttle_duration_sec=1.0)
            points, valid = empty_cloud(self.cloud_params.n_points)
        else:
            points, valid = build_cloud_frame(depth, self._cloud_k256, self.cloud_params, self._cloud_rng)
        return (torch.from_numpy(points)[None].to(self.device), torch.from_numpy(valid)[None].to(self.device))

    def _publish_episode_state(self):
        self.episode_state_pub.publish(String(data=f"{self.state} {self.episode_id}"))

    def _set_state(self, state):
        self.state = state
        self._publish_episode_state()

    def _start_episode_cb(self, request, response):
        if self.state not in ('IDLE', 'DONE'):
            response.success = False
            response.message = f"episodio {self.episode_id} en curso ({self.state}); usar ~/stop_episode"
            return response
        problem = self._read_tool()
        if problem:
            response.success = False
            response.message = problem
            return response
        if self.policy is not None:
            self.policy.reset()          # vacía colas y ensemble; no toca el CUDA Graph
        self.done_streak = 0
        self.frozen_pose = None
        self.frozen_gripper = None
        self.done_trigger_value = None
        self.done_trigger_reason = ""
        self.action_history = []
        self.last_valid_cmd_quat = None
        self.last_ee_pos = None
        self.last_pose_time = time.time()
        self.latest_img = None           # el episodio espera una imagen y un TF nuevos: nunca usa datos del anterior
        self.latest_img_stamp = None
        self._depth_buffer.clear()
        self.latest_state = None
        self.episode_id += 1
        self.reset_start = None
        self.reset_in_tol_since = None
        self.first_action_logged = False
        self.episode_t0 = time.monotonic()
        self._set_state('RESET')
        self.get_logger().info(f"Episodio {self.episode_id} iniciado")
        response.success = True
        response.message = f"episodio {self.episode_id}: RESET"
        return response

    def _read_tool(self):
        """Takes the ``tool`` parameter for the episode that starts. Returns what is wrong with it, or None."""
        tool = str(self.get_parameter('tool').value)
        if not self.tools:
            if tool:
                self.get_logger().warn(f"tool '{tool}' ignored: this checkpoint has no selector, it goes to whatever it has learned")
            return None
        if tool and tool not in self.tools:
            return f"tool '{tool}' is not one of those this checkpoint knows: {self.tools}"
        self.selector = {"observation.selector": self.policy.selector_for(tool, device=self.device)}
        self.get_logger().info(f"Tool asked for: {tool or 'none (empty selector)'}")
        return None

    def _stop_episode_cb(self, request, response):
        prev = self.state
        self._set_state('IDLE')
        self.get_logger().info(f"Episodio {self.episode_id} detenido")
        response.success = True
        response.message = f"episodio {self.episode_id} detenido (estaba en {prev})"
        return response

    def _home_quat(self):
        q = np.asarray(euler_to_quat(self.get_parameter('home_roll').value, self.get_parameter('home_pitch').value,
                                     self.get_parameter('home_yaw').value), dtype=np.float64)
        return q / np.linalg.norm(q)

    def _home_error(self):
        """(error de posición en m, error angular geodésico en grados) del TCP medido frente a HOME."""
        home = np.array([self.get_parameter('home_x').value, self.get_parameter('home_y').value,
                         self.get_parameter('home_z').value], dtype=np.float64)
        pos_err = float(np.linalg.norm(np.asarray(self.latest_state[:3], dtype=np.float64) - home))
        q = np.asarray(self.latest_state[3:7], dtype=np.float64)
        q = q / max(float(np.linalg.norm(q)), 1e-9)
        ang = float(np.degrees(2.0 * np.arccos(min(1.0, abs(float(q @ self._home_quat()))))))
        return pos_err, ang

    def _reset_status(self, elapsed, now):
        """(terminó, motivo, (err_pos, err_ang) o None) del RESET del episodio."""
        max_s = self.get_parameter('reset_duration_s').value
        if not self.get_parameter('reset_adaptive').value:
            return elapsed >= max_s, 'tiempo fijo', None
        pos_err, ang_err = self._home_error()
        if (pos_err <= self.get_parameter('reset_pos_tol_m').value
                and ang_err <= self.get_parameter('reset_rot_tol_deg').value):
            if self.reset_in_tol_since is None:
                self.reset_in_tol_since = now
        else:
            self.reset_in_tol_since = None
        if (elapsed >= self.get_parameter('reset_min_s').value and self.reset_in_tol_since is not None
                and now - self.reset_in_tol_since >= self.get_parameter('reset_settle_s').value):
            return True, 'en HOME', (pos_err, ang_err)
        return elapsed >= max_s, 'tiempo máximo', (pos_err, ang_err)

    def _resolve_quaternion_convention(self):
        """Convención de signo del cuaternión: la del checkpoint ('auto') o la forzada por YAML (con aviso)."""
        requested = self.get_parameter('quaternion_hemisphere').value
        ckpt_mode = getattr(self.policy.config, 'quaternion_hemisphere', 'qw_positive') if self.policy is not None else 'qw_positive'
        ckpt_ref = getattr(self.policy.config, 'quaternion_reference', None) if self.policy is not None else None
        mode = ckpt_mode if requested == 'auto' else requested
        if mode not in ('qw_positive', 'home'):
            raise ValueError(f"quaternion_hemisphere inválido: {requested!r}")
        if self.policy is not None and requested != 'auto' and requested != ckpt_mode:
            # fallar en vez de advertir: con la garra hacia abajo el estado quedaría fuera de distribución
            raise RuntimeError(f"quaternion_hemisphere={requested} difiere del checkpoint ({ckpt_mode}); "
                               "usar 'auto' o reentrenar con la convención deseada.")
        if mode != 'home':
            return mode, None
        yaml_ref = np.array(euler_to_quat(self.get_parameter('home_roll').value, self.get_parameter('home_pitch').value,
                                          self.get_parameter('home_yaw').value), dtype=np.float64)
        yaml_ref /= np.linalg.norm(yaml_ref)
        if ckpt_ref is None:
            return mode, yaml_ref
        ref = np.asarray(ckpt_ref, dtype=np.float64)
        ref /= np.linalg.norm(ref)
        ang = np.degrees(2.0 * np.arccos(min(1.0, abs(float(ref @ yaml_ref)))))
        if ang > 2.0:
            self.get_logger().warn(f"El HOME del YAML difiere {ang:.1f}° del HOME con que se entrenó el checkpoint.")
        return mode, ref

    def _canonical_quat(self, q):
        """Normaliza y fija el signo según la convención; ``None`` si la norma es ~0."""
        q = np.asarray(q, dtype=np.float64)
        n = float(np.linalg.norm(q))
        if n < 1e-6:
            return None
        q = q / n
        if self.q_mode == 'home' and self.q_ref is not None:
            return -q if float(q @ self.q_ref) < 0.0 else q
        return -q if q[3] < 0.0 else q

    def _joint_cb(self, msg):
        try:
            pattern = self.get_parameter('gripper_joint_name_pattern').value
            for name, pos in zip(msg.name, msg.position):
                if pattern in name:
                    self.current_gripper_state = float(pos)
                    break
        except Exception:
            pass

    def _img_cb(self, msg):
        cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        try:
            ee_frame = self.get_parameter('ee_frame').value
            base_frame = self.get_parameter('base_frame').value
            t = self.tf_buffer.lookup_transform(base_frame, ee_frame, rclpy.time.Time())
            
            # Cuaternión normalizado con la convención de signo del checkpoint (quaternion_hemisphere)
            q = self._canonical_quat([t.transform.rotation.x, t.transform.rotation.y,
                                      t.transform.rotation.z, t.transform.rotation.w])
            if q is None:
                self.get_logger().warn("Cuaternión de TF con norma ~0; se descarta la observación.",
                                       throttle_duration_sec=2.0)
                return
            qx, qy, qz, qw = (float(v) for v in q)

            ee_pose = np.array([
                t.transform.translation.x,
                t.transform.translation.y,
                t.transform.translation.z,
                qx,
                qy,
                qz,
                qw,
                self.current_gripper_state
            ], dtype=np.float32)
            
            
            self.latest_img = cv_img
            self.latest_img_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.latest_state = ee_pose
                
            self._tf_ok = True

        except TransformException as e:
            if not self._tf_ok:
                self.get_logger().info("Esperando TF base→ee...", throttle_duration_sec=2.0)
            else:
                self.get_logger().warn(f"TF Error en la inferencia: {e}", throttle_duration_sec=2.0)
        
    def _inference_step(self):
        if self.state == 'IDLE':
            return                       # sin episodio activo no se publica nada (ni acciones ni telemetría)
        if self.latest_img is None or self.latest_state is None:
            self.get_logger().info("Esperando imagen y tf para inferir...", throttle_duration_sec=2.0)
            return
            
        if self.state == 'RESET':
            now = time.monotonic()
            if self.reset_start is None:     # el reloj del RESET parte con la primera imagen y estado disponibles
                self.reset_start = now
                self.reset_in_tol_since = None
            elapsed = now - self.reset_start
            reset_done, reset_reason, home_err = self._reset_status(elapsed, now)
            if not reset_done:
                hx = self.get_parameter('home_x').value
                hy = self.get_parameter('home_y').value
                hz = self.get_parameter('home_z').value
                self.get_logger().info(f"Yendo a posicion inicial [{hx:.2f}, {hy:.2f}, {hz:.2f}]...", throttle_duration_sec=1.0)
                msg = ActionChunk()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = self.get_parameter("base_frame").value
                p = Pose()
                p.position.x = hx
                p.position.y = hy
                p.position.z = hz
                
                # Orientación inicial desde los parámetros YAML
                r = self.get_parameter('home_roll').value
                p_pitch = self.get_parameter('home_pitch').value
                y = self.get_parameter('home_yaw').value
                home_q = euler_to_quat(r, p_pitch, y)
                
                p.orientation.x = float(home_q[0])
                p.orientation.y = float(home_q[1])
                p.orientation.z = float(home_q[2])
                p.orientation.w = float(home_q[3])
                
                msg.poses.append(p)
                msg.gripper_states.append(self.get_parameter('gripper_open_pos').value)
                
                self.action_pub.publish(msg)
                self.action_executor.execute(msg)
                return
            else:
                self.get_logger().info(
                    "RESET finalizado. ¡Cediendo el control a la Red Neuronal (Diffusion Policy)! "
                    f"(episodio {self.episode_id}, {elapsed:.2f} s, motivo: {reset_reason})")
                if reset_reason == 'tiempo máximo' and home_err is not None:
                    self.get_logger().warn(
                        f"RESET: no se llegó a HOME en {elapsed:.2f} s (error {home_err[0] * 1000:.1f} mm, "
                        f"{home_err[1]:.1f}°); se sigue a INFERENCE.")
                self._set_state('INFERENCE')
                
        if self.state == 'DONE':
            if self.frozen_pose is not None:
                msg = ActionChunk()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = self.get_parameter("base_frame").value
                msg.poses.append(self.frozen_pose)
                msg.gripper_states.append(self.frozen_gripper)
                self.action_pub.publish(msg)
                self.action_executor.execute(msg)
                trigger_info = f" ({self.done_trigger_reason})" if self.done_trigger_reason else ""
                self.get_logger().info(f"Tarea completada (Auto-Stop){trigger_info}. Manteniendo posición fija.", throttle_duration_sec=2.0)
                
                # Publicar telemetría constante en estado DONE
                if self.enable_metrics:
                    dummy_act = np.zeros(9, dtype=np.float32)
                    dummy_act[8] = float(self.done_trigger_value) if self.done_trigger_value is not None else 1.0
                    self._publish_telemetry(self.frozen_pose, dummy_act, self.frozen_gripper, self.get_parameter('neural_auto_stop_threshold').value, variance=0.0)
            return

        if self.policy is not None:
            import torchvision.transforms as transforms
            # Prepare image tensor (1, C, H, W)
            img_size = self.get_parameter('image_size').value
            if self.get_parameter('image_resize_method').value == 'cv2_area':
                import cv2
                img_np = self.latest_img
                if img_np.shape[:2] != (img_size, img_size):
                    img_np = cv2.resize(img_np, (img_size, img_size), interpolation=cv2.INTER_AREA)
                img_tensor = torch.from_numpy(np.ascontiguousarray(img_np)).to(torch.float32).permute(2, 0, 1) / 255.0
            else:
                img_tensor = torch.from_numpy(self.latest_img).to(torch.float32).permute(2, 0, 1) / 255.0
                img_tensor = transforms.Resize((img_size, img_size), antialias=True)(img_tensor)
            img_tensor = img_tensor.to(self.device, non_blocking=True).unsqueeze(0)
            
            # Prepare state tensor (1, dim)
            state_data = self.latest_state.copy()
            if self.get_parameter('relative_coordinates').value:
                home_pos = np.array([
                    self.get_parameter('home_x').value,
                    self.get_parameter('home_y').value,
                    self.get_parameter('home_z').value
                ], dtype=np.float32)
                self.home_pos = home_pos
                state_data[:3] -= home_pos

            state_tensor = torch.from_numpy(state_data).to(torch.float32).to(self.device).unsqueeze(0)
            
            observation = {
                "observation.state": state_tensor,
                "observation.image": img_tensor,
            }
            
            if self.use_point_cloud:
                observation["observation.points"], observation["observation.points_valid"] = self._cloud_observation()
            if self.selector is not None:
                observation.update(self.selector)

            with torch.inference_mode():
                action_output = self.policy.select_action(observation)
                action_np = action_output.squeeze().cpu().numpy()
                
            # Si se usan coordenadas relativas (Modo UMI / Delta-Home), re-proyectar traslación a coordenadas absolutas de base_frame
            if self.get_parameter('relative_coordinates').value:
                home_pos = np.array([
                    self.get_parameter('home_x').value,
                    self.get_parameter('home_y').value,
                    self.get_parameter('home_z').value
                ], dtype=np.float32)
                self.home_pos = home_pos
                if action_np.ndim == 1:
                    action_np[:3] += home_pos
                else:
                    action_np[:, :3] += home_pos

            msg = ActionChunk()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.get_parameter("base_frame").value
            
            # Soporte unificado para predicción escalar 1D [dim] o chunk 2D [H, dim]
            actions_list = action_np if action_np.ndim == 2 else [action_np]
            first_act = actions_list[0]
            
            gripper_open = self.get_parameter('gripper_open_pos').value
            gripper_closed = self.get_parameter('gripper_closed_pos').value
            gripper_thresh = self.get_parameter('gripper_binary_threshold').value

            for act in actions_list:
                p_step = Pose()
                p_step.position.x = float(act[0])
                p_step.position.y = float(act[1])
                p_step.position.z = float(act[2])
                
                if len(act) >= 7:
                    # Cuaternión predicho normalizado con la convención del checkpoint. Si la norma colapsa (p. ej.
                    # promedio de orientaciones contradictorias) se mantiene la última orientación válida o la medida,
                    # nunca la identidad (garra hacia arriba).
                    q_cmd = self._canonical_quat(act[3:7])
                    if q_cmd is not None:
                        self.last_valid_cmd_quat = q_cmd
                    elif self.last_valid_cmd_quat is not None:
                        q_cmd = self.last_valid_cmd_quat
                    else:
                        q_cmd = np.asarray(self.latest_state[3:7], dtype=np.float64)
                    p_step.orientation.x, p_step.orientation.y, p_step.orientation.z, p_step.orientation.w = (
                        float(v) for v in q_cmd)
                msg.poses.append(p_step)

                # Binarizador de Inferencia por paso
                if len(act) >= 8:
                    raw_g = float(act[7])
                    bin_g = gripper_closed if raw_g <= gripper_thresh else raw_g
                    msg.gripper_states.append(bin_g)
                else:
                    msg.gripper_states.append(gripper_open)
                
            self.action_pub.publish(msg)
            self.action_executor.execute(msg)
            if not self.first_action_logged:
                self.first_action_logged = True
                self.get_logger().info(f"Primera acción del episodio {self.episode_id} a "
                                       f"{time.monotonic() - self.episode_t0:.2f} s de su inicio")
            
            p = msg.poses[0]
            raw_gripper = float(first_act[7]) if len(first_act) >= 8 else gripper_open
            binary_gripper = msg.gripper_states[0]
            gripper_val = binary_gripper
            gripper_str = "CERRADO" if gripper_val <= gripper_thresh else "ABIERTO"
            
            # --- Lógica de Auto-Stop Separada (Neuronal y Heurística) ---
            # 1. Chequeo por Bandera Neuronal Explícita (Dimensión 9)
            neural_stop_active = self.get_parameter('enable_neural_auto_stop').value and self.get_parameter('enable_auto_stop').value
            neural_threshold = self.get_parameter('neural_auto_stop_threshold').value
            
            done_flag = None
            if len(first_act) >= 9:
                done_flag = float(first_act[8])
                self.done_streak = self.done_streak + 1 if done_flag >= neural_threshold else 0
                patience = max(1, int(self.get_parameter('neural_auto_stop_patience_steps').value))
                if neural_stop_active and self.done_streak >= patience:
                    self.done_trigger_value = done_flag
                    self.done_trigger_reason = f"Neuronal: 9na dim = {done_flag:.4f} >= umbral {neural_threshold:.2f}"
                    self.get_logger().info(
                        f"¡Auto-Stop Neuronal Activado! La red predijo FIN DE TAREA "
                        f"(Valor de 9na dimensión: {done_flag:.4f} >= umbral: {neural_threshold:.2f}) "
                        f"(episodio {self.episode_id})."
                    )
                    self._set_state('DONE')
                    self.frozen_pose = p
                    self.frozen_gripper = gripper_val
                    return

            # 2. Chequeo por Heurística de Varianza (Inactividad física)
            if self.get_parameter('enable_heuristic_auto_stop').value:
                # Guardar solo la posición 3D (X, Y, Z)
                pos_array = np.array([p.position.x, p.position.y, p.position.z])
                self.action_history.append(pos_array)
                
                patience = self.get_parameter('auto_stop_patience_steps').value
                if len(self.action_history) > patience:
                    self.action_history.pop(0)
                    
                    history_np = np.array(self.action_history)
                    variance = np.max(np.var(history_np, axis=0))
                    
                    if variance < self.get_parameter('auto_stop_variance_threshold').value:
                        self.done_trigger_value = done_flag
                        dim9_text = f" | 9na dim: {done_flag:.4f}" if done_flag is not None else ""
                        self.done_trigger_reason = f"Heurístico: varianza = {variance:.6f}{dim9_text}"
                        self.get_logger().info(
                            f"¡Auto-Stop Heurístico Activado! Varianza por debajo del umbral ({variance:.6f}){dim9_text}."
                        )
                        self._set_state('DONE')
                        self.frozen_pose = p
                        self.frozen_gripper = gripper_val
                        return
                        
            # Publicar telemetría en tiempo real para rqt_plot
            var_val = variance if 'variance' in locals() else None
            self._publish_telemetry(p, first_act, binary_gripper, neural_threshold, variance=var_val)

            # Log periódico (1 Hz) mostrando acciones, gripper y estado de la última dimensión
            log_msg = f"[IA] Accion: X={p.position.x:.3f} Y={p.position.y:.3f} Z={p.position.z:.3f} | Gripper: {raw_gripper:.7f} ({gripper_str})"
            if done_flag is not None:
                if neural_stop_active:
                    status_str = "ALCANZADO" if done_flag >= neural_threshold else "No alcanzado"
                    log_msg += f" | Dim 9 (Done): {done_flag:.4f} [Umbral: {neural_threshold:.2f} -> {status_str}]"
                else:
                    log_msg += f" | Dim 9 (Done): {done_flag:.4f} (Auto-Stop OFF)"
            elif len(action_np) > 0 and len(action_np) != 8:
                log_msg += f" | Ultima Dim ({len(action_np)}): {float(action_np[-1]):.4f}"
                
            self.get_logger().info(log_msg, throttle_duration_sec=1.0)

    def _publish_telemetry(self, target_pose, action_np, gripper_cmd, neural_threshold, variance=None):
        """Publica métricas escalares y poses en tópicos de ROS 2 para monitoreo con rqt_plot."""
        if not self.enable_metrics:
            return

        done_val = float(action_np[8]) if len(action_np) >= 9 else 0.0
        self.pub_done_flag.publish(Float32(data=done_val))
        self.pub_done_threshold.publish(Float32(data=float(neural_threshold)))
        self.pub_gripper_cmd.publish(Float32(data=float(gripper_cmd)))
        self.pub_gripper_state.publish(Float32(data=float(self.current_gripper_state)))

        if variance is not None:
            self.pub_action_variance.publish(Float32(data=float(variance)))

        if self.latest_state is not None:
            actual_pos = self.latest_state[:3]
            cmd_pos = np.array([target_pose.position.x, target_pose.position.y, target_pose.position.z])
            err = float(np.linalg.norm(cmd_pos - actual_pos))
            self.pub_tracking_error.publish(Float32(data=err))

            now_t = time.time()
            if self.last_ee_pos is not None:
                dt = max(now_t - self.last_pose_time, 1e-4)
                spd = float(np.linalg.norm(actual_pos - self.last_ee_pos) / dt)
                self.pub_tcp_speed.publish(Float32(data=spd))
            self.last_ee_pos = actual_pos.copy()
            self.last_pose_time = now_t

            hx = self.get_parameter('home_x').value
            hy = self.get_parameter('home_y').value
            hz = self.get_parameter('home_z').value
            dist_h = float(np.linalg.norm(actual_pos - np.array([hx, hy, hz])))
            self.pub_dist_home.publish(Float32(data=dist_h))

            now_msg = self.get_clock().now().to_msg()
            frame_id = self.get_parameter('base_frame').value

            ps_cmd = PointStamped()
            ps_cmd.header.stamp = now_msg
            ps_cmd.header.frame_id = frame_id
            ps_cmd.point.x, ps_cmd.point.y, ps_cmd.point.z = float(cmd_pos[0]), float(cmd_pos[1]), float(cmd_pos[2])
            self.pub_tcp_cmd.publish(ps_cmd)

            ps_act = PointStamped()
            ps_act.header.stamp = now_msg
            ps_act.header.frame_id = frame_id
            ps_act.point.x, ps_act.point.y, ps_act.point.z = float(actual_pos[0]), float(actual_pos[1]), float(actual_pos[2])
            self.pub_tcp_actual.publish(ps_act)


def main(args=None):
    rclpy.init(args=args)
    node = PolicyNode()
    # Un solo hilo: los servicios start/stop nunca corren a la vez que el timer de inferencia
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

if __name__ == '__main__':
    main()
