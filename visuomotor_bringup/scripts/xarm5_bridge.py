#!/usr/bin/env python3
"""Puente seguro entre la política visuomotora y el xArm5 real (driver ``xarm_api`` de UFACTORY).

Flujo de datos::

    policy_node --(target_frame_raw)--> pose_smoother --(target_frame)--> xarm5_bridge
        --> /<hw_ns>/set_servo_cartesian   (modo 1, servo cartesiano)
    policy_node --(/position_controller/commands)--> xarm5_bridge
        --> acción xarm_gripper/gripper_action (gripper xArm)  |  /<hw_ns>/set_vacuum_gripper (ventosa)
    /<hw_ns>/robot_states  --> TF  base_frame -> tcp_frame        (estado para la política)
    /<hw_ns>/joint_states  --> /visuomotor/gripper_joint_states   (apertura en la escala de la política)

Seguridad:
* Arranca DESARMADO: no envía movimiento hasta llamar a ``~/arm`` (std_srvs/Trigger).
* ``dry_run: true`` nunca llama a servicios de movimiento ni de gripper (solo publica ``~/command_preview``).
* Caja de trabajo + límites radiales, yaw acotado sin cruzar ±pi, límite de velocidad lineal/angular,
  rechazo de objetivos lejanos o no finitos, watchdog de objetivo y de respuesta del controlador,
  desarme automático si el controlador reporta error, se pierde su estado o fallan llamadas seguidas.
* Free-Drive (modo 2 del controlador, "Manual Mode", brazo movible a mano con compensación de gravedad):
  APAGADO por defecto (``free_drive_enabled``). ``~/free_drive_on`` solo con el puente DESARMADO y fuera de dry-run,
  y exige haber medido la carga del TCP (``free_drive_payload_measured``). Un vigilante sale del modo si falta el
  latido, hay error del controlador, el robot deja el modo manual, se supera la duración máxima o una junta se
  acerca a su límite. ``~/arm`` y los movimientos a HOME se rechazan mientras está activo.

Gripper xArm: se usa la ACCIÓN ``GripperCommand`` (no el servicio ``set_gripper_position``) porque el driver solo
publica la posición del gripper de forma continua con firmware >= 2.7.101; la acción la publica durante el
movimiento con cualquier firmware (es la interfaz que ya se usó con este brazo en xarm_examples/Nodo_gripper.py).

Todos los valores numéricos, tópicos y nombres se leen de
``visuomotor_bringup/config/xarm5/xarm5_real_params.yaml``.
"""

from __future__ import annotations

import gc
import math
import os
import sys
import threading
import time
from collections import deque
from typing import Optional

import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Empty, Float64MultiArray, String
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from visuomotor_bringup import self_collision
from visuomotor_bringup.xarm5_interface import (
    GRIPPER_TYPES,
    ORIENTATION_MODES,
    GripperBinarizer,
    ReachLimit,
    WorkspaceLimits,
    arm_azimuth,
    arm_plane_params,
    arm_plane_quat,
    brake_report,
    clamp_to_workspace,
    clamp_yaw,
    clamp_yaw_near,
    continuous_rpy,
    joints_near_limits,
    from_robot_pose,
    gripper_known_state,
    home_blocked_reason,
    is_finite_pose,
    limit_angle_step,
    limit_step,
    linear_map,
    parse_blocked_homes,
    project_arm_plane,
    project_orientation,
    quat_to_rpy,
    rpy_to_quat,
    to_servo_pose,
)

try:  # xarm_msgs / control_msgs solo existen donde está compilado el driver (imagen Jetson)
    from control_msgs.action import GripperCommand
    from xarm_msgs.msg import RobotMsg
    from xarm_msgs.srv import Call, GetInt16, MoveCartesian, MoveJoint, SetFloat32, SetFloat32List, SetInt16, SetInt16ById
    from xarm_msgs.srv import SetTcpLoad, VacuumGripperCtrl
    _XARM_MSGS_ERROR = None
except ImportError as exc:  # pragma: no cover - depende del entorno
    _XARM_MSGS_ERROR = exc

XARM_MODE_POSITION = 0
XARM_MODE_SERVO = 1
XARM_MODE_TEACH_JOINT = 2  # Free-Drive: modo manual con compensación de gravedad
XARM_STATE_READY = 0
MOTION_ENABLE_ALL_JOINTS = 8


class XArm5Bridge(Node):
    def __init__(self):
        super().__init__("xarm5_bridge")
        if _XARM_MSGS_ERROR is not None:
            raise RuntimeError(
                f"No se pudo importar xarm_msgs/control_msgs ({_XARM_MSGS_ERROR}). "
                "Compila xarm_ros2 (rama humble) y control_msgs en el workspace."
            )
        # Con use_sim_time (gemelo en Isaac Sim) los plazos, límites y esperas van con /clock; con el robot, con el reloj del sistema
        self._sim_time = bool(self.get_parameter("use_sim_time").value)
        self._declare_parameters()
        self._read_parameters()

        self._lock = threading.Lock()
        self._armed = False
        self._cmd_xyz: Optional[np.ndarray] = None
        self._cmd_rpy: Optional[list] = None
        self._target: Optional[PoseStamped] = None
        self._target_time = 0.0
        self._measured_xyz: Optional[np.ndarray] = None
        self._measured_rpy: Optional[tuple] = None
        self._robot_state_time = 0.0
        self._robot_err = 0
        self._robot_warn = 0
        self._robot_mode = -1
        self._robot_state = -1
        self._mt_brake = 0
        self._mt_able = 0
        self._joints: Optional[list] = None
        self._cmd_q: Optional[list] = None       # juntas de la última orden (self_collision.py)
        self._ik_ms = deque(maxlen=900)          # lo que tarda la cinemática en cada uno de los últimos ciclos (30 s)
        self._ik_note = ""
        self._last_ik_time, self._watch = 0.0, 0
        self._last_moving_time = self._time()  # último reporte con state == 1 (en movimiento)
        self._servo_pending = False
        self._servo_sent_time = 0.0
        self._servo_seq = 0
        self._last_cmd_time = 0.0
        self._consecutive_failures = 0
        self._gripper = GripperBinarizer(self.gripper_close_threshold, self.gripper_hysteresis)
        self._gripper_closed_cmd = False
        self._gripper_real_pos: Optional[float] = None
        self._gripper_goal_handle = None
        self._last_gripper_send = 0.0
        self._free_drive = False
        self._free_drive_since = 0.0
        self._free_drive_last_hb = 0.0
        self._free_drive_exit_reason = ""
        self._free_drive_retry_at = 0.0  # no reintentar la vuelta a modo posición antes de este instante

        # Grupos: el control y la publicación de estado van separados para que una llamada bloqueante
        # (p. ej. al desarmar) no detenga la TF que necesita la política.
        self._cb_ctrl = MutuallyExclusiveCallbackGroup()
        self._cb_state = MutuallyExclusiveCallbackGroup()
        self._cb_io = ReentrantCallbackGroup()
        self._cb_srv = MutuallyExclusiveCallbackGroup()

        ns = "/" + self.hw_ns.strip("/") if self.hw_ns.strip("/") else ""
        mk = lambda srv_type, name: self.create_client(srv_type, f"{ns}/{name}", callback_group=self._cb_io)
        self._cli_motion_enable = mk(SetInt16ById, "motion_enable")
        self._cli_set_mode = mk(SetInt16, "set_mode")
        self._cli_set_state = mk(SetInt16, "set_state")
        self._cli_clean_error = mk(Call, "clean_error")
        self._cli_servo_cartesian = mk(MoveCartesian, "set_servo_cartesian")
        self._cli_servo_angle = mk(MoveJoint, "set_servo_angle")
        self._cli_gripper_enable = mk(SetInt16, "set_gripper_enable")
        self._cli_gripper_mode = mk(SetInt16, "set_gripper_mode")
        self._cli_gripper_speed = mk(SetFloat32, "set_gripper_speed")
        self._cli_vacuum = mk(VacuumGripperCtrl, "set_vacuum_gripper")
        self._cli_set_tcp_load = mk(SetTcpLoad, "set_tcp_load")
        self._cli_set_teach_sensitivity = mk(SetInt16, "set_teach_sensitivity")
        self._cli_joint_range = mk(SetFloat32List, "set_reduced_joint_range")
        self._cli_reduced_tcp_speed = mk(SetFloat32, "set_reduced_max_tcp_speed")
        self._cli_reduced_joint_speed = mk(SetFloat32, "set_reduced_max_joint_speed")
        self._cli_reduced_mode = mk(SetInt16, "set_reduced_mode")
        self._cli_get_reduced_mode = mk(GetInt16, "get_reduced_mode")
        self._cli_self_collision = mk(SetInt16, "set_self_collision_detection")
        self._gripper_action = ActionClient(self, GripperCommand, self.xarm_gripper_action_name,
                                            callback_group=self._cb_io)

        self.create_subscription(PoseStamped, self.target_topic, self._target_cb, 1, callback_group=self._cb_io)
        self.create_subscription(Float64MultiArray, self.gripper_command_topic, self._gripper_cmd_cb, 10,
                                 callback_group=self._cb_io)
        self.create_subscription(Empty, self.free_drive_heartbeat_topic, self._free_drive_heartbeat_cb, 10,
                                 callback_group=self._cb_io)
        if not self.simulate_robot_state:
            self.create_subscription(RobotMsg, self.robot_states_topic, self._robot_state_cb, 10,
                                     callback_group=self._cb_io)
            self.create_subscription(JointState, self.robot_joint_states_topic, self._joint_states_cb, 10,
                                     callback_group=self._cb_io)

        self._pub_gripper_state = self.create_publisher(JointState, self.gripper_state_topic, 10)
        self._pub_preview = self.create_publisher(PoseStamped, "~/command_preview", 10)
        self._pub_status = self.create_publisher(String, "~/status", 10)
        self._pub_free_drive = self.create_publisher(
            Bool, "~/free_drive_active",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        self._tf = TransformBroadcaster(self)

        self.create_service(Trigger, "~/arm", self._srv_arm, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/disarm", self._srv_disarm, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/go_home1", self._srv_go_home1, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/go_home2", self._srv_go_home2, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/go_home3", self._srv_go_home3, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/check_brakes", self._srv_check_brakes, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/unwind_j1", self._srv_unwind_j1, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/brakes_off", self._srv_brakes_off, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/brakes_on", self._srv_brakes_on, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/free_drive_on", self._srv_free_drive_on, callback_group=self._cb_srv)
        self.create_service(Trigger, "~/free_drive_off", self._srv_free_drive_off, callback_group=self._cb_srv)

        if self.simulate_robot_state:
            self._measured_xyz = np.array(self.sim_initial_xyz, dtype=np.float64)
            self._measured_rpy = tuple(self.sim_initial_rpy)
            self._robot_state_time = self._time()
            self._robot_mode, self._robot_state = XARM_MODE_POSITION, XARM_STATE_READY

        self.create_timer(1.0 / self.control_rate_hz, self._control_step, callback_group=self._cb_ctrl)
        self.create_timer(1.0 / self.state_publish_rate_hz, self._publish_state, callback_group=self._cb_state)
        self.create_timer(1.0 / self.status_rate_hz, self._publish_status, callback_group=self._cb_state)

        self._pub_free_drive.publish(Bool(data=False))
        if self.free_drive_enabled and self.free_drive_heartbeat_timeout_s <= 0.0:
            self.get_logger().warn("free_drive_heartbeat_timeout_s = 0: Free-Drive will run WITHOUT a heartbeat watchdog.")
        mode = "DRY-RUN (no commands to the robot)" if self.dry_run else "REAL"
        state = "SIMULATED" if self.simulate_robot_state else f"robot ({self.robot_states_topic})"
        self.get_logger().info(
            f"xarm5_bridge ready | mode={mode} | state={state} | gripper={self.gripper_type} | "
            f"orientation={self.orientation_mode} | DISARMED: call ~/arm to enable motion."
        )
        self.get_logger().info(
            f"Speed limits: linear {self.max_linear_speed:.3f} m/s (ceiling {self.max_linear_speed_limit:.3f}) | "
            f"angular {self.max_angular_speed:.3f} rad/s (ceiling {self.max_angular_speed_limit:.3f})")
        if self.ik is None:
            self.get_logger().warn("The arm is NOT protected from itself: no self_collision_file (camera mount, camera and gripper are unknown to the bridge).")
        else:
            m = self.ik.model.meta
            self.get_logger().info(
                f"Self-collision: {m['name']} (shapes of {m['created_utc']}), at least {1000 * self.ik.min_distance:.0f} mm between any two parts, stop at {1000 * self.ik.stop_distance:.0f} mm | "
                f"J4 {math.degrees(self.ik.lower[3]):.0f}..{math.degrees(self.ik.upper[3]):.0f} deg, J5 {math.degrees(self.ik.lower[4]):.0f}..{math.degrees(self.ik.upper[4]):.0f} deg"
                f"{'' if self._fast else ' | WITHOUT the C library: slower (build the package with colcon)'}")

    # ------------------------------------------------------------------------------------------
    # Parámetros
    # ------------------------------------------------------------------------------------------
    def _time(self) -> float:
        """Segundos del reloj del puente: el del sistema con el robot real, /clock con use_sim_time."""
        return self.get_clock().now().nanoseconds * 1e-9 if self._sim_time else time.time()

    def _sleep(self, seconds: float):
        """Espera en el reloj del puente. En simulación tiene un tope real, por si Isaac está en pausa."""
        if not self._sim_time:
            time.sleep(seconds)
            return
        end, limit = self._time() + seconds, time.monotonic() + max(5.0, 20.0 * seconds)
        while self._time() < end and time.monotonic() < limit:
            time.sleep(0.002)

    def _declare_parameters(self):
        d = self.declare_parameter
        d("hw_ns", "xarm")
        d("dry_run", True)
        d("simulate_robot_state", False)
        d("control_rate_hz", 30.0)
        d("state_publish_rate_hz", 30.0)
        d("status_rate_hz", 1.0)
        d("service_timeout_s", 3.0)
        d("servo_response_timeout_s", 0.5)
        d("robot_state_timeout_s", 1.0)
        d("target_topic", "/target_frame")
        d("target_timeout_s", 0.5)
        d("robot_states_topic", "/xarm/robot_states")
        d("robot_joint_states_topic", "/xarm/joint_states")
        d("base_frame", "link_base")
        d("tcp_frame", "xarm_tcp")
        d("publish_tcp_tf", True)
        d("orientation_mode", "top_down_yaw")
        d("top_down_roll", math.pi)
        d("top_down_pitch", 0.0)
        d("fixed_yaw", 0.0)
        d("yaw_offset", 0.0)
        d("yaw_min", -3.0892)      # ±177° (2026-11-26); ver xarm5_real_params.yaml
        d("yaw_max", 3.0892)
        d("arm_plane_pitch_min", -0.5)
        d("arm_plane_pitch_max", 0.5)
        d("arm_plane_warn_deviation_rad", 0.15)
        d("workspace_x_min", 0.15)
        d("workspace_x_max", 0.55)
        d("workspace_y_min", -0.30)
        d("workspace_y_max", 0.30)
        d("workspace_z_min", 0.10)
        d("workspace_z_max", 0.50)
        d("workspace_min_radius_xy", 0.15)
        d("workspace_max_radius_xy", 0.60)
        # Alcance hombro-muñeca (geometría del xArm5 en la URDF; ver xarm5_real_params.yaml)
        d("workspace_shoulder_xyz_m", [0.0, 0.0, 0.267])
        d("workspace_wrist_offset_m", [-0.076, 0.0, -0.097])
        d("workspace_max_reach_m", 0.6086)
        d("workspace_min_reach_m", 0.12)
        d("self_collision_file", "")             # formas del brazo y de lo que lleva en la muñeca ("" = sin protección); ver config/xarm5/self_collision/
        d("max_linear_speed_m_s", 0.05)
        d("max_angular_speed_rad_s", 0.5)
        d("max_linear_speed_limit_m_s", 0.20)    # techo duro: ningún override de velocidad puede pasarlo
        d("max_angular_speed_limit_rad_s", 1.5)
        d("max_target_distance_m", 0.25)
        d("servo_speed", 0.0)
        d("servo_acc", 0.0)
        d("max_consecutive_failures", 5)
        d("gripper_type", "none")
        d("gripper_command_topic", "/position_controller/commands")
        d("gripper_state_topic", "/visuomotor/gripper_joint_states")
        d("gripper_state_joint_name", "gripper")
        d("gripper_close_threshold", -0.001)
        d("gripper_hysteresis", 0.0005)
        d("gripper_policy_open_pos", 0.0)
        d("gripper_policy_closed_pos", -0.01)
        d("gripper_min_command_interval_s", 0.5)
        d("xarm_gripper_action_name", "/xarm_gripper/gripper_action")
        d("xarm_gripper_speed", 1500.0)
        d("xarm_gripper_joint_name", "drive_joint")
        d("xarm_gripper_joint_open", 0.0)
        d("xarm_gripper_joint_closed", 0.85)
        d("xarm_gripper_limit_tol", 0.05)
        d("home1_joints_rad", [0.0, 0.0, 0.0, 0.0, 0.0])
        d("home_speed_rad_s", 0.35)
        d("home_acc_rad_s2", 10.0)
        d("home_timeout_s", 30.0)
        d("home2_joints_rad", [0.0, 0.0, 0.0, -math.pi / 2.0, 0.0])
        d("home3_joints_rad", [0.0, 0.0, 0.0, 0.0, 0.0])
        d("homes_blocked_with_tool", ["HOME1"])
        d("dof", 5)
        d("brake_check_enabled", True)
        d("brake_check_timeout_s", 2.0)
        d("brake_release_retries", 3)
        d("brake_retry_wait_s", 1.5)
        d("brake_retry_disable_cycle", False)
        d("brake_retry_pause_s", 0.3)
        d("brake_state_settle_s", 0.15)
        # xArm Hardware Manual v2.7.1 (XF1305): J2 -117..116°, J3 -219..10°, J4 -97..180° (ver xarm5_real_params.yaml)
        d("joint_lower_limits_rad", [-2.0 * math.pi, -2.042035, -3.822271, -1.692969, -2.0 * math.pi])
        d("joint_upper_limits_rad", [2.0 * math.pi, 2.024582, 0.174533, math.pi, 2.0 * math.pi])
        d("joint_limit_margin_rad", 0.10)
        d("max_home_joint_delta_rad", [0.5, 3.2, 3.2, 3.2, 3.2])
        d("unwind_speed_rad_s", 0.3)
        d("brakes_on_min_idle_s", 1.0)
        d("brakes_on_settle_s", 1.0)
        d("sim_initial_xyz", [0.25, 0.0, 0.40])
        d("sim_initial_rpy", [math.pi, 0.0, 0.0])
        # Free-Drive (todo apagado por defecto; ver xarm5_real_params.yaml)
        d("free_drive_enabled", False)
        d("free_drive_payload_measured", False)
        d("free_drive_set_tcp_load", True)
        d("free_drive_tcp_load_kg", 0.0)
        d("free_drive_tcp_load_cog_mm", [0.0, 0.0, 0.0])
        d("free_drive_teach_sensitivity", 0)
        d("free_drive_heartbeat_topic", "/xarm5_freedrive/heartbeat")
        d("free_drive_heartbeat_timeout_s", 1.0)
        d("free_drive_max_duration_s", 180.0)
        d("free_drive_confirm_timeout_s", 3.0)
        d("free_drive_settle_s", 0.5)

    def _read_parameters(self):
        g = lambda name: self.get_parameter(name).value
        self.hw_ns = g("hw_ns")
        self.dry_run = bool(g("dry_run"))
        self.simulate_robot_state = bool(g("simulate_robot_state"))
        self.control_rate_hz = float(g("control_rate_hz"))
        self.state_publish_rate_hz = float(g("state_publish_rate_hz"))
        self.status_rate_hz = float(g("status_rate_hz"))
        self.service_timeout_s = float(g("service_timeout_s"))
        self.servo_response_timeout_s = float(g("servo_response_timeout_s"))
        self.robot_state_timeout_s = float(g("robot_state_timeout_s"))
        self.target_topic = g("target_topic")
        self.target_timeout_s = float(g("target_timeout_s"))
        self.robot_states_topic = g("robot_states_topic")
        self.robot_joint_states_topic = g("robot_joint_states_topic")
        self.base_frame = g("base_frame")
        self.tcp_frame = g("tcp_frame")
        self.publish_tcp_tf = bool(g("publish_tcp_tf"))
        self.orientation_mode = g("orientation_mode")
        self.fixed_rpy = [float(g("top_down_roll")), float(g("top_down_pitch")), float(g("fixed_yaw"))]
        self.yaw_offset = float(g("yaw_offset"))
        self.yaw_min = float(g("yaw_min"))
        self.yaw_max = float(g("yaw_max"))
        self.pitch_limits = (float(g("arm_plane_pitch_min")), float(g("arm_plane_pitch_max")))
        self.arm_plane_warn_deviation = float(g("arm_plane_warn_deviation_rad"))
        # |pitch| < pi/2 - 0.05: en pitch = ±pi/2 el roll/pitch/yaw del controlador queda en bloqueo de cardán
        # (roll y yaw indeterminados); el margen evita enviar esa pose degenerada a set_servo_cartesian.
        pitch_cap = math.pi / 2.0 - 0.05
        if not -pitch_cap <= self.pitch_limits[0] <= self.pitch_limits[1] <= pitch_cap:
            raise ValueError(f"invalid arm_plane pitch limits {self.pitch_limits}: need "
                             f"-{pitch_cap:.3f} <= min <= max <= {pitch_cap:.3f} rad (gimbal lock at ±pi/2)")
        self.workspace = WorkspaceLimits(
            g("workspace_x_min"), g("workspace_x_max"), g("workspace_y_min"), g("workspace_y_max"),
            g("workspace_z_min"), g("workspace_z_max"), g("workspace_min_radius_xy"), g("workspace_max_radius_xy"))
        self.reach = ReachLimit([float(v) for v in g("workspace_shoulder_xyz_m")],
                                [float(v) for v in g("workspace_wrist_offset_m")], float(g("workspace_max_reach_m")),
                                float(g("workspace_min_reach_m")))
        self.max_linear_speed = float(g("max_linear_speed_m_s"))
        self.max_angular_speed = float(g("max_angular_speed_rad_s"))
        self.max_linear_speed_limit = float(g("max_linear_speed_limit_m_s"))
        self.max_angular_speed_limit = float(g("max_angular_speed_limit_rad_s"))
        self.max_target_distance = float(g("max_target_distance_m"))
        self.servo_speed = float(g("servo_speed"))
        self.servo_acc = float(g("servo_acc"))
        self.max_consecutive_failures = int(g("max_consecutive_failures"))
        self.gripper_type = g("gripper_type")
        self.gripper_command_topic = g("gripper_command_topic")
        self.gripper_state_topic = g("gripper_state_topic")
        self.gripper_state_joint_name = g("gripper_state_joint_name")
        self.gripper_close_threshold = float(g("gripper_close_threshold"))
        self.gripper_hysteresis = float(g("gripper_hysteresis"))
        self.gripper_policy_open = float(g("gripper_policy_open_pos"))
        self.gripper_policy_closed = float(g("gripper_policy_closed_pos"))
        self.gripper_min_interval = float(g("gripper_min_command_interval_s"))
        self.xarm_gripper_action_name = g("xarm_gripper_action_name")
        self.xarm_gripper_speed = float(g("xarm_gripper_speed"))
        self.xarm_gripper_joint_name = g("xarm_gripper_joint_name")
        self.xarm_gripper_joint_open = float(g("xarm_gripper_joint_open"))
        self.xarm_gripper_joint_closed = float(g("xarm_gripper_joint_closed"))
        self.xarm_gripper_limit_tol = float(g("xarm_gripper_limit_tol"))
        self.home1_joints = [float(v) for v in g("home1_joints_rad")]
        self.home_speed = float(g("home_speed_rad_s"))
        self.home_acc = float(g("home_acc_rad_s2"))
        self.home_timeout = float(g("home_timeout_s"))
        self.home2_joints = [float(v) for v in g("home2_joints_rad")]
        self.home3_joints = [float(v) for v in g("home3_joints_rad")]
        self.homes_blocked_with_tool = parse_blocked_homes(g("homes_blocked_with_tool"))
        self.dof = int(g("dof"))
        self.brake_check_enabled = bool(g("brake_check_enabled"))
        self.brake_check_timeout_s = float(g("brake_check_timeout_s"))
        self.brake_release_retries = int(g("brake_release_retries"))
        self.brake_retry_wait_s = float(g("brake_retry_wait_s"))
        self.brake_retry_disable_cycle = bool(g("brake_retry_disable_cycle"))
        self.brake_retry_pause_s = float(g("brake_retry_pause_s"))
        self.brake_state_settle_s = float(g("brake_state_settle_s"))
        self.joint_lower = [float(v) for v in g("joint_lower_limits_rad")]
        self.joint_upper = [float(v) for v in g("joint_upper_limits_rad")]
        self.joint_margin = float(g("joint_limit_margin_rad"))
        self.max_home_joint_delta = [float(v) for v in g("max_home_joint_delta_rad")]
        self.unwind_speed = float(g("unwind_speed_rad_s"))
        self.brakes_on_min_idle_s = float(g("brakes_on_min_idle_s"))
        self.brakes_on_settle_s = float(g("brakes_on_settle_s"))
        self.sim_initial_xyz = [float(v) for v in g("sim_initial_xyz")]
        self.sim_initial_rpy = [float(v) for v in g("sim_initial_rpy")]
        self.free_drive_enabled = bool(g("free_drive_enabled"))
        self.free_drive_payload_measured = bool(g("free_drive_payload_measured"))
        self.free_drive_set_tcp_load = bool(g("free_drive_set_tcp_load"))
        self.free_drive_tcp_load_kg = float(g("free_drive_tcp_load_kg"))
        self.free_drive_tcp_load_cog_mm = [float(v) for v in g("free_drive_tcp_load_cog_mm")]
        self.free_drive_teach_sensitivity = int(g("free_drive_teach_sensitivity"))
        self.free_drive_heartbeat_topic = g("free_drive_heartbeat_topic")
        self.free_drive_heartbeat_timeout_s = float(g("free_drive_heartbeat_timeout_s"))
        self.free_drive_max_duration_s = float(g("free_drive_max_duration_s"))
        self.free_drive_confirm_timeout_s = float(g("free_drive_confirm_timeout_s"))
        self.free_drive_settle_s = float(g("free_drive_settle_s"))
        if not 0.0 <= self.free_drive_tcp_load_kg <= 3.0:
            raise ValueError(f"free_drive_tcp_load_kg must be in [0, 3] kg (got {self.free_drive_tcp_load_kg})")
        if (len(self.free_drive_tcp_load_cog_mm) != 3
                or any((not math.isfinite(v)) or abs(v) > 300.0 for v in self.free_drive_tcp_load_cog_mm)):
            raise ValueError("free_drive_tcp_load_cog_mm must have 3 finite values with |v| <= 300 mm "
                             f"(got {self.free_drive_tcp_load_cog_mm})")
        if not 0 <= self.free_drive_teach_sensitivity <= 5:
            raise ValueError("free_drive_teach_sensitivity must be 0 (do not change) or 1..5 "
                             f"(got {self.free_drive_teach_sensitivity})")
        if self.free_drive_heartbeat_timeout_s < 0.0:
            raise ValueError("free_drive_heartbeat_timeout_s must be >= 0 (0 = no heartbeat)")
        if self.free_drive_max_duration_s < 0.0:
            raise ValueError("free_drive_max_duration_s must be >= 0 (0 = no limit)")
        if self.free_drive_settle_s < 0.0:
            raise ValueError(f"free_drive_settle_s must be >= 0 (0 = no wait; got {self.free_drive_settle_s})")
        if self.free_drive_confirm_timeout_s <= 0.0:
            raise ValueError(f"free_drive_confirm_timeout_s must be > 0 (got {self.free_drive_confirm_timeout_s})")

        self._fast = self_collision.use_library(os.path.join(get_package_prefix("visuomotor_bringup"), "lib", "visuomotor_bringup", "libself_collision.so"))
        name = g("self_collision_file")          # sin el archivo de las formas, el nodo no arranca: mejor eso que creerse protegido
        self.ik = self_collision.load(self_collision.find(
            name, os.path.join(get_package_share_directory("visuomotor_bringup"), "config", "xarm5"))) if name else None
        if self.orientation_mode not in ORIENTATION_MODES:
            raise ValueError(f"invalid orientation_mode={self.orientation_mode!r}. Options: {ORIENTATION_MODES}")
        if self.gripper_type not in GRIPPER_TYPES:
            raise ValueError(f"invalid gripper_type={self.gripper_type!r}. Options: {GRIPPER_TYPES}")
        if self.simulate_robot_state and not self.dry_run:
            raise ValueError("simulate_robot_state=true exige dry_run=true (no se puede mover un robot simulado).")
        clamp_yaw(0.0, self.yaw_min, self.yaw_max)  # valida el rango (lanza ValueError si es inválido)
        if len(self.joint_lower) < self.dof or len(self.joint_upper) < self.dof:
            raise ValueError(f"joint_lower/upper_limits_rad deben tener {self.dof} valores")
        joints_near_limits([0.0] * self.dof, self.joint_lower, self.joint_upper, self.joint_margin)  # valida
        if len(self.max_home_joint_delta) < self.dof:
            raise ValueError(f"max_home_joint_delta_rad must have {self.dof} values")
        for name, js in (("home1_joints_rad", self.home1_joints), ("home2_joints_rad", self.home2_joints),
                         ("home3_joints_rad", self.home3_joints)):
            if joints_near_limits(js[:self.dof], self.joint_lower, self.joint_upper, 0.0):
                raise ValueError(f"{name}={js} is outside the joint limits")
        for name, val in (("control_rate_hz", self.control_rate_hz), ("max_linear_speed_m_s", self.max_linear_speed),
                          ("max_angular_speed_rad_s", self.max_angular_speed),
                          ("servo_response_timeout_s", self.servo_response_timeout_s)):
            if val <= 0.0:
                raise ValueError(f"{name} must be > 0 (got {val})")
        # Techo duro de velocidad: un override (launch, CLI) no puede pasarlo
        if self.max_linear_speed > self.max_linear_speed_limit:
            raise ValueError(f"max_linear_speed_m_s={self.max_linear_speed} exceeds the hard limit "
                             f"max_linear_speed_limit_m_s={self.max_linear_speed_limit}")
        if self.max_angular_speed > self.max_angular_speed_limit:
            raise ValueError(f"max_angular_speed_rad_s={self.max_angular_speed} exceeds the hard limit "
                             f"max_angular_speed_limit_rad_s={self.max_angular_speed_limit}")

    # ------------------------------------------------------------------------------------------
    # Utilidades de servicios
    # ------------------------------------------------------------------------------------------
    def _call(self, client, request, timeout: Optional[float] = None):
        """Llamada síncrona segura desde un callback (no usa spin_until_future_complete)."""
        timeout = self.service_timeout_s if timeout is None else timeout
        if not client.wait_for_service(timeout_sec=timeout):
            self.get_logger().error(f"Service not available: {client.srv_name}")
            return None
        future = client.call_async(request)
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        if not done.wait(timeout):
            self.get_logger().error(f"Timeout ({timeout:.1f} s) calling {client.srv_name}")
            return None
        return future.result()

    def _call_ok(self, client, request, what: str, timeout: Optional[float] = None) -> bool:
        res = self._call(client, request, timeout)
        if res is None:
            return False
        if res.ret != 0:
            self.get_logger().error(f"{what} returned ret={res.ret} ({getattr(res, 'message', '')})")
            return False
        return True

    def _set_mode_state(self, mode: int) -> bool:
        req_e = SetInt16ById.Request()
        req_e.id, req_e.data = MOTION_ENABLE_ALL_JOINTS, 1
        req_m = SetInt16.Request()
        req_m.data = mode
        req_s = SetInt16.Request()
        req_s.data = XARM_STATE_READY
        return (self._call_ok(self._cli_motion_enable, req_e, "motion_enable")
                and self._call_ok(self._cli_set_mode, req_m, f"set_mode({mode})")
                and self._call_ok(self._cli_set_state, req_s, "set_state(0)"))

    # ------------------------------------------------------------------------------------------
    # Servicios propios: arm / disarm / go_home
    # ------------------------------------------------------------------------------------------
    def _robot_state_fresh(self) -> bool:
        if self._measured_xyz is None:
            return False
        if self.simulate_robot_state:
            return True
        return (self._time() - self._robot_state_time) < self.robot_state_timeout_s

    def _gripper_measured_closed(self) -> Optional[bool]:
        if self._gripper_real_pos is None:
            return None
        return abs(self._gripper_real_pos - self.xarm_gripper_joint_closed) < abs(
            self._gripper_real_pos - self.xarm_gripper_joint_open)

    def _srv_arm(self, _req, res):
        if self._free_drive:
            res.success, res.message = False, "Free-drive active: call ~/free_drive_off first."
            return res
        if self._armed:
            res.success, res.message = True, "Already armed."
            return res
        if not self._robot_state_fresh():
            res.success, res.message = False, "No recent robot state (driver connected? report_type?)."
            return res
        brake_note = ""
        limit_problem = self._joint_limit_problem()
        if limit_problem:
            res.success = False
            res.message = (f"ARM REJECTED: {limit_problem}. With a joint at its limit the controller aborts with "
                           "C23 on the first step. Bring it back into range with a joint move (~/unwind_j1 for J1).")
            self.get_logger().error(res.message)
            return res
        problem = self._self_collision_problem()
        if problem:
            res.success, res.message = False, f"ARM REJECTED: {problem}"
            self.get_logger().error(res.message)
            return res
        if not self.dry_run:
            if self._robot_err != 0:
                self.get_logger().warn(f"Controller error C{self._robot_err}: trying clean_error...")
                self._call_ok(self._cli_clean_error, Call.Request(), "clean_error")
            if not self._limit_controller():
                res.success, res.message = False, "ARM REJECTED: the control box did not take the range of the joints (see log)."
                return res
            if not self._set_mode_state(XARM_MODE_SERVO):
                res.success, res.message = False, "Could not switch to servo mode (see log)."
                return res
            ok, detail = self._wait_brakes_released(XARM_MODE_SERVO)
            brake_note = detail if "retry" in detail else ""
            if not ok:
                # Motores habilitados pero algún freno/motor no respondió: se vuelve a modo posición (el brazo queda
                # sostenido). NO se deshabilitan motores: hacerlo con el brazo en el aire lo hizo caer ~5 cm.
                self._set_mode_state(XARM_MODE_POSITION)
                res.success, res.message = False, f"ARM REJECTED: {detail}"
                self.get_logger().error(res.message)
                return res
            if self.gripper_type == "xarm_gripper" and not self._setup_xarm_gripper():
                res.success, res.message = False, "Could not configure the xArm gripper (see log)."
                return res
        measured_closed = self._gripper_measured_closed() if self.gripper_type == "xarm_gripper" else None
        start = self._measured_xyz.copy(), list(self._measured_rpy)
        joints = None if self.ik is None else self.ik.arm.inverse(self._flange(*start), self._joints or self.home3_joints)
        if self.ik is not None and joints is None:
            if not self.dry_run:
                self._set_mode_state(XARM_MODE_POSITION)
            res.success, res.message = False, "ARM REJECTED: the kinematics finds no joints for the current pose of the robot."
            self.get_logger().error(res.message)
            return res
        with self._lock:
            self._cmd_xyz, self._cmd_rpy = start
            self._ik_ms.clear()
            self._ik_note = ""
            if self.ik is not None:
                self.ik.rest()
                self._cmd_q = joints
            self._consecutive_failures = 0
            self._servo_pending = False
            self._last_cmd_time = 0.0
            self._target = None
            if measured_closed is not None:  # sincroniza el binarizador con el gripper real
                # None = quedó en medio (sujeta algo): la próxima orden se envía siempre, aunque sea "abrir"
                self._gripper_closed_cmd = gripper_known_state(self._gripper_real_pos, self.xarm_gripper_joint_open,
                                                               self.xarm_gripper_joint_closed, self.xarm_gripper_limit_tol)
                self._gripper.closed = measured_closed
            self._armed = True
        msg = "ARMED" + (" (dry-run: no commands are sent)" if self.dry_run else " (servo mode, sending commands)")
        if not self.dry_run and brake_note:
            msg += f" | brakes: {brake_note}"
        self.get_logger().warn(msg)
        res.success, res.message = True, msg
        return res

    def _srv_disarm(self, _req, res):
        self._disarm("requested via service")
        res.success, res.message = True, "DISARMED"
        return res

    def _disarm(self, reason: str, restore_position_mode: bool = True):
        was_armed = self._armed
        with self._lock:
            self._armed = False
            self._target = None
        if was_armed:
            self.get_logger().warn(f"DISARMED: {reason}")
        if restore_position_mode and not self.dry_run and was_armed and self._robot_err == 0:
            # Volver a modo posición (0) deja el brazo detenido y listo para comandos normales.
            self._set_mode_state(XARM_MODE_POSITION)

    def _srv_go_home1(self, _req, res):
        """HOME1: UFACTORY zero position (all joints 0), the manufacturer's transport/packing pose."""
        return self._go_joints(self.home1_joints, "HOME1", res)

    def _srv_go_home2(self, _req, res):
        """HOME2: UFACTORY Studio default Initial Position for xArm 5 (J4 = -90 deg)."""
        return self._go_joints(self.home2_joints, "HOME2", res)

    def _srv_go_home3(self, _req, res):
        """HOME3: user work pose (measured on the real arm, end effector aligned vertical with yaw 0)."""
        return self._go_joints(self.home3_joints, "HOME3", res)

    def _go_joints(self, joints, label: str, res):
        blocked = home_blocked_reason(label, self.gripper_type, self.homes_blocked_with_tool)
        if blocked is not None:
            res.success, res.message = False, blocked
            self.get_logger().error(blocked)
            return res
        if self._free_drive:
            res.success, res.message = False, "Free-drive active: call ~/free_drive_off first."
            return res
        if self._armed:
            res.success, res.message = False, "Disarm first (~/disarm)."
            return res
        if len(joints) < self.dof:
            res.success, res.message = False, f"{label}: expected {self.dof} joint angles, got {len(joints)}."
            return res
        if self._joints is not None:
            deltas = [abs(float(joints[i]) - self._joints[i]) for i in range(self.dof)]
            over = [i for i in range(self.dof) if deltas[i] > self.max_home_joint_delta[i]]
            if over:
                worst = max(over, key=lambda i: deltas[i] - self.max_home_joint_delta[i])
                hint = " If J1 is offset by 2*pi (+/-360 deg), run ~/unwind_j1 first." if worst == 0 else ""
                res.success = False
                res.message = (f"{label} REJECTED: J{worst + 1} would have to move {deltas[worst]:.2f} rad "
                               f"(> max_home_joint_delta_rad[{worst}] = {self.max_home_joint_delta[worst]:.2f}).{hint}")
                self.get_logger().error(res.message)
                return res
        way = [list(joints)]
        if self.ik is not None and self._joints is not None:
            way = self.ik.joint_path(self._joints, joints)
            if way is None:
                d, a, b = self.ik.model.distance(joints)
                res.success = False
                res.message = (f"{label} REJECTED: no way there keeps {1000 * self.ik.min_distance:.0f} mm between the parts of the arm (at {label}: "
                               f"{a} - {b} at {1000 * d:.0f} mm{'' if self.ik.inside(joints) else ', and a joint out of its safe range'}).")
                self.get_logger().error(res.message)
                return res
        if self.dry_run:
            if self.simulate_robot_state:
                with self._lock:
                    self._measured_xyz = np.array(self.sim_initial_xyz, dtype=np.float64)
                    self._measured_rpy = tuple(self.sim_initial_rpy)
            res.success, res.message = True, f"dry-run: would move to {label} joints {joints}"
            return res
        if self._robot_err != 0:
            self.get_logger().warn(f"Controller error C{self._robot_err}: trying clean_error...")
            if not self._call_ok(self._cli_clean_error, Call.Request(), "clean_error") or self._wait_err_cleared() != 0:
                res.success = False
                res.message = (f"{label} CANCELLED: the controller still reports error C{self._robot_err} "
                               "(emergency stop pressed? release it and retry).")
                self.get_logger().error(res.message)
                return res
        if self.ik is not None and self._joints is not None and self.ik.inside(self._joints) and not self._limit_controller():
            res.success, res.message = False, f"{label} CANCELLED: the control box did not take the range of the joints (see log)."
            return res
        if not self._set_mode_state(XARM_MODE_POSITION):
            res.success, res.message = False, "Could not switch to position mode."
            return res
        ok, detail = self._wait_brakes_released(XARM_MODE_POSITION)
        if not ok:
            res.success, res.message = False, f"{label} CANCELLED: {detail}"
            self.get_logger().error(res.message)
            return res
        if len(way) > 1:
            self.get_logger().info(f"{label}: in {len(way)} moves, so that the wrist clears the arm.")
        for stop in way:
            req = MoveJoint.Request()
            req.angles = [float(v) for v in stop]
            req.speed, req.acc, req.wait, req.timeout = self.home_speed, self.home_acc, True, self.home_timeout
            ok = self._call_ok(self._cli_servo_angle, req, f"set_servo_angle({label})", timeout=self.home_timeout + 5.0)
            if not ok:
                break
        res.success = ok
        res.message = f"{label} reached." if ok else f"Move to {label} failed (see log)."
        return res

    def _wait_err_cleared(self, timeout_s: float = 1.5) -> int:
        """Tras clean_error, espera a que robot_states refleje err == 0; devuelve el último código de error."""
        end = self._time() + timeout_s
        while self._time() < end and self._robot_err != 0:
            self._sleep(0.05)
        return self._robot_err

    def _srv_brakes_off(self, _req, res):
        """Quita los frenos: habilita motores y deja el brazo SOSTENIDO en modo posición (no arma, no mueve)."""
        if self._free_drive:
            res.success, res.message = False, "Free-drive active: call ~/free_drive_off first."
            return res
        if self._armed:
            res.success, res.message = True, "Already armed (motors enabled)."
            return res
        if not self._robot_state_fresh():
            res.success, res.message = False, "No recent robot state."
            return res
        if self.dry_run:
            res.success, res.message = True, "dry-run: would enable motors (brakes released) in position mode."
            return res
        if self._robot_err != 0:
            self.get_logger().warn(f"Controller error C{self._robot_err}: trying clean_error...")
            if not self._call_ok(self._cli_clean_error, Call.Request(), "clean_error") or self._wait_err_cleared() != 0:
                res.success = False
                res.message = f"Could not clear error C{self._robot_err} (emergency stop pressed?)."
                return res
        if not self._set_mode_state(XARM_MODE_POSITION):
            res.success, res.message = False, "Could not enable motors / position mode (see log)."
            return res
        ok, detail = self._wait_brakes_released(XARM_MODE_POSITION)
        res.success = ok
        res.message = (f"Brakes RELEASED: arm held by the motors. {detail}" if ok
                       else f"Motors enabled but {detail}")
        if ok:
            self.get_logger().info(res.message)
        else:
            self.get_logger().error(res.message)
        return res

    def _srv_brakes_on(self, _req, res):
        """Pone los frenos deshabilitando motores. Solo desarmado y con el brazo en reposo (riesgo de caída)."""
        if self._free_drive:
            res.success, res.message = False, "Free-drive active: call ~/free_drive_off first."
            return res
        if self._armed:
            res.success, res.message = False, "Disarm first (~/disarm)."
            return res
        if not self._robot_state_fresh():
            res.success, res.message = False, "No recent robot state."
            return res
        idle = self._time() - self._last_moving_time
        if self._robot_state == 1 or idle < self.brakes_on_min_idle_s:
            res.success = False
            res.message = (f"The arm moved {idle:.1f} s ago: wait >= {self.brakes_on_min_idle_s:.1f} s at "
                           "rest before engaging brakes (the 5 cm drop happened right after a motion).")
            return res
        if self.dry_run:
            res.success, res.message = True, "dry-run: would disable motors (brakes engaged)."
            return res
        before = self._measured_xyz.copy()
        if not self._motion_enable_joint(MOTION_ENABLE_ALL_JOINTS, False):
            res.success, res.message = False, "motion_enable(8, 0) failed (see log)."
            return res
        self._sleep(self.brakes_on_settle_s)
        drop_mm = float(np.linalg.norm(self._measured_xyz - before)) * 1000.0
        applied = self._mt_brake == 0 and self._mt_able == 0
        res.success = applied
        res.message = (f"Brakes {'ENGAGED' if applied else 'NOT confirmed'}: "
                       f"{self._brake_status_text() if not applied else 'motors disabled on J1..J' + str(self.dof)}"
                       f". TCP displacement while braking: {drop_mm:.1f} mm.")
        if drop_mm > 2.0:
            self.get_logger().error(res.message)
        else:
            self.get_logger().info(res.message)
        return res

    def _srv_unwind_j1(self, _req, res):
        """Gira SOLO J1 +/-2*pi para devolverla a [-pi, pi] (misma postura física). Solo desarmado y a mano."""
        if self._free_drive:
            res.success, res.message = False, "Free-drive active: call ~/free_drive_off first."
            return res
        if self._armed:
            res.success, res.message = False, "Disarm first (~/disarm)."
            return res
        if self._joints is None:
            res.success, res.message = False, "No joint angles from the robot (robot_states)."
            return res
        current = list(self._joints)
        j1 = current[0]
        if abs(j1) <= math.pi:
            res.success, res.message = True, f"J1 = {j1:.4f} rad is already within [-pi, pi]: no unwind needed."
            return res
        target = list(current)
        target[0] = j1 - 2.0 * math.pi if j1 > 0.0 else j1 + 2.0 * math.pi
        detail = f"J1 {j1:.4f} -> {target[0]:.4f} rad (base turn of {math.degrees(target[0] - j1):+.0f} deg)"
        if self.dry_run:
            res.success, res.message = True, f"dry-run: would do {detail}"
            return res
        if self._robot_err != 0:
            self.get_logger().warn(f"Controller error C{self._robot_err}: trying clean_error...")
            if not self._call_ok(self._cli_clean_error, Call.Request(), "clean_error") or self._wait_err_cleared() != 0:
                res.success = False
                res.message = (f"unwind_j1 CANCELLED: the controller still reports error C{self._robot_err} "
                               "(emergency stop pressed? release it and retry).")
                self.get_logger().error(res.message)
                return res
        if not self._set_mode_state(XARM_MODE_POSITION):
            res.success, res.message = False, "Could not switch to position mode."
            return res
        ok, brake_detail = self._wait_brakes_released(XARM_MODE_POSITION)
        if not ok:
            res.success, res.message = False, f"unwind_j1 CANCELLED: {brake_detail}"
            self.get_logger().error(res.message)
            return res
        self.get_logger().warn(f"Unwinding J1: {detail} at {self.unwind_speed:.2f} rad/s")
        req = MoveJoint.Request()
        req.angles = [float(v) for v in target]
        timeout = 2.0 * math.pi / max(self.unwind_speed, 1e-3) + 15.0
        req.speed, req.acc, req.wait, req.timeout = self.unwind_speed, self.home_acc, True, timeout
        ok = self._call_ok(self._cli_servo_angle, req, "set_servo_angle(unwind_j1)", timeout=timeout + 5.0)
        res.success = ok
        res.message = f"Unwound: {detail}." if ok else "J1 unwind failed (see log)."
        return res

    # ------------------------------------------------------------------------------------------
    # Free-Drive (modo 2): brazo movible a mano con compensación de gravedad
    # ------------------------------------------------------------------------------------------
    def _free_drive_heartbeat_cb(self, _msg):
        self._free_drive_last_hb = self._time()

    def _publish_free_drive(self, active: bool):
        self._pub_free_drive.publish(Bool(data=bool(active)))

    def _wait_robot_mode(self, mode: int, timeout_s: float, need_no_error: bool = False) -> bool:
        """Sondea (cada 0,05 s) hasta que robot_states reporte ``mode`` (y, si se pide, sin error)."""
        end = self._time() + timeout_s
        while self._time() < end:
            if self._robot_state_fresh() and self._robot_mode == mode and (not need_no_error or self._robot_err == 0):
                return True
            self._sleep(0.05)
        return False

    def _free_drive_back_to_position(self) -> bool:
        """Vuelve a modo posición y espera a que el controlador lo confirme (mode == 0 en robot_states)."""
        ok = self._set_mode_state(XARM_MODE_POSITION)
        return ok and self._wait_robot_mode(XARM_MODE_POSITION, self.free_drive_confirm_timeout_s)

    def _free_drive_recovery_text(self) -> str:
        return (f"position mode NOT confirmed (mode={self._robot_mode}, err={self._robot_err}). Hold the arm, press the "
                "emergency stop or turn Manual Mode off in UFACTORY Studio, or run "
                "tools/xarm5/freedrive/fd_session.sh emergency-exit.")

    def _free_drive_return_or_flag(self) -> bool:
        """Intenta volver a modo posición. Si no se confirma y el robot sigue en modo 2 (estado fresco), deja la
        bandera ``_free_drive`` en True para que sigan los rechazos de ~/arm y de los HOME y el vigilante reintente
        (como mucho una vez por ``free_drive_heartbeat_timeout_s``, mínimo 1 s). Devuelve si se confirmó."""
        if self._free_drive_back_to_position():
            return True
        now = self._time()
        if self._robot_state_fresh() and self._robot_mode == XARM_MODE_TEACH_JOINT:
            with self._lock:
                if not self._free_drive:
                    self._free_drive_since = now
                self._free_drive = True
                self._free_drive_last_hb = now
                self._free_drive_retry_at = now + max(self.free_drive_heartbeat_timeout_s, 1.0)
                self._free_drive_exit_reason = "position mode not confirmed; retrying"
            self._publish_free_drive(True)
        return False

    def _srv_free_drive_on(self, _req, res):
        if self._free_drive:
            res.success, res.message = True, "Free-drive already active."
            return res
        if not self.free_drive_enabled:
            res.success = False
            res.message = "Free-drive is disabled: launch with free_drive_enabled:=true (or set it in the YAML)."
            return res
        if self.dry_run or self.simulate_robot_state:
            res.success = False
            res.message = ("Free-drive REJECTED (dry-run): free-drive changes the robot mode; "
                           "start the bridge with dry_run:=false.")
            return res
        if self._armed:
            res.success, res.message = False, "Free-drive REJECTED: Disarm first (~/disarm)."
            return res
        if not self._robot_state_fresh():
            res.success, res.message = False, "Free-drive REJECTED: no recent robot state."
            return res
        if self._robot_err != 0:
            res.success = False
            res.message = (f"Free-drive REJECTED: the controller reports error C{self._robot_err}. "
                           "Clear it first (e.g. ~/go_home3 or ~/brakes_off clean it) and retry.")
            return res
        limit_problem = self._joint_limit_problem()
        if limit_problem:
            res.success = False
            res.message = f"Free-drive REJECTED: {limit_problem}. Bring the joint back into range first."
            return res
        if not self.free_drive_payload_measured:
            res.success = False
            res.message = ("Free-drive REJECTED: the payload (camera + mount) has not been measured. Measure it and set "
                           "free_drive_tcp_load_kg, free_drive_tcp_load_cog_mm and free_drive_payload_measured: true in "
                           "xarm5_real_params.yaml (see docs/xarm5_free_drive/README.md).")
            return res

        def fail(msg: str):
            msg = msg.rstrip()
            if self._free_drive_return_or_flag():
                msg += " Back in position mode."
            else:
                msg += " " + self._free_drive_recovery_text()
            res.success, res.message = False, msg
            self.get_logger().error(msg)
            return res

        if not self._set_mode_state(XARM_MODE_POSITION):
            return fail("Free-drive failed: could not switch to position mode (see log).")
        ok, detail = self._wait_brakes_released(XARM_MODE_POSITION)
        if not ok:
            return fail(f"Free-drive failed: {detail}")
        req_s0 = SetInt16.Request()
        req_s0.data = XARM_STATE_READY
        if self.free_drive_set_tcp_load:
            req = SetTcpLoad.Request()
            req.weight = float(self.free_drive_tcp_load_kg)
            req.center_of_gravity = [float(v) for v in self.free_drive_tcp_load_cog_mm]
            if not (self._call_ok(self._cli_set_tcp_load, req, "set_tcp_load")
                    and self._call_ok(self._cli_set_state, req_s0, "set_state(0)")):
                return fail("Free-drive failed at set_tcp_load (is set_tcp_load enabled in ufactory_driver.services "
                            "of xarm5_real_params.yaml?). ")
        if self.free_drive_teach_sensitivity > 0:
            req = SetInt16.Request()
            req.data = self.free_drive_teach_sensitivity
            if not (self._call_ok(self._cli_set_teach_sensitivity, req, "set_teach_sensitivity")
                    and self._call_ok(self._cli_set_state, req_s0, "set_state(0)")):
                return fail("Free-drive failed at set_teach_sensitivity (is it enabled in ufactory_driver.services?). "
                            "")
        req_m = SetInt16.Request()
        req_m.data = XARM_MODE_TEACH_JOINT
        if not (self._call_ok(self._cli_set_mode, req_m, f"set_mode({XARM_MODE_TEACH_JOINT})")
                and self._call_ok(self._cli_set_state, req_s0, "set_state(0)")):
            return fail("Free-drive failed: set_mode(2) was refused (see log). ")
        if not self._wait_robot_mode(XARM_MODE_TEACH_JOINT, self.free_drive_confirm_timeout_s, need_no_error=True):
            return fail(f"Free-drive NOT confirmed within {self.free_drive_confirm_timeout_s:.1f} s "
                        f"(mode={self._robot_mode}, err={self._robot_err}). ")
        # Espera de asentamiento: si el operador tenía agarrado el brazo al entrar, el controlador marca C37 y sale
        # del modo 2 pocos ms después de confirmarlo. No se da por activo hasta que el modo se sostenga.
        settle_end = self._time() + self.free_drive_settle_s
        while self._time() < settle_end:
            if (not self._robot_state_fresh() or self._robot_mode != XARM_MODE_TEACH_JOINT
                    or self._robot_err != 0):
                return fail(f"Free-drive dropped right after entry (mode={self._robot_mode}, "
                            f"err=C{self._robot_err}). Keep your hands OFF the arm while entering free-drive; "
                            "clear the error with ~/brakes_off (RViz: Release brakes) and retry.")
            self._sleep(0.02)
        now = self._time()
        with self._lock:
            self._free_drive = True
            self._free_drive_since = self._free_drive_last_hb = now
            self._free_drive_exit_reason = ""
        self._publish_free_drive(True)
        sens = self.free_drive_teach_sensitivity if self.free_drive_teach_sensitivity > 0 else "unchanged"
        load = (f"{self.free_drive_tcp_load_kg:.3f} kg, CoG {self.free_drive_tcp_load_cog_mm} mm"
                if self.free_drive_set_tcp_load else "unchanged (set_tcp_load disabled)")
        res.message = (f"FREE-DRIVE ACTIVE: the arm can be moved by hand (gravity compensated) | payload {load} | "
                       f"teach sensitivity {sens}")
        self.get_logger().warn(res.message)
        res.success = True
        return res

    def _srv_free_drive_off(self, _req, res):
        if self.dry_run or self.simulate_robot_state:
            res.success, res.message = True, "Free-drive never active in dry-run."
            return res
        if not self._robot_state_fresh():
            res.success, res.message = False, "No recent robot state."
            return res
        if not self._free_drive and self._robot_mode != XARM_MODE_TEACH_JOINT:
            res.success, res.message = True, "Free-drive not active."
            return res
        with self._lock:
            was_active = self._free_drive
            self._free_drive = False
            if was_active:
                self._free_drive_exit_reason = "requested"
        self._publish_free_drive(False)
        ok = self._free_drive_return_or_flag()
        if not ok:
            res.success = False
            res.message = "Free-drive exit FAILED: " + self._free_drive_recovery_text()
            self.get_logger().error(res.message)
            return res
        xyz = self._measured_xyz
        pose = f" TCP at [{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}] m." if xyz is not None else ""
        res.success, res.message = True, f"Free-drive off: back in position mode, arm held.{pose}"
        self.get_logger().warn(res.message)
        return res

    def _free_drive_watchdog(self):
        if not self._free_drive:
            return
        now = self._time()
        if not self._robot_state_fresh():
            self._exit_free_drive("robot state lost (robot_states)", True)
        elif self._robot_err != 0:
            self._exit_free_drive(f"controller error C{self._robot_err}", False)
        elif self._robot_mode != XARM_MODE_TEACH_JOINT:
            self._exit_free_drive(f"robot left manual mode (mode={self._robot_mode})", False)
        elif now < self._free_drive_retry_at:
            return  # tras una vuelta a modo posición no confirmada: esperar antes de reintentar
        elif (self.free_drive_heartbeat_timeout_s > 0.0
              and now - self._free_drive_last_hb > self.free_drive_heartbeat_timeout_s):
            self._exit_free_drive(f"heartbeat lost (> {self.free_drive_heartbeat_timeout_s:.1f} s)", True)
        elif self.free_drive_max_duration_s > 0.0 and now - self._free_drive_since > self.free_drive_max_duration_s:
            self._exit_free_drive(f"maximum duration reached ({self.free_drive_max_duration_s:.0f} s)", True)
        else:
            problem = self._joint_limit_problem()
            if problem:
                self._exit_free_drive(f"joint near its limit: {problem}", True)

    def _exit_free_drive(self, reason: str, call_services: bool):
        with self._lock:
            if not self._free_drive:
                return
            self._free_drive = False
            self._free_drive_exit_reason = reason
        self._publish_free_drive(False)
        self.get_logger().error(
            f"FREE-DRIVE STOPPED: {reason}. "
            + ("Returning to position mode (the arm will be held)." if call_services
               else "No service called (the controller already left manual mode / stopped)."))
        if call_services:
            threading.Thread(target=self._free_drive_exit_worker, daemon=True).start()

    def _free_drive_exit_worker(self):
        if self._free_drive_return_or_flag():
            self.get_logger().warn("Free-drive exit: position mode restored.")
        else:
            self.get_logger().error("Free-drive exit: " + self._free_drive_recovery_text())

    # ------------------------------------------------------------------------------------------
    # Frenos: comprobación de liberación (un freno puede no liberarse al habilitar motores)
    # ------------------------------------------------------------------------------------------
    def _joint_limit_problem(self) -> Optional[str]:
        """Texto con las juntas a menos de joint_limit_margin_rad de su límite, o None si todas están en rango."""
        if self._joints is None:
            return None
        near = joints_near_limits(self._joints, self.joint_lower, self.joint_upper, self.joint_margin)
        if not near:
            return None
        return "; ".join(f"J{j} = {q:.4f} rad, {abs(lim - q):.4f} rad from its limit {lim:+.4f}" for j, q, lim in near)

    def _brake_status_text(self) -> str:
        ok, stuck, disabled = brake_report(self._mt_brake, self._mt_able, self.dof)
        if ok:
            return f"all brakes released and motors enabled (J1..J{self.dof})"
        parts = []
        if stuck:
            parts.append(f"brake ENGAGED on J{', J'.join(str(j) for j in stuck)}")
        if disabled:
            parts.append(f"motor DISABLED on J{', J'.join(str(j) for j in disabled)}")
        return "; ".join(parts) + f" (mt_brake=0b{self._mt_brake:0{self.dof}b}, mt_able=0b{self._mt_able:0{self.dof}b})"

    def _poll_brakes(self, timeout_s: float, since: float) -> bool:
        """True si un robot_states recibido DESPUÉS de ``since`` + brake_state_settle_s reporta todo liberado.

        Ignorar los reportes previos es imprescindible: si los motores ya estaban habilitados, un reporte anterior a
        la nueva habilitación diría "todo liberado" aunque el freno acabe de quedar aplicado.
        """
        not_before = since + self.brake_state_settle_s
        end = self._time() + timeout_s
        while self._time() < end:
            if (self._robot_state_time > not_before and self._robot_state_fresh()
                    and brake_report(self._mt_brake, self._mt_able, self.dof)[0]):
                return True
            self._sleep(0.05)
        return False

    def _motion_enable_joint(self, joint: int, enable: bool) -> bool:
        req = SetInt16ById.Request()
        req.id, req.data = int(joint), 1 if enable else 0
        return self._call_ok(self._cli_motion_enable, req, f"motion_enable(J{joint}, {req.data})")

    def _wait_brakes_released(self, mode: Optional[int] = None):
        """Tras motion_enable, espera a que TODOS los ejes reporten freno liberado y motor habilitado.

        Si algún eje no libera (fallo intermitente observado en J3 del brazo real), reintenta SOLO sobre ese eje:
        re-habilitación (siempre) y, si brake_retry_disable_cycle es true, ciclo deshabilitar/habilitar de esa junta,
        únicamente cuando su freno reporta estar APLICADO (la junta está sostenida por su freno). Nunca se
        deshabilitan todas las juntas a la vez. Tras un reintento exitoso se reafirman modo y estado.
        """
        if not self.brake_check_enabled:
            return True, "brake check disabled"
        ok = self._poll_brakes(self.brake_check_timeout_s, since=self._time())
        attempt = 0
        while not ok and attempt < self.brake_release_retries:
            attempt += 1
            _, stuck, disabled = brake_report(self._mt_brake, self._mt_able, self.dof)
            joints = sorted(set(stuck) | set(disabled))
            self.get_logger().warn(
                f"Brake release retry {attempt}/{self.brake_release_retries}: {self._brake_status_text()}")
            for j in joints:
                if self.brake_retry_disable_cycle and j in stuck:
                    self._motion_enable_joint(j, False)
                    self._sleep(self.brake_retry_pause_s)
                self._motion_enable_joint(j, True)
            ok = self._poll_brakes(self.brake_retry_wait_s, since=self._time())
        if ok:
            if attempt and mode is not None:
                req_m = SetInt16.Request()
                req_m.data = mode
                req_s = SetInt16.Request()
                req_s.data = XARM_STATE_READY
                if not (self._call_ok(self._cli_set_mode, req_m, f"set_mode({mode})")
                        and self._call_ok(self._cli_set_state, req_s, "set_state(0)")):
                    return False, "brakes released after retry, but re-asserting mode/state failed (see log)"
            extra = f" (after {attempt} retry(ies))" if attempt else ""
            self.get_logger().info(f"Brakes OK{extra}: {self._brake_status_text()}")
            return True, self._brake_status_text() + extra
        return False, (f"after {self.brake_check_timeout_s:.1f} s and {attempt} retry(ies): {self._brake_status_text()}. "
                       "No motion will be sent: check the reported brake (UFACTORY Studio / controller restart).")

    def _srv_check_brakes(self, _req, res):
        """Solo lectura: informa el estado de frenos/motores por articulación (no habilita nada)."""
        if not self._robot_state_fresh():
            res.success, res.message = False, "No recent robot state."
            return res
        ok, _, _ = brake_report(self._mt_brake, self._mt_able, self.dof)
        res.success = ok
        res.message = self._brake_status_text() + ("" if ok else " [expected while motors are disabled]")
        return res

    def _setup_xarm_gripper(self) -> bool:
        if not self._gripper_action.wait_for_server(timeout_sec=self.service_timeout_s):
            self.get_logger().error(f"Gripper action not available: {self.xarm_gripper_action_name} "
                                    "(add_gripper=true in the driver?)")
            return False
        en = SetInt16.Request()
        en.data = 1
        mode = SetInt16.Request()
        mode.data = 0
        speed = SetFloat32.Request()
        speed.data = self.xarm_gripper_speed
        return (self._call_ok(self._cli_gripper_enable, en, "set_gripper_enable")
                and self._call_ok(self._cli_gripper_mode, mode, "set_gripper_mode")
                and self._call_ok(self._cli_gripper_speed, speed, "set_gripper_speed"))

    # ------------------------------------------------------------------------------------------
    # Callbacks de entrada
    # ------------------------------------------------------------------------------------------
    # ------------------------------------------------------------------------------------------
    # El brazo contra sí mismo: sus eslabones, el acople de la cámara, la cámara y la garra (self_collision.py)
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _flange(xyz, rpy):
        """[x, y, z, pitch, yaw] de la brida, como la usa la cinemática."""
        return [*map(float, xyz), *arm_plane_params(rpy_to_quat(*rpy), arm_azimuth(xyz))]

    def _self_collision_problem(self) -> Optional[str]:
        """Por qué no se puede armar en la postura actual, o None."""
        if self.ik is None:
            return None
        if self.simulate_robot_state:
            self.ik.bias = [0.0] * 5
            return None
        if self._joints is None:
            return "no joint angles from the robot: the distance between its parts is unknown"
        if not self.ik.calibrate(self._flange(self._measured_xyz, self._measured_rpy), self._joints):
            return "the joints and the pose that the robot reports do not match the kinematics of the xArm5 (is there a TCP offset in the controller?)"
        d, a, b = self.ik.model.distance(self._joints)
        out = [f"J{k + 1} at {math.degrees(v):.0f} deg (safe: {math.degrees(lo):.0f} to {math.degrees(hi):.0f})"
               for k, (v, lo, hi) in enumerate(zip(self._joints, self.ik.lower, self.ik.upper)) if not lo <= v <= hi]
        if d < self.ik.stop_distance or out:
            return f"{a} - {b} at {1000 * d:.0f} mm{'; ' + ', '.join(out) if out else ''}. Call ~/go_home3, which looks for a way out, or move it by hand."
        return None

    def _limit_controller(self) -> bool:
        """Le da a la caja de control el rango de cada articulación en el que el brazo no puede tocarse (modo reducido). La caja no lo guarda: al apagarla lo olvida, y se repite cada vez que se arma."""
        limits = None if self.ik is None else self.ik.controller_range()
        if limits is None:
            return True
        c = self.ik.p["controller"]
        speed, joint, on = SetFloat32.Request(), SetFloat32.Request(), SetInt16.Request()
        speed.data, joint.data, on.data = float(c["max_tcp_speed_mm_s"]), float(c["max_joint_speed_rad_s"]), 1
        req = SetFloat32List.Request()
        req.datas = [float(v) for v in limits] + [0.0] * (14 - len(limits))
        if not (self._call_ok(self._cli_joint_range, req, "set_reduced_joint_range") and self._call_ok(self._cli_reduced_tcp_speed, speed, "set_reduced_max_tcp_speed")
                and self._call_ok(self._cli_reduced_joint_speed, joint, "set_reduced_max_joint_speed") and self._call_ok(self._cli_reduced_mode, on, "set_reduced_mode(1)")
                and self._call_ok(self._cli_self_collision, on, "set_self_collision_detection(1)")):
            return False
        now = self._call(self._cli_get_reduced_mode, GetInt16.Request())
        if now is None or now.ret != 0 or now.data != 1:
            self.get_logger().error(f"The control box does not confirm its reduced mode ({'no answer' if now is None else f'ret={now.ret} data={now.data}'}).")
            return False
        self.get_logger().info("Control box: joints limited to " + ", ".join(
            f"J{k + 1} {math.degrees(limits[2 * k]):.0f}..{math.degrees(limits[2 * k + 1]):.0f}" for k in range(5)) + " deg (reduced mode, not saved).")
        return True

    def _too_close(self) -> Optional[str]:
        """Con las juntas que informa el brazo, sin fiarse de las órdenes: qué partes están más cerca de lo que se tolera, o None."""
        if self.ik is None or self._joints is None:
            return None
        self._watch = (self._watch + 1) % 5                                # en cada ciclo, la tabla de la muñeca (microsegundos); seis veces por segundo, todas las partes
        if self._watch and float(self.ik.model.turning(self._joints[3], [self._joints[4]])[0]) > 1.3 * self.ik.stop_distance:
            return None
        d, a, b = self.ik.model.distance(self._joints, 2.0 * self.ik.stop_distance)
        return f"{a} - {b} at {1000 * d:.1f} mm (stop at {1000 * self.ik.stop_distance:.0f})" if d < self.ik.stop_distance else None

    def _make_room(self, cmd_xyz, cmd_rpy, new_xyz, new_rpy, goal_pitch, dt):
        """La orden, corrida si acercaba demasiado dos partes del brazo: la posición sigue por su línea, y el giro de la muñeca y la inclinación de la garra hacen lugar. Devuelve también las juntas."""
        pose, want = self._flange(cmd_xyz, cmd_rpy), self._flange(new_xyz, new_rpy)
        out, joints, note = self.ik.step(self._cmd_q, pose, want, dt, self.max_angular_speed, goal_pitch, (self.yaw_min, self.yaw_max), self.pitch_limits)
        if note and note != self_collision.SPEED and note.split(" at ")[0] != self._ik_note.split(" at ")[0]:
            self.get_logger().warn(f"Self-collision: {note}", throttle_duration_sec=2.0)
        self._ik_note = note
        if not note:
            return new_xyz, new_rpy, joints
        rpy = quat_to_rpy(arm_plane_quat(arm_azimuth(out[:3]), float(out[3]), float(out[4])))
        return np.array(out[:3]), list(continuous_rpy(rpy, cmd_rpy)), joints

    def _target_cb(self, msg: PoseStamped):
        frame = msg.header.frame_id.strip("/")
        if frame and frame != self.base_frame:
            self.get_logger().warn(
                f"Target in frame '{frame}' instead of '{self.base_frame}': ignored.", throttle_duration_sec=2.0)
            return
        p, o = msg.pose.position, msg.pose.orientation
        if not is_finite_pose([p.x, p.y, p.z], [o.x, o.y, o.z, o.w]):
            self.get_logger().error("Target with NaN/Inf or zero quaternion: ignored.", throttle_duration_sec=2.0)
            return
        with self._lock:
            self._target = msg
            self._target_time = self._time()

    def _robot_state_cb(self, msg):
        try:
            xyz, rpy = from_robot_pose(list(msg.pose))
        except ValueError as exc:
            self.get_logger().error(f"invalid robot_states: {exc}", throttle_duration_sec=5.0)
            return
        if not (np.all(np.isfinite(xyz)) and all(math.isfinite(v) for v in rpy)):
            self.get_logger().error("robot_states con valores no finitos: ignorado.", throttle_duration_sec=5.0)
            return
        with self._lock:
            self._measured_xyz, self._measured_rpy = xyz, rpy
            self._robot_state_time = self._time()
            self._robot_mode, self._robot_state = msg.mode, msg.state
            if msg.state == 1:
                self._last_moving_time = self._time()
            new_err, self._robot_warn = msg.err, msg.warn
            self._mt_brake, self._mt_able = int(msg.mt_brake), int(msg.mt_able)
            if len(msg.angle) >= self.dof:
                self._joints = [float(v) for v in msg.angle[:self.dof]]
        with self._lock:  # transición de error atómica: los callbacks de robot_states son concurrentes
            newly_failed = new_err != 0 and self._robot_err == 0
            self._robot_err = new_err
        if newly_failed:
            self.get_logger().error(f"Controller reports error C{new_err} (warn={msg.warn}).")
        if new_err != 0 and self._armed:
            # No se llama a servicios: el controlador ya detuvo el brazo.
            with self._lock:
                self._armed = False
                self._target = None
            self.get_logger().error(f"DISARMED by controller error C{new_err}. Check it and call ~/arm.")
        elif (self._armed and not self.dry_run and self.brake_check_enabled
              and not brake_report(self._mt_brake, self._mt_able, self.dof)[0]):
            # Un freno se aplicó o un motor se deshabilitó durante el movimiento: dejar de enviar comandos.
            with self._lock:
                self._armed = False
                self._target = None
            self.get_logger().error(f"DISARMED: {self._brake_status_text()}")
        elif self._armed and not self.dry_run and self._joint_limit_problem():
            # Detener ANTES de que el controlador corte con C23 (Joint Angle Exceed Limit): se deja de enviar en este
            # mismo callback y se vuelve a modo posición (brazo sostenido) en un hilo, una sola vez.
            problem = self._joint_limit_problem()
            with self._lock:
                self._armed = False
                self._target = None
            self.get_logger().error(f"DISARMED by joint limit: {problem}")
            threading.Thread(target=self._set_mode_state, args=(XARM_MODE_POSITION,), daemon=True).start()

    def _joint_states_cb(self, msg: JointState):
        if self.gripper_type != "xarm_gripper":
            return
        for name, pos in zip(msg.name, msg.position):
            if name == self.xarm_gripper_joint_name:
                if math.isfinite(pos):  # el driver inicializa con NaN antes de leer el gripper
                    self._gripper_real_pos = float(pos)
                return

    def _gripper_cmd_cb(self, msg: Float64MultiArray):
        if not msg.data or not math.isfinite(msg.data[0]):
            return
        closed = self._gripper.update(float(msg.data[0]))
        if closed == self._gripper_closed_cmd:
            return
        if not self._armed:
            self.get_logger().info("Gripper command ignored: bridge disarmed.", throttle_duration_sec=2.0)
            self._gripper.closed = bool(self._gripper_closed_cmd)
            return
        now = self._time()
        if now - self._last_gripper_send < self.gripper_min_interval:
            self._gripper.closed = bool(self._gripper_closed_cmd)  # se reintentará con el próximo comando
            return
        self._gripper_closed_cmd = closed
        self._last_gripper_send = now
        action = "CLOSE" if closed else "OPEN"
        if self.dry_run or self.gripper_type == "none":
            self.get_logger().info(f"Gripper -> {action} ({'dry-run' if self.dry_run else 'gripper_type=none'})")
            return
        if self.gripper_type == "xarm_gripper":
            self._send_gripper_goal(closed, action)
        else:
            req = VacuumGripperCtrl.Request()
            req.on = bool(closed)
            req.wait = False
            future = self._cli_vacuum.call_async(req)
            future.add_done_callback(lambda f, a=action: self._log_async_result(f, f"vacuum {a}"))
        self.get_logger().info(f"Gripper -> {action}")

    def _send_gripper_goal(self, closed: bool, action: str):
        if self._gripper_goal_handle is not None:
            self._gripper_goal_handle.cancel_goal_async()  # el nuevo objetivo reemplaza al anterior
            self._gripper_goal_handle = None
        goal = GripperCommand.Goal()
        goal.command.position = self.xarm_gripper_joint_closed if closed else self.xarm_gripper_joint_open
        goal.command.max_effort = 0.0
        future = self._gripper_action.send_goal_async(goal)

        def _accepted(f):
            try:
                handle = f.result()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f"gripper {action}: send failed ({exc})")
                return
            if not handle.accepted:
                self.get_logger().error(f"gripper {action}: goal rejected by the driver")
                return
            self._gripper_goal_handle = handle

        future.add_done_callback(_accepted)

    def _log_async_result(self, future, what: str):
        try:
            res = future.result()
            if res is not None and res.ret != 0:
                self.get_logger().error(f"{what} returned ret={res.ret}")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"{what} failed: {exc}")

    # ------------------------------------------------------------------------------------------
    # Bucle de control
    # ------------------------------------------------------------------------------------------
    def _register_failure(self, reason: str):
        self._consecutive_failures += 1
        self.get_logger().error(reason, throttle_duration_sec=1.0)
        if self._consecutive_failures >= self.max_consecutive_failures:
            self._disarm(f"{self._consecutive_failures} consecutive set_servo_cartesian failures")

    def _control_step(self):
        self._free_drive_watchdog()
        if not self._armed:
            return
        if not self.simulate_robot_state and not self._robot_state_fresh():
            self._disarm("robot state lost (robot_states)", restore_position_mode=False)
            return
        if self._servo_pending:
            if self._time() - self._servo_sent_time > self.servo_response_timeout_s:
                self._servo_pending = False
                self._register_failure(
                    f"set_servo_cartesian got no response within {self.servo_response_timeout_s:.2f} s")
            return  # no se acumulan comandos mientras el anterior no responde
        with self._lock:
            target, t_target = self._target, self._target_time
            cmd_xyz, cmd_rpy = self._cmd_xyz.copy(), list(self._cmd_rpy)
            measured = self._measured_xyz.copy()
        if target is None or (self._time() - t_target) > self.target_timeout_s:
            self.get_logger().info("No recent target: holding position.", throttle_duration_sec=2.0)
            return

        p, o = target.pose.position, target.pose.orientation
        q = [o.x, o.y, o.z, o.w]
        box_xyz, _ = self.workspace.clamp([p.x, p.y, p.z])
        goal_xyz, clamped, valid = clamp_to_workspace(
            [p.x, p.y, p.z], self._goal_pitch(q, box_xyz, cmd_rpy), self.workspace, self.reach)
        if not valid:
            self.get_logger().warn(
                f"Target [{p.x:.3f}, {p.y:.3f}, {p.z:.3f}]: no point inside both the workspace box and the arm reach "
                f"({self.reach.min_reach:.3f}..{self.reach.max_reach:.3f} m shoulder-wrist) near it: holding position.",
                throttle_duration_sec=2.0)
            return
        if clamped:
            self.get_logger().warn(
                f"Target [{p.x:.3f}, {p.y:.3f}, {p.z:.3f}] outside the workspace/reach: clamped to "
                f"[{goal_xyz[0]:.3f}, {goal_xyz[1]:.3f}, {goal_xyz[2]:.3f}].", throttle_duration_sec=2.0)
        dist = float(np.linalg.norm(goal_xyz - measured))
        if dist > self.max_target_distance:
            self.get_logger().warn(
                f"Target {dist:.3f} m away from the TCP (> {self.max_target_distance:.3f} m): rejected for safety.",
                throttle_duration_sec=2.0)
            return
        # Paso según el tiempo REAL desde el último comando (acotado al período nominal): si el ejecutor retrasa
        # un ciclo y luego dispara dos seguidos, el segundo paso es más corto y la velocidad nunca supera el límite.
        now = self._time()
        dt_nominal = 1.0 / self.control_rate_hz
        # Se cuenta desde que SALIÓ la última orden (_last_cmd_time se corrige al enviarla), más lo que suele tardar este cálculo: si un ciclo se demora, el siguiente da un paso más corto
        dt = dt_nominal if self._last_cmd_time <= 0.0 else min(max(now - self._last_cmd_time + 0.003, 0.0), dt_nominal)
        self._last_cmd_time = now
        ang_step = self.max_angular_speed * dt
        new_xyz = limit_step(cmd_xyz, goal_xyz, self.max_linear_speed * dt)
        if self.orientation_mode == "arm_plane":
            new_rpy = self._arm_plane_step(q, goal_xyz, cmd_xyz, cmd_rpy, new_xyz, ang_step)
        else:
            goal_rpy = list(project_orientation(q, self.orientation_mode, self.fixed_rpy, self.yaw_offset,
                                                fallback_yaw=cmd_rpy[2]))
            goal_rpy[2] = clamp_yaw_near(goal_rpy[2], cmd_rpy[2], self.yaw_min, self.yaw_max)
            new_rpy = [limit_angle_step(cmd_rpy[0], goal_rpy[0], ang_step),
                       limit_angle_step(cmd_rpy[1], goal_rpy[1], ang_step),
                       limit_angle_step(cmd_rpy[2], goal_rpy[2], ang_step, wrap=False)]
        new_q = self._cmd_q
        if self.ik is not None:
            t0 = time.perf_counter()
            if now - self._last_ik_time > 3.0 * dt_nominal:                # hubo una pausa: el brazo está quieto
                self.ik.rest()
            self._last_ik_time = now
            try:
                problem = self._too_close()
                if problem:
                    self._disarm(f"the arm is too close to itself: {problem}")
                    return
                new_xyz, new_rpy, new_q = self._make_room(cmd_xyz, cmd_rpy, new_xyz, new_rpy, self._goal_pitch(q, goal_xyz, cmd_rpy), dt)
            except Exception as exc:  # noqa: BLE001 - sin saber la distancia no se mueve
                self._disarm(f"the collision-aware kinematics failed: {exc!r}")
                return
            self._ik_ms.append(1000.0 * (time.perf_counter() - t0))
            if self._ik_ms[-1] > 700.0 * dt_nominal:
                self.get_logger().warn(f"The inverse kinematics took {self._ik_ms[-1]:.0f} ms of the {1000.0 * dt_nominal:.0f} ms of a cycle.", throttle_duration_sec=5.0)
        # Sin recorte adicional: goal_xyz ya está dentro del volumen y el paso avanza en línea recta hacia él
        # (recortar aquí produciría un salto si el brazo se armó fuera de la caja).

        self._publish_preview(new_xyz, new_rpy)
        if self.dry_run:
            with self._lock:
                self._cmd_xyz, self._cmd_rpy, self._cmd_q = new_xyz, new_rpy, new_q
                if self.simulate_robot_state:
                    self._measured_xyz, self._measured_rpy = new_xyz.copy(), tuple(new_rpy)
                    self._robot_state_time = self._time()
            return

        req = MoveCartesian.Request()
        req.pose = to_servo_pose(new_xyz, new_rpy)
        req.speed, req.acc, req.mvtime = self.servo_speed, self.servo_acc, 0.0
        self._servo_seq += 1
        seq = self._servo_seq
        self._servo_pending = True
        self._servo_sent_time = self._last_cmd_time = self._time()
        future = self._cli_servo_cartesian.call_async(req)
        future.add_done_callback(lambda f, x=new_xyz, r=new_rpy, s=seq, j=new_q: self._servo_done(f, x, r, s, j))

    def _goal_pitch(self, q, xyz, cmd_rpy):
        """Inclinación (en el plano del brazo) de la orientación que se ejecutará: define dónde queda la muñeca."""
        az = arm_azimuth(xyz)
        if self.orientation_mode == "arm_plane":
            return project_arm_plane(q, az, self.pitch_limits[0], self.pitch_limits[1])[0]
        rpy = project_orientation(q, self.orientation_mode, self.fixed_rpy, self.yaw_offset, fallback_yaw=cmd_rpy[2])
        return arm_plane_params(rpy_to_quat(*rpy), az)[0]

    def _arm_plane_step(self, q, goal_xyz, cmd_xyz, cmd_rpy, new_xyz, ang_step):
        """Paso de orientación en el espacio alcanzable del xArm5 (inclinación en el plano del brazo + giro).

        Se interpola en (pitch, yaw) y no en roll/pitch/yaw del controlador: con la garra inclinada esas tres
        componentes se acoplan y una interpolación por componente saldría del conjunto alcanzable. Cada pose enviada
        es exactamente alcanzable para la posición ``new_xyz`` (su acimut define el plano del brazo).
        """
        goal_pitch, goal_yaw, deviation = project_arm_plane(
            q, arm_azimuth(goal_xyz), self.pitch_limits[0], self.pitch_limits[1], self.yaw_offset)
        if deviation > self.arm_plane_warn_deviation:
            self.get_logger().warn(
                f"Target orientation {deviation:.3f} rad away from what the xArm5 can reach (tilt only in the arm "
                f"plane, |pitch| limits {self.pitch_limits}): projected.", throttle_duration_sec=2.0)
        cmd_pitch, cmd_yaw = arm_plane_params(rpy_to_quat(*cmd_rpy), arm_azimuth(cmd_xyz))
        # Fuera del rango: el límite más cercano al yaw ACTUAL (sin dar la vuelta cerca de ±pi; ver clamp_yaw_near)
        goal_yaw = clamp_yaw_near(goal_yaw, cmd_yaw, self.yaw_min, self.yaw_max)
        pitch = limit_angle_step(cmd_pitch, goal_pitch, ang_step, wrap=False)
        yaw = limit_angle_step(cmd_yaw, goal_yaw, ang_step, wrap=False)
        rpy = quat_to_rpy(arm_plane_quat(arm_azimuth(new_xyz), pitch, yaw))
        return list(continuous_rpy(rpy, cmd_rpy))

    def _servo_done(self, future, xyz, rpy, seq, joints=None):
        if seq != self._servo_seq or not self._servo_pending:
            return  # respuesta tardía de una llamada ya dada por fallida (timeout): se descarta
        self._servo_pending = False
        try:
            res = future.result()
        except Exception as exc:  # noqa: BLE001
            self._register_failure(f"set_servo_cartesian failed: {exc}")
            return
        if res is not None and res.ret == 0:
            with self._lock:
                self._cmd_xyz, self._cmd_rpy, self._cmd_q = xyz, rpy, joints
            self._consecutive_failures = 0
            return
        self._register_failure(f"set_servo_cartesian ret={getattr(res, 'ret', None)} ({getattr(res, 'message', '')})")

    # ------------------------------------------------------------------------------------------
    # Salidas: TF, estado del gripper, vista previa y estado
    # ------------------------------------------------------------------------------------------
    def _publish_preview(self, xyz, rpy):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in xyz)
        q = rpy_to_quat(*rpy)
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = (
            float(v) for v in q)
        self._pub_preview.publish(msg)

    def _publish_state(self):
        now = self.get_clock().now().to_msg()
        with self._lock:
            xyz, rpy = self._measured_xyz, self._measured_rpy
        if self.publish_tcp_tf and xyz is not None and self._robot_state_fresh():
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = self.base_frame
            t.child_frame_id = self.tcp_frame
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in xyz)
            q = rpy_to_quat(*rpy)
            (t.transform.rotation.x, t.transform.rotation.y,
             t.transform.rotation.z, t.transform.rotation.w) = (float(v) for v in q)
            self._tf.sendTransform(t)

        if self.gripper_type == "xarm_gripper" and not self.dry_run and self._gripper_real_pos is not None:
            policy_val = linear_map(self._gripper_real_pos, self.xarm_gripper_joint_open,
                                    self.xarm_gripper_joint_closed, self.gripper_policy_open,
                                    self.gripper_policy_closed)
        else:  # ventosa / sin gripper / dry-run: se informa el último comando aceptado
            policy_val = self.gripper_policy_closed if self._gripper_closed_cmd else self.gripper_policy_open
        js = JointState()
        js.header.stamp = now
        js.name = [self.gripper_state_joint_name]
        js.position = [float(policy_val)]
        self._pub_gripper_state.publish(js)

    def _publish_status(self):
        if self.simulate_robot_state:
            age = 0.0
        else:
            age = self._time() - self._robot_state_time if self._robot_state_time else float("inf")
        with self._lock:
            xyz, rpy = self._measured_xyz, self._measured_rpy
        pose = "pose=desconocida"
        if xyz is not None:
            pose = (f"tcp_xyz_m=[{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}] "
                    f"tcp_rpy_rad=[{rpy[0]:.3f}, {rpy[1]:.3f}, {rpy[2]:.3f}]")
        text = (f"armed={self._armed} dry_run={self.dry_run} simulated={self.simulate_robot_state} "
                f"robot_state_age_s={age:.2f} err={self._robot_err} warn={self._robot_warn} "
                f"mode={self._robot_mode} state={self._robot_state} gripper_closed={self._gripper_closed_cmd} "
                f"gripper_joint={self._gripper_real_pos} {pose} "
                f"mt_brake=0b{self._mt_brake:0{self.dof}b} mt_able=0b{self._mt_able:0{self.dof}b} "
                f"joints_rad={[round(v, 4) for v in self._joints] if self._joints else None} "
                f"orientation_mode={self.orientation_mode} "
                f"pitch_limits_rad=[{self.pitch_limits[0]:.4f},{self.pitch_limits[1]:.4f}] "
                f"yaw_limits_rad=[{self.yaw_min:.4f},{self.yaw_max:.4f}] yaw_offset_rad={self.yaw_offset:.4f}")
        fd_age = (self._time() - self._free_drive_last_hb) if self._free_drive_last_hb else float("inf")
        text += (f" free_drive={self._free_drive} free_drive_enabled={self.free_drive_enabled} "
                 f"payload_measured={self.free_drive_payload_measured} free_drive_age_s={fd_age:.1f} "
                 f"free_drive_exit_reason={self._free_drive_exit_reason.replace(' ', '_') or 'none'}")
        if self.ik is not None and self._joints is not None:
            d, a, b = self.ik.model.distance(self._joints)
            ms = np.percentile(self._ik_ms.copy(), [50, 99, 100]) if self._ik_ms else (0.0, 0.0, 0.0)
            text += (f" self_distance_mm={1000 * d:.1f} self_pair={a or 'none'}/{b or 'none'} ik_ms={ms[0]:.1f} ik_ms_p99={ms[1]:.1f} ik_ms_max={ms[2]:.1f} "
                     f"ik_note={self._ik_note.replace(' ', '_') or 'none'}")
        self._pub_status.publish(String(data=text))
        self._publish_free_drive(self._free_drive)


def main(args=None):
    # Python cambia de hilo cada 5 ms: el que calcula la orden esperaba hasta 35 ms a los que atienden los mensajes, y las órdenes salían a destiempo. Con 2, el cálculo entra en un turno
    sys.setswitchinterval(0.002)
    rclpy.init(args=args)
    node = XArm5Bridge()
    # Y la limpieza de memoria para todo unos 15 ms cada tanto: lo que ya está cargado no se vuelve a revisar
    gc.collect()
    gc.freeze()
    gc.set_threshold(50000, 50, 1000)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if node._armed:
            # El contexto ROS puede estar cerrado: no se llama a servicios. En modo servo, dejar de enviar
            # comandos deja el brazo detenido en su última posición.
            node._armed = False
            node.get_logger().warn("Node stopped while ARMED: the arm stays stopped in servo mode.")
        if node._free_drive:
            node.get_logger().error(
                "Node stopped with FREE-DRIVE active: the arm stays in manual mode until the driver stops (its "
                "destructor returns to position mode) or UFACTORY Studio / the emergency stop is used.")
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
