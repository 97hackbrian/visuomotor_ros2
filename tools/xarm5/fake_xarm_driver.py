#!/usr/bin/env python3
"""Driver xArm5 FALSO para probar xarm5_bridge sin hardware (mismas interfaces que xarm_api).

Imita el contrato del driver oficial (xarm_ros2, rama humble) que usa el puente:
  * Servicios en /<hw_ns>: motion_enable, set_mode, set_state, clean_error, set_servo_cartesian,
    set_servo_angle, set_gripper_enable, set_gripper_mode, set_gripper_speed, set_vacuum_gripper.
  * Acción /xarm_gripper/gripper_action (control_msgs/GripperCommand), posición 0 (abierto) .. 0.85 (cerrado).
  * Tópicos /<hw_ns>/robot_states (pose en mm/rad, mode, state, err) y /<hw_ns>/joint_states (drive_joint).
Como el controlador real, rechaza set_servo_cartesian (ret != 0) si mode != 1, state != 0 o hay error.

Frenos/motores: mt_brake/mt_able = 0 con motores deshabilitados (como el brazo real); motion_enable(8, 1) pone a 1 los
bits de los ejes 1..dof (bit 1 = freno liberado / motor habilitado, semántica del SDK) y motion_enable(8, 0) los borra.
Inyección de fallos (std_srvs/SetBool en /fake_xarm/...): inject_error, fail_servo, pause_states, slow_servo,
refuse_set_mode (set_mode devuelve ret=1 y no cambia el modo), drop_manual_mode (a los 0,1 s de entrar al modo 2 vuelve a modo 0 con err=37, como con el brazo agarrado), stuck_brake (el freno de J3 no se libera al habilitar; si ya estaba habilitado, se aplica de golpe).
Estadísticas: /fake_xarm/get_stats (std_srvs/Trigger, JSON en `message`).
Ángulos articulares: parámetro initial_joints_rad (por defecto home2) y /fake_xarm/set_joints (xarm_msgs/SetFloat32List)
para simular p. ej. J1 en +2*pi; set_servo_angle los actualiza; se publican en RobotMsg.angle y joint_states.

Free-Drive simulado (modo 2, "mano"): al entrar al modo 2 el brazo falso se desplaza solo, como lo movería una persona:
tras fd_delay_s empieza un perfil de mínimo jerk de fd_move_s segundos (perfiles rotativos en fd_profiles; fd_wobble_mm/fd_wobble_hz > 0 agregan una oscilación de velocidad variable: 6 floats por
perfil, dx dy dz en mm y droll dpitch dyaw en rad); state = 1 mientras se mueve y 2 en reposo. Servicios set_tcp_load y
set_teach_sensitivity (dejan state = 5 hasta set_state(0), como el controlador) y /fake_xarm/force_mode (SetInt16:
fija el modo sin pasar por el modo 2 simulado).

Uso (dentro del contenedor Jetson):  python3 tools/xarm5/fake_xarm_driver.py
"""

from __future__ import annotations

import json
import math
import random
import threading
import time

import rclpy
from control_msgs.action import GripperCommand
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool, Trigger
from xarm_msgs.msg import RobotMsg
from xarm_msgs.srv import Call, MoveCartesian, MoveJoint, SetFloat32, SetFloat32List, SetInt16, SetInt16ById
from xarm_msgs.srv import SetTcpLoad, VacuumGripperCtrl

FAKE_ERROR_CODE = 22  # C22 (autocolisión), visto en los logs reales del brazo


class FakeXArmDriver(Node):
    def __init__(self):
        super().__init__("fake_xarm_driver")
        self.declare_parameter("hw_ns", "xarm")
        self.declare_parameter("initial_pose_mm_rad", [250.0, 0.0, 400.0, math.pi, 0.0, 0.0])
        self.declare_parameter("home_pose_mm_rad", [250.0, 0.0, 400.0, math.pi, 0.0, 0.0])
        self.declare_parameter("state_rate_hz", 100.0)
        self.declare_parameter("dof", 5)
        self.declare_parameter("stuck_brake_joint", 3)
        self.declare_parameter("initial_joints_rad", [-0.0010, -0.5001, -0.2717, 1.0231, -0.0022])
        self.declare_parameter("fd_delay_s", 1.0)
        self.declare_parameter("fd_move_s", 6.0)
        self.declare_parameter("fd_noise_mm", 0.0)
        self.declare_parameter("fd_wobble_mm", 0.0)    # oscilación extra de x, y y yaw durante el movimiento (0 = apagada)
        self.declare_parameter("fd_wobble_hz", 0.0)
        self.declare_parameter("fd_profiles", [100.0, -50.0, -400.0, 0.0, 0.35, 0.4,
                                               180.0, 80.0, -420.0, 0.0, 0.25, -0.5,
                                               60.0, 120.0, -380.0, 0.0, 0.4, 1.0])
        self.fd_delay = float(self.get_parameter("fd_delay_s").value)
        self.fd_move = max(float(self.get_parameter("fd_move_s").value), 1e-3)
        self.fd_noise = float(self.get_parameter("fd_noise_mm").value)
        self.fd_wobble_mm = float(self.get_parameter("fd_wobble_mm").value)
        self.fd_wobble_hz = float(self.get_parameter("fd_wobble_hz").value)
        flat = [float(v) for v in self.get_parameter("fd_profiles").value]
        if not flat or len(flat) % 6 != 0:
            raise ValueError("fd_profiles debe tener 6*n valores (dx, dy, dz mm; droll, dpitch, dyaw rad)")
        self.fd_profiles = [flat[i:i + 6] for i in range(0, len(flat), 6)]
        self.fd_entries, self.fd_t0, self.fd_profile_index = 0, None, None
        self.fd_start_pose, self.fd_start_joints, self.fd_disp = None, None, None
        self.dof = int(self.get_parameter("dof").value)
        self.stuck_joint = int(self.get_parameter("stuck_brake_joint").value)
        ns = "/" + self.get_parameter("hw_ns").value.strip("/")
        self.home_pose = list(self.get_parameter("home_pose_mm_rad").value)

        self.lock = threading.Lock()
        self.pose = list(self.get_parameter("initial_pose_mm_rad").value)
        self.mode, self.state, self.err = 0, 4, 0
        self.mt_brake, self.mt_able = 0, 0   # motores deshabilitados y frenos aplicados (estado real medido)
        self.gripper = 0.0
        self.joints = [float(v) for v in self.get_parameter("initial_joints_rad").value]
        self.vacuum_on = False
        self.stuck_release_after, self.stuck_attempts = -1, 0
        self.faults = {"fail_servo": False, "pause_states": False, "slow_servo": False, "stuck_brake": False,
                       "refuse_set_mode": False, "drop_manual_mode": False}
        self.stats = {"motion_enable": 0, "set_mode": [], "set_state": [], "clean_error": 0,
                      "servo_ok": 0, "servo_rejected": 0, "max_step_mm": 0.0, "last_servo_pose": None,
                      "set_servo_angle": [], "gripper_enable": 0, "gripper_mode": 0, "gripper_speed": None,
                      "gripper_goals": [], "vacuum": [], "motion_enable_calls": [],
                      "set_mode_refused": 0, "tcp_load": None, "teach_sensitivity": None}

        cb = ReentrantCallbackGroup()
        srv = lambda t, name, fn: self.create_service(t, f"{ns}/{name}", fn, callback_group=cb)
        srv(SetInt16ById, "motion_enable", self._motion_enable)
        srv(SetInt16, "set_mode", self._set_mode)
        srv(SetInt16, "set_state", self._set_state)
        srv(Call, "clean_error", self._clean_error)
        srv(MoveCartesian, "set_servo_cartesian", self._servo_cartesian)
        srv(MoveJoint, "set_servo_angle", self._servo_angle)
        srv(SetInt16, "set_gripper_enable", self._gripper_enable)
        srv(SetInt16, "set_gripper_mode", self._gripper_mode)
        srv(SetFloat32, "set_gripper_speed", self._gripper_speed)
        srv(VacuumGripperCtrl, "set_vacuum_gripper", self._vacuum)
        srv(SetTcpLoad, "set_tcp_load", self._set_tcp_load)
        srv(SetInt16, "set_teach_sensitivity", self._set_teach_sensitivity)
        self.create_service(SetInt16, "/fake_xarm/force_mode", self._force_mode, callback_group=cb)
        for name in ("inject_error", "fail_servo", "pause_states", "slow_servo", "stuck_brake", "refuse_set_mode",
                     "drop_manual_mode"):
            self.create_service(SetBool, f"/fake_xarm/{name}", lambda req, res, n=name: self._fault(n, req, res),
                                callback_group=cb)
        self.create_service(Trigger, "/fake_xarm/get_stats", self._get_stats, callback_group=cb)
        self.create_service(SetFloat32List, "/fake_xarm/set_joints", self._set_joints, callback_group=cb)
        self.create_service(SetFloat32List, "/fake_xarm/set_gripper", self._set_gripper, callback_group=cb)
        self.create_service(SetInt16, "/fake_xarm/set_stuck_release_after", self._set_stuck_release_after,
                            callback_group=cb)
        ActionServer(self, GripperCommand, "/xarm_gripper/gripper_action", self._gripper_execute,
                     goal_callback=lambda _g: GoalResponse.ACCEPT,
                     cancel_callback=lambda _g: CancelResponse.ACCEPT, callback_group=cb)

        self.pub_state = self.create_publisher(RobotMsg, f"{ns}/robot_states", 10)
        self.pub_joints = self.create_publisher(JointState, f"{ns}/joint_states", 10)
        self.create_timer(1.0 / float(self.get_parameter("state_rate_hz").value), self._publish, callback_group=cb)
        self.get_logger().info(f"Driver xArm FALSO listo en {ns} (sin hardware).")

    # --- servicios del "controlador" ---------------------------------------------------------
    def _all_axes(self):
        return (1 << self.dof) - 1

    def _motion_enable(self, req, res):
        """id 8 = todas las juntas; 1..dof = una junta. Con stuck_brake, el freno de stuck_joint no se libera hasta
        el intento número stuck_release_after (-1 = nunca) de habilitar esa junta."""
        self.stats["motion_enable"] += 1
        self.stats["motion_enable_calls"].append([int(req.id), int(req.data)])
        joints = list(range(1, self.dof + 1)) if req.id == 8 else [int(req.id)]
        with self.lock:
            for j in joints:
                bit = 1 << (j - 1)
                if req.data:
                    self.mt_able |= bit
                    self.mt_brake |= bit
                    if self.faults["stuck_brake"] and j == self.stuck_joint:
                        self.stuck_attempts += 1
                        if self.stuck_release_after < 0 or self.stuck_attempts < self.stuck_release_after:
                            self.mt_brake &= ~bit
                else:
                    self.mt_able &= ~bit
                    self.mt_brake &= ~bit
        res.ret = 0
        return res

    def _set_stuck_release_after(self, req, res):
        with self.lock:
            self.stuck_release_after = int(req.data)
            self.stuck_attempts = 0
        res.ret = 0
        return res

    def _set_mode(self, req, res):
        if self.faults["refuse_set_mode"]:  # el controlador rechaza el cambio de modo (ret=1, el modo no cambia)
            self.stats["set_mode_refused"] += 1
            res.ret, res.message = 1, "rechazado (fallo inyectado refuse_set_mode)"
            return res
        with self.lock:
            if req.data == 2 and self.mode != 2:
                # Entrada al modo manual: se fija el origen y el perfil de la "mano" (rotan entre fd_profiles).
                k = self.fd_entries
                self.fd_entries += 1
                self.fd_profile_index = k % len(self.fd_profiles)
                self.fd_disp = self.fd_profiles[self.fd_profile_index]
                self.fd_t0 = time.time()
                self.fd_start_pose = list(self.pose)
                self.fd_start_joints = list(self.joints)
            self.mode = req.data
            if req.data == 2 and self.faults["drop_manual_mode"]:
                # Como con el brazo agarrado al entrar: el controlador marca C37 y vuelve a modo 0 a los ~0,1 s.
                threading.Timer(0.1, self._drop_manual_mode).start()
        self.stats["set_mode"].append(req.data)
        res.ret = 0
        return res

    def _drop_manual_mode(self):
        with self.lock:
            if self.mode == 2:
                self.mode, self.err, self.state = 0, 37, 4

    def _set_tcp_load(self, req, res):
        with self.lock:
            self.stats["tcp_load"] = [round(float(req.weight), 4), [round(float(v), 3) for v in req.center_of_gravity]]
            self.state = 5  # CONFIG_CHANGED hasta set_state(0)
        res.ret, res.message = 0, "ok"
        return res

    def _set_teach_sensitivity(self, req, res):
        with self.lock:
            self.stats["teach_sensitivity"] = int(req.data)
            self.state = 5
        res.ret = 0
        return res

    def _force_mode(self, req, res):
        """Fija el modo sin pasar por la simulación del modo 2 (para probar 'el robot dejó el modo manual')."""
        with self.lock:
            self.mode = int(req.data)
        res.ret = 0
        return res

    def _set_state(self, req, res):
        with self.lock:
            self.state = req.data
        self.stats["set_state"].append(req.data)
        res.ret = 0
        return res

    def _clean_error(self, req, res):
        with self.lock:
            self.err = 0
        self.stats["clean_error"] += 1
        res.ret = 0
        return res

    def _servo_cartesian(self, req, res):
        if self.faults["slow_servo"]:
            time.sleep(1.0)
        with self.lock:
            ok = (self.mode == 1 and self.state == 0 and self.err == 0 and not self.faults["fail_servo"]
                  and self.mt_able == self._all_axes() and self.mt_brake == self._all_axes()
                  and len(req.pose) >= 6 and all(math.isfinite(v) for v in req.pose))
            if ok:
                step = math.dist(self.pose[:3], list(req.pose[:3]))
                self.stats["max_step_mm"] = max(self.stats["max_step_mm"], step)
                self.pose = [float(v) for v in req.pose[:6]]
                self.stats["servo_ok"] += 1
                self.stats["last_servo_pose"] = [round(v, 3) for v in self.pose]
            else:
                self.stats["servo_rejected"] += 1
        res.ret = 0 if ok else 1
        res.message = "ok" if ok else "rechazado (modo/estado/error/fallo inyectado)"
        return res

    def _servo_angle(self, req, res):
        self.stats["set_servo_angle"].append([round(v, 3) for v in req.angles])
        with self.lock:
            ok = (self.mode == 0 and self.err == 0 and len(req.angles) >= self.dof
                  and self.mt_able == self._all_axes() and self.mt_brake == self._all_axes())
            if ok:
                self.pose = list(self.home_pose)
                self.joints = [float(v) for v in req.angles[:self.dof]]
        res.ret = 0 if ok else 1
        return res

    def _set_joints(self, req, res):
        with self.lock:
            self.joints = [float(v) for v in req.datas[:self.dof]]
            if self.mode == 2 and self.fd_start_joints is not None:  # la "mano" parte de las juntas nuevas
                self.fd_start_joints = list(self.joints)
        res.ret = 0
        return res

    def _set_gripper(self, req, res):
        """Deja el gripper donde quedaría al sujetar algo (posición en escala de drive_joint)."""
        self.gripper = float(req.datas[0])
        res.ret = 0
        return res

    def _gripper_enable(self, req, res):
        self.stats["gripper_enable"] += 1
        res.ret = 0
        return res

    def _gripper_mode(self, req, res):
        self.stats["gripper_mode"] += 1
        res.ret = 0
        return res

    def _gripper_speed(self, req, res):
        self.stats["gripper_speed"] = req.data
        res.ret = 0
        return res

    def _vacuum(self, req, res):
        self.vacuum_on = bool(req.on)
        self.stats["vacuum"].append(bool(req.on))
        res.ret = 0
        return res

    def _gripper_execute(self, goal_handle):
        target = float(goal_handle.request.command.position)
        self.stats["gripper_goals"].append(round(target, 3))
        start = self.gripper
        for i in range(1, 11):  # ~0.3 s de movimiento
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                return GripperCommand.Result()
            self.gripper = start + (target - start) * i / 10.0
            time.sleep(0.03)
        goal_handle.succeed()
        result = GripperCommand.Result()
        result.position = self.gripper
        result.reached_goal = True
        return result

    # --- fallos y estadísticas ---------------------------------------------------------------
    def _fault(self, name, req, res):
        if name == "inject_error":
            with self.lock:
                self.err = FAKE_ERROR_CODE if req.data else 0
                if req.data:
                    self.state = 4  # el controlador real pasa a estado detenido ante un error
        else:
            self.faults[name] = bool(req.data)
            if name == "stuck_brake" and req.data:
                with self.lock:  # el freno se aplica en un eje mientras los motores siguen habilitados
                    self.mt_brake &= ~(1 << (self.stuck_joint - 1))
        res.success, res.message = True, f"{name}={req.data}"
        return res

    def _get_stats(self, _req, res):
        with self.lock:
            data = dict(self.stats, mode=self.mode, state=self.state, err=self.err, pose=self.pose, joints=self.joints,
                        mt_brake=self.mt_brake, mt_able=self.mt_able, fd_entries=self.fd_entries, fd_t0=self.fd_t0,
                        fd_profile_index=self.fd_profile_index,
                        gripper=self.gripper, vacuum_on=self.vacuum_on)
        res.success, res.message = True, json.dumps(data)
        return res

    def _simulate_hand(self):
        """Mueve la pose/juntas falsas como una mano en modo manual (llamar con self.lock tomado)."""
        u = min(max((time.time() - self.fd_t0 - self.fd_delay) / self.fd_move, 0.0), 1.0)
        s = u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)  # mínimo jerk
        d = self.fd_disp
        p0 = self.fd_start_pose
        pose = [p0[0] + s * d[0], p0[1] + s * d[1], p0[2] + s * d[2],
                p0[3] + s * d[3], p0[4] + s * d[4], p0[5] + s * d[5]]
        if self.fd_wobble_mm > 0.0 and self.fd_wobble_hz > 0.0 and 0.0 < u < 1.0:
            # velocidad variable (para estimar el desfase cámara-robot): envolvente sin^2 que vale 0 al empezar y al parar
            tt = time.time() - self.fd_t0 - self.fd_delay
            env = math.sin(math.pi * u) ** 2
            w = 2.0 * math.pi * self.fd_wobble_hz * tt
            pose[0] += self.fd_wobble_mm * env * math.sin(w)
            pose[1] += self.fd_wobble_mm * env * math.sin(1.3 * w + 1.0)
            pose[5] += self.fd_wobble_mm / 100.0 * env * math.sin(0.7 * w + 2.0)
        if self.fd_noise > 0.0:
            for i in range(3):
                pose[i] += random.gauss(0.0, self.fd_noise)
        self.pose = pose
        az0 = math.atan2(p0[1], p0[0])
        az = math.atan2(pose[1], pose[0])
        joints = list(self.fd_start_joints)
        joints[0] += az - az0
        if len(joints) >= 5:
            joints[4] += s * d[5]
        self.joints = joints
        self.state = 1 if 0.0 < u < 1.0 else 2

    def _publish(self):
        if self.faults["pause_states"]:
            return
        with self.lock:
            if self.mode == 2 and self.err == 0 and self.fd_t0 is not None:
                self._simulate_hand()
            msg = RobotMsg()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.state, msg.mode, msg.err = self.state, self.mode, self.err
            msg.mt_brake, msg.mt_able = self.mt_brake, self.mt_able
            msg.angle = [float(v) for v in self.joints]
            msg.pose = [float(v) for v in self.pose]
        self.pub_state.publish(msg)
        js = JointState()
        js.header.stamp = msg.header.stamp
        js.name = ["joint1", "joint2", "joint3", "joint4", "joint5", "drive_joint"]
        js.position = [float(v) for v in self.joints] + [float(self.gripper)]
        self.pub_joints.publish(js)


def main():
    rclpy.init()
    node = FakeXArmDriver()
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
