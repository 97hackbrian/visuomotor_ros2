"""Lo que hace xarm5_bridge con cada objetivo, sin ROS: caja de trabajo y alcance, tope de velocidad y orientación en el plano del brazo.

Usa las mismas funciones que el nodo real (``xarm5_interface.py``) y le habla a una caja de control virtual (``virtual_control_box.py``). Lo comparten el
grabador (``record_demos.py``, dentro de Isaac) y el ensayo sin simulador (``ensayo_numerico.py``). El estado de los expertos es
``[x, y, z, inclinación, giro]`` de la brida en link_base; la inclinación lleva el signo contrario al ``pitch`` del puente.
"""
import struct
from pathlib import Path

import numpy as np
import self_collision as S
import virtual_control_box as B
import xarm5_interface as I
import yaml


def flange(joints):
    """Estado de la brida que ven los expertos, desde las cinco juntas."""
    m = B.forward(list(joints))
    pitch, yaw = I.arm_plane_params(I.rpy_to_quat(*m[3:]), I.arm_azimuth(m[:3]))
    return np.array([*m[:3], -pitch, yaw])


def quat_of(q):
    return I.arm_plane_quat(I.arm_azimuth(q[:3]), -q[3], q[4])


class Bridge:
    """``files``: YAML de xarm5_bridge, el último manda. ``limits``: ``lineal_m_s``, ``angular_rad_s`` y, si la simulación usa otra, ``brida_z_min_m``. ``tick()`` se llama ``hz`` veces por segundo."""

    def __init__(self, files, limits, box):
        g = {}
        for f in files:
            with open(f) as h:
                g.update(yaml.safe_load(h)["xarm5_bridge"]["ros__parameters"])
        g["workspace_z_min"] = limits.get("brida_z_min_m", g["workspace_z_min"])
        self.boxed = I.WorkspaceLimits(*(g[f"workspace_{k}"] for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max", "min_radius_xy", "max_radius_xy")))
        self.reach = I.ReachLimit(g["workspace_shoulder_xyz_m"], g["workspace_wrist_offset_m"], g["workspace_max_reach_m"], g["workspace_min_reach_m"])
        self.pitch, self.yaw = (g["arm_plane_pitch_min"], g["arm_plane_pitch_max"]), (g["yaw_min"], g["yaw_max"])
        self.hz, self.far, self.home = g["control_rate_hz"], g["max_target_distance_m"], g["home3_joints_rad"]
        self.closed, self.opened = g["xarm_gripper_joint_closed"], 0.0        # rad de la garra: cerrada y abierta (0 = del todo, 89 mm)
        self.rpm, self.target, self.on = g["xarm_gripper_speed"], None, False
        self.limits, self.box = limits, box
        name = g.get("self_collision_file")                                   # la misma cinemática que el puente real: conoce el acople, la cámara y la garra
        self.ik = S.load(S.find(name, *(str(Path(f).parent) for f in files))) if name else None
        self.plan, self.q, self.note = self.ik and self.ik.planner(), None, ""

    def clamp(self, xyz, quat):
        near = self.boxed.clamp(xyz)[0]
        return I.clamp_to_workspace(xyz, I.project_arm_plane(quat, I.arm_azimuth(near), *self.pitch)[0], self.boxed, self.reach)

    def reachable(self, goal):
        """¿El puente deja llegar a ``goal`` sin recortarlo, y sin que el brazo se acerque demasiado a sí mismo, tampoco desde donde baja la garra?"""
        real, _, valid = self.clamp(goal[:3], quat_of(goal))
        if not (valid and self.pitch[0] < -goal[3] < self.pitch[1] and np.linalg.norm(real - goal[:3]) < 5e-4):
            return False
        r = max(float(np.hypot(goal[0], goal[1])), 1e-9)
        up = np.array([-np.sin(goal[3]) * goal[0] / r, -np.sin(goal[3]) * goal[1] / r, np.cos(goal[3])])
        return self.plan is None or self.plan.can_approach([*goal[:3], -goal[3], goal[4]], [h * up for h in (0.0, 0.02, 0.04, 0.06)], self.home[4], self.home)

    def self_distance(self, joints):
        """Menor distancia entre dos partes del robot (m) y cuáles son, con las juntas que se le den."""
        return self.ik.model.distance(joints) if self.ik else (float("nan"), "", "")

    def arm(self):
        c = self.box
        with c.lock:
            c.err = c.warn = 0
            c.mt_able = c.mt_brake = 0x1F
            c.mode, c.state, c.servo_goal = B.MODE_SERVO, 0, None
            c.grip_on, c.grip_rpm = True, float(self.rpm)
            m = B.forward(c.meas_q)
            self.q = list(c.meas_q)
        if self.ik:
            self.ik.rest()
        self.xyz, self.rpy, self.target, self.on, self.note, self.made_room = np.array(m[:3]), list(m[3:]), None, True, "", 0
        self.slowed = 0

    def grip(self, close):
        with self.box.lock:
            self.box.grip_goal = B.G_OPEN - 1000.0 * (self.closed if close else self.opened)

    def tick(self):
        if not self.on or self.target is None:
            return
        xyz, quat = self.target
        goal, _, valid = self.clamp(xyz, quat)
        if not valid or np.linalg.norm(goal - np.array(B.forward(self.box.meas_q)[:3])) > self.far:
            return
        new, w = I.limit_step(self.xyz, goal, self.limits["lineal_m_s"] / self.hz), self.limits["angular_rad_s"] / self.hz
        gp, gy, _ = I.project_arm_plane(quat, I.arm_azimuth(goal), *self.pitch)
        cp, cy = I.arm_plane_params(I.rpy_to_quat(*self.rpy), I.arm_azimuth(self.xyz))
        gy = I.clamp_yaw_near(gy, cy, *self.yaw)
        pitch, yaw, joints = I.limit_angle_step(cp, gp, w, wrap=False), I.limit_angle_step(cy, gy, w, wrap=False), None
        if self.ik:
            pose, joints, self.note = self.ik.step(self.q, [*self.xyz, cp, cy], [*new, pitch, yaw], 1.0 / self.hz, self.limits["angular_rad_s"], gp, self.yaw, self.pitch)
            new, pitch, yaw = pose[:3], float(pose[3]), float(pose[4])
            self.made_room += self.note not in ("", S.SPEED)                  # órdenes en que tuvo que apartar el brazo de sí mismo, y en que lo frenó la velocidad de una junta
            self.slowed += self.note == S.SPEED
        q = I.arm_plane_quat(I.arm_azimuth(new), pitch, yaw)
        rpy = list(I.continuous_rpy(I.quat_to_rpy(q), self.rpy))
        with self.box.lock:
            self.box._command(B.MOVE_SERVO_CART, struct.pack("<9f", *map(float, I.to_servo_pose(new, rpy)), 0.0, 0.0, 0.0))
            ok = not self.box.err
        if ok:
            self.xyz, self.rpy, self.q = new, rpy, joints or self.q
