#!/usr/bin/env python3
"""Caja de control VIRTUAL del xArm5 (XF1305): habla el protocolo de red de la caja real de UFACTORY.

El driver oficial (``xarm_ros2`` / ``xarm_api``) se conecta a ella como al robot, cambiando solo ``robot_ip``. Todo lo de
arriba (``xarm5_bridge``, ``pose_smoother``, ``policy_node``, recolector) queda igual que con el robot real.

Módulo de Python puro (biblioteca estándar), sin ROS ni Isaac, con dos usos:
  * dentro del Script Node del USD: ``step(dt)`` en cada paso de física (tiempo SIMULADO), ``joint_targets()`` -> mando de
    la articulación y ``set_measured(q, dq, tau)`` <- posiciones medidas;
  * suelta, en tiempo real, para probar el driver sin simulación:
        sudo python3 tools/sim/celda_xarm5/virtual_control_box.py --ip 127.0.0.5      (el puerto 502 pide root)

Formato: SDK oficial (MIT, xarm_sdk/cxx: uxbus_cmd_tcp.cc, uxbus_cmd.cc, report_data.cc). Puertos:
  502    comandos: [transacción u16][protocolo u16 = 2][largo u16][registro u8][datos] -> misma cabecera + estado u8 + datos
  30003  estado "dev" a 100 Hz (135 bytes: estado, juntas, pose, par, fuerza)
  30002  estado "rich" a 5 Hz (frenos, motores, errores, carga, versión)     30001  estado "normal" a 5 Hz
Enteros en big endian y float32 en little endian, como el SDK.

Imita lo que usan el puente y el recolector: habilitar motores, modos 0 (posición), 1 (servo) y 2 (manual), estados, borrar
errores, set_servo_angle, set_servo_cartesian, carga del TCP, sensibilidad y lecturas. Rechaza como la caja real:
movimiento sin motores, con error o en otro modo, C23 (límite articular) y C24 (velocidad articular).
Gripper xArm (AG1011 = G1) por el RS485 de la herramienta (Modbus dentro del puerto 502): habilitar, modo, velocidad, posición
(850 = abierto, 0 = cerrado) y lectura; sin gripper contesta C19, como la caja real. Al terminar un movimiento manda el
aviso (unidad 0xFF) que espera el SDK con firmware >= 2.0.102.
Colisión (C31): con juntas medidas (Isaac), si una junta queda lejos de su referencia más de lo que permite la sensibilidad
(``set_collision_sensitivity``, 0 = apagada), descontado el atraso normal del seguimiento, durante ``COLLISION_HOLD_S``, la caja se detiene con C31 y la referencia queda en la
pose medida. Los umbrales son nuestros, no del fabricante: la caja real compara la corriente con su modelo dinámico.
Rango cartesiano (C35, "Safety Boundary Limit"): ``set_reduced_tcp_boundary`` (registro 52, seis int32 en mm) y
``set_fence_mode`` (59). Con la cerca encendida, un destino fuera de la caja se rechaza con C35 y el TCP medido fuera de ella
también la detiene. ``get_reduced_states`` (53) lo devuelve en el formato de 79 bytes.
Rango por articulación: ``set_reduced_joint_range`` (58, catorce float32: mínimo y máximo de cada junta) rige con ``set_reduced_mode(1)`` (50). Fuera de él la caja se detiene con C23, como en los límites de
fábrica: el manual (Developer Manual v2.0.1) dice que el modo reducido limita el rango, pero no con qué error; falta verlo en el brazo real. Guarda también las velocidades del modo reducido (47, 48), la
detección de choque propio (77) y la forma de la herramienta (78: la caja real solo admite formas fijas, un cilindro o un prisma, no una malla), pero no las aplica: aquí el choque lo pone la física de Isaac.
Un comando no implementado se contesta "inválido" y queda en ``unknown``.
"""
from __future__ import annotations

import argparse
import math
import socket
import struct
import threading
import time
from collections import Counter, deque

# --- Registros (uxbus_cmd_config.h) ---
GET_VERSION, GET_ROBOT_SN, CHECK_VERIFY = 1, 2, 3
MOTION_EN, SET_STATE, GET_STATE, GET_CMDNUM, GET_ERROR, CLEAN_ERR, CLEAN_WAR, SET_BRAKE, SET_MODE = 11, 12, 13, 14, 15, 16, 17, 18, 19
MOVE_JOINT, MOVE_JOINTB, MOVE_SERVOJ, MOVE_SERVO_CART = 23, 24, 29, 30
SET_REDUCED_MODE, GET_REDUCED_MODE, SET_LIMIT_XYZ, GET_REDUCED_STATE, SET_FENCE_ON = 50, 49, 52, 53, 59
SET_REDUCED_TCP_SPEED, SET_REDUCED_JOINT_SPEED, SET_REDUCED_JOINT_RANGE, SET_SELF_COLLISION, SET_COLLISION_TOOL = 47, 48, 58, 77, 78
SET_TCP_OFFSET, SET_LOAD_PARAM, SET_COLLIS_SENS, SET_TEACH_SENS = 35, 36, 37, 38
GET_TCP_POSE, GET_JOINT_POS, GET_JOINT_TAU, SERVO_DBMSG, GET_HD_TYPES = 41, 42, 55, 106, 141
RS485_RTU, TGPIO_W16B, TGPIO_R16B = 124, 127, 128
SET_FEEDBACK_TYPE = 254
# Registros Modbus del gripper (servo3_config.h)
G_ENABLE, G_MODE, G_SPEED, G_TARGET, G_POS, G_ERR, G_CLEAN, G_STATUS, G_BAUD = 0x0100, 0x0101, 0x0303, 0x0700, 0x0702, 0x000F, 0x0109, 0x0000, 0x0A0B
G_VERSION = {0x0801: 3, 0x0802: 4, 0x0803: 3}
BAUD_2M_INDEX = 11                              # posición de 2 000 000 en BAUDRATES del SDK
G_OPEN, G_CLOSED = 850.0, 0.0

ST_NOT_READY, ST_INVALID, ST_ERROR, ST_WARN = 0x10, 0x08, 0x40, 0x20
MODE_POSITION, MODE_SERVO, MODE_TEACH = 0, 1, 2
ERR_TOOL_COMM, ERR_JOINT_LIMIT, ERR_JOINT_SPEED, ERR_COLLISION, ERR_BOUNDARY = 19, 23, 24, 31, 35
# Desvío articular (rad) que dispara C31 por sensibilidad 1..5, descontado el atraso normal del seguimiento. Medidos en Isaac
# (2026-12-30, check_collision.py): sin choque, el desvío es atraso puro, COLLISION_LAG_S x velocidad de la referencia
# (0,011 rad a 1 rad/s, 0,021 a 2 rad/s). Descontado ese atraso, el movimiento libre deja como máximo 0,0073 rad (a 3 rad/s); la
# garra apoyada en la mesa con el pedido 0,8 cm más abajo, 0,0175 rad en J2, y 3 cm más abajo, 0,046. La sensibilidad 3 (la de
# fábrica) salta con ~1 cm de recorrido bloqueado; la 5 deja 1,6 veces de margen sobre el movimiento libre.
# El umbral es nuestro: la caja real compara la corriente con su modelo dinámico, y estos valores no están medidos en el brazo real.
COLLISION_DEVIATION_RAD = {1: 0.040, 2: 0.030, 3: 0.020, 4: 0.015, 5: 0.012}
COLLISION_LAG_S = 0.011
COLLISION_HOLD_S = 0.10
DEPURAR_DESVIO = False                          # True: imprime cada segundo el desvío articular máximo (para medir umbrales en Isaac)
FB_MOTION_FINISH = 2

# --- Cinemática nominal del XF1305 en el plano del brazo (r, z), en metros (URDF xarm5 de xarm_ros2) ---
SHOULDER_Z, UPPER, FORE, WRIST = 0.267, (0.0535, 0.2845), (0.0775, -0.3425), (0.076, -0.097)
# Límites del Hardware Manual v2.7.1 para el XF1305 (los mismos de xarm5_real_params.yaml), rad
JOINT_LOWER = (-6.283185, -2.042035, -3.822271, -1.692969, -6.283185)
JOINT_UPPER = (6.283185, 2.024582, 0.174533, 3.141593, 6.283185)
MAX_JOINT_SPEED = math.pi


def _rot(a, v):
    c, s = math.cos(a), math.sin(a)
    return v[0] * c + v[1] * s, -v[0] * s + v[1] * c


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def forward(q):
    """Juntas -> (x, y, z [m], roll, pitch, yaw [rad]) en la convención del controlador (R = Rz Ry Rx)."""
    p2, p3, p4 = q[1], q[1] + q[2], q[1] + q[2] + q[3]
    a, b, c = _rot(p2, UPPER), _rot(p3, FORE), _rot(p4, WRIST)
    r, z = a[0] + b[0] + c[0], SHOULDER_Z + a[1] + b[1] + c[1]
    # R = Rz(J1) · Ry(pitch) · Rz(-J5) · Rx(pi)
    c1, s1, cp, sp, cy, sy = math.cos(q[0]), math.sin(q[0]), math.cos(p4), math.sin(p4), math.cos(-q[4]), math.sin(-q[4])
    m = [[c1 * cp * cy - s1 * sy, c1 * cp * sy + s1 * cy, -c1 * sp],
         [s1 * cp * cy + c1 * sy, s1 * cp * sy - c1 * cy, -s1 * sp],
         [-sp * cy, -sp * sy, -cp]]
    pitch = math.asin(max(-1.0, min(1.0, -m[2][0])))
    roll, yaw = math.atan2(m[2][1], m[2][2]), math.atan2(m[1][0], m[0][0])
    return r * c1, r * s1, z, roll, pitch, yaw


def inverse(pose, q_ref):
    """(x, y, z, roll, pitch, yaw) -> juntas cerca de ``q_ref``, o None si no se alcanza. El eje de la herramienta se proyecta
    al plano vertical del brazo (5 GDL); el puente ya manda poses proyectadas."""
    x, y, z, ro, pi_, ya = pose
    cr, sr, cp, sp, cy, sy = math.cos(ro), math.sin(ro), math.cos(pi_), math.sin(pi_), math.cos(ya), math.sin(ya)
    tool = (cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr)          # eje Z de la herramienta en la base
    xt = (cy * cp, sy * cp, -sp)                                               # eje X de la herramienta
    az = math.atan2(y, x)
    az += 2 * math.pi * round((q_ref[0] - az) / (2 * math.pi))
    ca, sa = math.cos(az), math.sin(az)
    pitch = math.atan2(-(tool[0] * ca + tool[1] * sa), -tool[2])
    # Rz(-J5) = Ry(-pitch) Rz(-az) R Rx(-pi): su primera columna da el giro de la herramienta
    vx, vy, vz = xt[0] * ca + xt[1] * sa, -xt[0] * sa + xt[1] * ca, xt[2]
    j5 = -math.atan2(vy, vx * math.cos(pitch) - vz * math.sin(pitch))
    j5 += 2 * math.pi * round((q_ref[4] - j5) / (2 * math.pi))
    w = _rot(pitch, WRIST)
    r, h = math.hypot(x, y) - w[0], z - SHOULDER_Z - w[1]
    l1, l2, d = math.hypot(*UPPER), math.hypot(*FORE), math.hypot(r, h)
    if not abs(l1 - l2) < d < l1 + l2:
        return None
    a1, a2 = math.atan2(UPPER[0], UPPER[1]), math.atan2(FORE[0], FORE[1])      # ángulo de cada eslabón desde +z en q = 0
    base = math.atan2(r, h)
    k = math.acos(max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d))))
    best = None
    for sgn in (-1.0, 1.0):
        t1 = base + sgn * k                                                     # dirección del brazo superior desde +z
        ex, ez = l1 * math.sin(t1), l1 * math.cos(t1)
        t2 = math.atan2(r - ex, h - ez)
        j2 = wrap(t1 - a1)
        j3 = t2 - a2 - j2
        for turn in (-2 * math.pi, 0.0, 2 * math.pi):
            q = [az, j2, wrap(j3) + turn, 0.0, j5]
            q[3] = wrap(pitch - q[1] - q[2])
            if all(lo - 1e-9 <= v <= hi + 1e-9 for v, lo, hi in zip(q, JOINT_LOWER, JOINT_UPPER)):
                cost = sum(abs(u - v) for u, v in zip(q, q_ref))
                if best is None or cost < best[0]:
                    best = (cost, q)
    return best[1] if best else None


def _f32(values):
    return struct.pack(f"<{len(values)}f", *values)


class VirtualControlBox:
    """Estado y lógica de la caja. ``step(dt)`` avanza el tiempo; los hilos de red solo encolan y contestan."""

    def __init__(self, ip="127.0.0.5", q0=(-0.03414, -0.73289, -1.61376, 1.91852, -0.00825),
                 version="5,5,XF1305,DC1305,v2.5.1", serve=True, port_control=502, servo_gain=60.0,
                 gripper=True, gripper_pulses_per_rpm_s=0.4):
        self.ip, self.version, self.servo_gain = ip, version, servo_gain
        self.lock = threading.RLock()
        self.q = list(q0)                      # referencia articular
        self.meas_q, self.meas_dq, self.meas_tau = list(q0), [0.0] * 5, [0.0] * 5
        self.external = False                  # True cuando Isaac entrega juntas medidas
        self.mode, self.state, self.err, self.warn = MODE_POSITION, 4, 0, 0        # 4 = detenido, como al encender
        self.mt_brake = self.mt_able = 0
        self.load, self.offset = [0.0] * 4, [0.0] * 6
        self.collis_sens, self.teach_sens = 3, 3
        self.reduced_on, self.fence_on, self.collis_rebound = 0, 0, 0
        self.xyz_limits = [999, -999, 999, -999, 999, -999]          # mm: x máx, x mín, y máx, y mín, z máx, z mín
        self.joint_range, self.reduced_speeds = list(zip(JOINT_LOWER, JOINT_UPPER)), [0.0, 0.0]
        self.self_collision, self.collision_tool = 1, 0               # detección de choque propio: de fábrica, encendida y sin herramienta
        self._collis_t = 0.0
        self.queue, self.active, self.servo_goal = deque(), None, None
        # Gripper: pulsos por segundo = rpm x gripper_pulses_per_rpm_s (sin medir en el gripper real; ajustar al tenerlo)
        self.gripper_present, self.grip_gain = gripper, gripper_pulses_per_rpm_s
        self.grip, self.grip_goal, self.grip_rpm, self.grip_on = G_OPEN, G_OPEN, 2000.0, False
        self.meas_grip = G_OPEN
        self.t, self._next_dev, self._next_slow = 0.0, 0.0, 0.0
        self.calls, self.unknown = Counter(), Counter()
        self._clients = {30001: [], 30002: [], 30003: []}
        self._socks, self._alive = [], True
        if serve:
            self._listen(port_control, self._serve_control)
            self._listen(port_control + 1, self._serve_control)
            for p in self._clients:
                self._listen(p, None)

    # ------------------------------------------------------------------ red
    def _listen(self, port, handler):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.ip, port))
        s.listen(8)
        self._socks.append(s)
        threading.Thread(target=self._accept, args=(s, port, handler), daemon=True).start()

    def _accept(self, s, port, handler):
        while self._alive:
            try:
                c, _ = s.accept()
            except OSError:
                return
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if handler is None:
                c.setblocking(False)           # un cliente lento no frena la simulación
                with self.lock:
                    self._clients[port].append(c)
            else:
                threading.Thread(target=handler, args=(c,), daemon=True).start()

    def _serve_control(self, c):
        buf, fb = b"", {"type": 0}
        while self._alive:
            try:
                data = c.recv(4096)
            except OSError:
                return
            if not data:
                return
            buf += data
            while len(buf) >= 7:
                tid, prot, length = struct.unpack(">HHH", buf[:6])
                if len(buf) < 6 + length:
                    break
                reg, payload, buf = buf[6], buf[7:6 + length], buf[6 + length:]
                with self.lock:
                    st, out = self._command(reg, payload, (c, tid, prot, fb))
                    if self.state in (4, 5):
                        st |= ST_NOT_READY
                    if self.err:
                        st |= ST_ERROR
                    if self.warn:
                        st |= ST_WARN
                try:
                    c.sendall(struct.pack(">HHHBB", tid, prot, len(out) + 2, reg, st) + out)
                except OSError:
                    return

    def reset(self, q, drive_joint=0.0):
        """Vuelve al estado de recién encendida en la pose ``q``, sin cortar las conexiones."""
        with self.lock:
            self.q, self.meas_q, self.meas_dq = list(q), list(q), [0.0] * 5
            self.queue.clear()
            self.active = self.servo_goal = None
            self.mode, self.state, self.err, self.warn, self.mt_brake, self.mt_able = MODE_POSITION, 4, 0, 0, 0, 0
            self.grip = self.grip_goal = self.meas_grip = G_OPEN - 1000.0 * drive_joint

    def close(self):
        self._alive = False
        for s in self._socks:
            s.close()
        for lst in self._clients.values():
            for c in lst:
                c.close()

    # ------------------------------------------------------------------ comandos
    def _command(self, reg, p, link=None):
        self.calls[reg] += 1
        fl = lambda n: struct.unpack(f"<{n}f", p[:4 * n])
        if reg == GET_VERSION:
            return 0, self.version.encode().ljust(40, b"\0")
        if reg == GET_ROBOT_SN:
            return 0, b"XF130500000000\0DC130500000000\0".ljust(40, b"\0")
        if reg == CHECK_VERIFY:
            return 0, b"\0"
        if reg == GET_HD_TYPES:
            return 0, bytes([5, 5])
        if reg == GET_STATE:
            return 0, bytes([self._reported_state()])
        if reg == GET_CMDNUM:
            return 0, struct.pack(">H", len(self.queue) + (self.active is not None))
        if reg == GET_ERROR:
            return 0, bytes([self.err, self.warn])
        if reg == SERVO_DBMSG:
            return 0, bytes(16)
        if reg == GET_TCP_POSE:
            return 0, _f32(self._pose_mm())
        if reg == GET_JOINT_POS:
            n = (p[0] & 0x0F) if p else 1
            rows = (self.meas_q, self.meas_dq, self.meas_tau)[:max(1, min(3, n))]
            return 0, b"".join(_f32(list(r) + [0.0, 0.0]) for r in rows)
        if reg == GET_JOINT_TAU:
            return 0, _f32(list(self.meas_tau) + [0.0, 0.0])
        if reg == MOTION_EN:
            axis, on = p[0], p[1]
            bits = 0x1F if axis == 8 else (1 << (axis - 1)) & 0x1F
            if on:
                self.mt_able |= bits
                self.mt_brake |= bits
            else:
                self.mt_able &= ~bits
                self.mt_brake &= ~bits
                self._stop(4)
            return 0, b""
        if reg == SET_STATE:
            if p[0] == 0 and not self.err:
                self.state = 0
            elif p[0] in (3, 4):
                self._stop(p[0])
            return 0, b""
        if reg == SET_MODE:
            self.mode = p[0]
            self._stop(5)                      # el controlador pide set_state(0) tras cambiar de modo
            return 0, b""
        if reg in (CLEAN_ERR, CLEAN_WAR):
            if reg == CLEAN_ERR:
                self.err = 0
            self.warn = 0
            return 0, b""
        if reg == SET_BRAKE:
            return 0, b""
        if reg == SET_LOAD_PARAM:
            self.load = list(fl(4))
            self._stop(5)
            return 0, b""
        if reg == SET_TCP_OFFSET:
            self.offset = list(fl(6))
            self._stop(5)
            return 0, b""
        if reg == SET_TEACH_SENS:
            self.teach_sens = p[0]
            self._stop(5)
            return 0, b""
        if reg == SET_COLLIS_SENS:
            self.collis_sens = p[0]
            self._stop(5)
            return 0, b""
        if reg == SET_LIMIT_XYZ:
            v = list(struct.unpack(">6i", p[:24]))
            self.xyz_limits = [max(v[0], v[1]), min(v[0], v[1]), max(v[2], v[3]), min(v[2], v[3]), max(v[4], v[5]), min(v[4], v[5])]
            return 0, b""
        if reg == SET_FENCE_ON:
            self.fence_on = 1 if p[0] else 0
            return 0, b""
        if reg == SET_REDUCED_MODE:
            self.reduced_on = 1 if p[0] else 0
            return 0, b""
        if reg in (SET_REDUCED_TCP_SPEED, SET_REDUCED_JOINT_SPEED):
            self.reduced_speeds[reg - SET_REDUCED_TCP_SPEED] = fl(1)[0]
            return 0, b""
        if reg == SET_REDUCED_JOINT_RANGE:
            v = fl(14)
            self.joint_range = [(max(min(a, b), lo), min(max(a, b), hi)) for a, b, lo, hi in zip(v[:10:2], v[1:10:2], JOINT_LOWER, JOINT_UPPER)]
            return 0, b""
        if reg == SET_SELF_COLLISION:
            self.self_collision = p[0]
            return 0, b""
        if reg == SET_COLLISION_TOOL:
            self.collision_tool = p[-1]
            return 0, b""
        if reg == GET_REDUCED_MODE:
            return 0, bytes([self.reduced_on])
        if reg == GET_REDUCED_STATE:
            jr = []
            for i in range(7):
                jr += list(self.joint_range[i]) if i < 5 else [0.0, 0.0]
            return 0, (bytes([self.reduced_on]) + struct.pack(">6h", *self.xyz_limits) + _f32(self.reduced_speeds) + _f32(jr)
                       + bytes([self.fence_on, self.collis_rebound]))
        if reg == SET_FEEDBACK_TYPE:
            if link:
                link[3]["type"] = p[0]
            return 0, b""
        if reg == RS485_RTU:
            return self._gripper_modbus(p)
        if reg == TGPIO_R16B:
            return 0, struct.pack(">i", BAUD_2M_INDEX if struct.unpack(">H", p[1:3])[0] == G_BAUD else 0)
        if reg == TGPIO_W16B:
            return 0, b""
        if reg in (MOVE_JOINT, MOVE_JOINTB, MOVE_SERVOJ):
            v = fl(10)
            if (not self._can_move(MODE_SERVO if reg == MOVE_SERVOJ else MODE_POSITION) or not self._within(v[:5])
                    or not self._inside_fence(forward(v[:5]))):
                return ST_INVALID if not self.err else 0, b""
            if reg == MOVE_SERVOJ:
                self.servo_goal = list(v[:5])
            else:
                notify = link[:3] if link and link[3]["type"] & FB_MOTION_FINISH else None
                self.queue.append((list(v[:5]), min(abs(v[7]) or 0.35, MAX_JOINT_SPEED), abs(v[8]) or 10.0, notify))
            return 0, b""
        if reg == MOVE_SERVO_CART:
            v = fl(9)
            if not self._can_move(MODE_SERVO):
                return ST_INVALID if not self.err else 0, b""
            if not self._inside_fence(tuple(x / 1000 for x in v[:3])):
                return 0, b""
            goal = inverse((v[0] / 1000, v[1] / 1000, v[2] / 1000, v[3], v[4], v[5]), self.q)
            if goal is None:
                self._fault(ERR_JOINT_LIMIT)
            elif self._within(goal):
                self.servo_goal = goal
            return 0, b""
        self.unknown[reg] += 1
        return ST_INVALID, b""

    def _gripper_modbus(self, p):
        """Trama Modbus del gripper: [host][8][función][dirección u16][cantidad u16]([bytes][datos])."""
        host, func, addr, count = p[0], p[2], *struct.unpack(">HH", p[3:7])
        if not self.gripper_present:
            self.err = ERR_TOOL_COMM
            return 0, bytes([host])
        if func == 0x10:
            val = struct.unpack(">i" if count == 2 else ">h", p[8:8 + 2 * count])[0]
            if addr == G_ENABLE:
                self.grip_on = bool(val)
            elif addr == G_SPEED:
                self.grip_rpm = float(max(1, val))
            elif addr == G_TARGET and self.grip_on:
                self.grip_goal = float(min(max(val, -10), G_OPEN))
            return 0, p[:7]
        pos = int(round(self.meas_grip if self.external else self.grip))
        val = {G_POS: pos, G_ERR: 0, G_STATUS: 1 if abs(self.grip - self.grip_goal) > 1 else 0}.get(addr, G_VERSION.get(addr, 0))
        return 0, bytes([host, p[1], func, 2 * count]) + struct.pack(">i" if count == 2 else ">h", val)

    def _notify_finish(self, link):
        """Aviso de fin de movimiento al cliente que lo pidió (byte 8 = tipo, byte 12 = resultado; 0 = bien)."""
        if link:
            c, tid, prot = link
            try:
                c.sendall(struct.pack(">HHHBBBBBBB", tid, prot, 7, 0xFF, 0, FB_MOTION_FINISH, 0, 0, 0, 0))
            except OSError:
                pass

    def _can_move(self, mode):
        return self.err == 0 and self.state not in (4, 5) and self.mode == mode and self.mt_able == 0x1F and self.mt_brake == 0x1F

    def _within(self, q):
        if all(lo <= v <= hi for v, (lo, hi) in zip(q, self.joint_range if self.reduced_on else zip(JOINT_LOWER, JOINT_UPPER))):
            return True
        self._fault(ERR_JOINT_LIMIT)
        return False

    def _inside_fence(self, xyz, fault=True):
        """Con la cerca encendida, ``xyz`` (m) debe quedar dentro de la caja de ``set_reduced_tcp_boundary``; si no, C35."""
        if not self.fence_on:
            return True
        lim = self.xyz_limits
        mm = [c * 1000.0 for c in xyz[:3]]
        if all(lim[2 * i + 1] <= mm[i] <= lim[2 * i] for i in range(3)):
            return True
        if fault:
            self._fault(ERR_BOUNDARY)
        return False

    def _check_collision(self, dt, dq_ref):
        """C31 si una junta medida se aleja de su referencia (descontado el atraso COLLISION_LAG_S x velocidad de la referencia)
        más que el umbral de la sensibilidad durante COLLISION_HOLD_S."""
        th = COLLISION_DEVIATION_RAD.get(self.collis_sens)
        if not self.external or th is None or self.err or self.state in (3, 4, 5):
            self._collis_t = 0.0
            return
        devs = [max(0.0, abs(a - b) - COLLISION_LAG_S * abs(v)) for a, b, v in zip(self.q, self.meas_q, dq_ref)]
        dev = max(devs)
        if DEPURAR_DESVIO:
            self._dbg = [max(u, v) for u, v in zip(getattr(self, "_dbg", [0.0] * 5), devs)]
            if self.t >= getattr(self, "_dbg_t", 0.0):
                print("DESVIO t=%.2f max_rad=%s modo=%d estado=%d" % (self.t, [round(x, 4) for x in self._dbg], self.mode, self.state), flush=True)
                self._dbg, self._dbg_t = [0.0] * 5, self.t + 1.0
        self._collis_t = self._collis_t + dt if dev > th else 0.0
        if self._collis_t >= COLLISION_HOLD_S:
            self._collis_t = 0.0
            self.q = list(self.meas_q)                 # al borrar el error, el brazo no salta a la referencia vieja
            self._fault(ERR_COLLISION)

    def _stop(self, state):
        self.state, self.active, self.servo_goal = state, None, None
        self.queue.clear()

    def _fault(self, code):
        self.err = code
        self._stop(4)

    # ------------------------------------------------------------------ tiempo
    def step(self, dt):
        """Avanza ``dt`` segundos (de simulación, o reales si corre suelta)."""
        with self.lock:
            self.t += dt
            prev = list(self.q)
            if self.err == 0 and self.state not in (3, 4, 5):
                if self.mode == MODE_SERVO and self.servo_goal is not None:
                    a = 1.0 - math.exp(-self.servo_gain * dt)
                    self.q = [u + a * (g - u) for u, g in zip(self.q, self.servo_goal)]
                elif self.mode == MODE_POSITION:
                    self._advance_joint_move(dt)
            dq = [(u - v) / dt for u, v in zip(self.q, prev)] if dt > 0 else [0.0] * 5
            if max(abs(v) for v in dq) > MAX_JOINT_SPEED * 1.001:
                self.q = prev
                self._fault(ERR_JOINT_SPEED)
                dq = [0.0] * 5
            g = self.grip_rpm * self.grip_gain * dt
            self.grip += max(-g, min(g, self.grip_goal - self.grip))
            if not self.external:
                self.meas_q, self.meas_dq = list(self.q), dq
            self._check_collision(dt, dq)
            if self.err == 0 and self.state not in (3, 4, 5) and not self._inside_fence(forward(self.meas_q), fault=False):
                self.q = list(self.meas_q)
                self._fault(ERR_BOUNDARY)
            if self.t >= self._next_dev:
                self._next_dev = max(self._next_dev + 0.01, self.t)
                self._send(30003, self._report_dev())
            if self.t >= self._next_slow:
                self._next_slow = max(self._next_slow + 0.2, self.t)
                self._send(30001, self._report_normal())
                self._send(30002, self._report_rich())

    def _advance_joint_move(self, dt):
        if self.active is None:
            if not self.queue:
                return
            goal, vmax, acc, notify = self.queue.popleft()
            start = list(self.q)
            dist = max(abs(g - s) for g, s in zip(goal, start))
            if dist < 1e-9:
                self._notify_finish(notify)
                return
            ta = min(vmax / acc, math.sqrt(dist / acc))                         # perfil trapezoidal sincronizado
            vp = acc * ta
            self.active = [start, goal, dist, ta, vp, dist / vp + ta, 0.0, notify]
        start, goal, dist, ta, vp, total, t, notify = self.active
        t = min(t + dt, total)
        self.active[6] = t
        if t < ta:
            s = 0.5 * vp / ta * t * t
        elif t < total - ta:
            s = vp * (t - ta / 2)
        else:
            s = dist - 0.5 * vp / ta * (total - t) ** 2
        self.q = [a + (b - a) * s / dist for a, b in zip(start, goal)]
        if t >= total:
            self.q, self.active = list(goal), None
            self._notify_finish(notify)

    def joint_targets(self):
        with self.lock:
            return list(self.q)

    def gripper_target(self):
        """Mando del gripper en radianes de ``drive_joint`` (0 = abierto, 0,85 = cerrado), como el driver."""
        with self.lock:
            return (G_OPEN - self.grip) / 1000.0

    def set_measured(self, q, dq=None, tau=None, drive_joint=None):
        with self.lock:
            self.external = True
            if drive_joint is not None:
                self.meas_grip = G_OPEN - 1000.0 * drive_joint
            self.meas_q = list(q[:5])
            self.meas_dq = list(dq[:5]) if dq is not None else [0.0] * 5
            self.meas_tau = list(tau[:5]) if tau is not None else [0.0] * 5

    # ------------------------------------------------------------------ reportes
    def _reported_state(self):
        moving = self.active is not None or bool(self.queue) or (
            self.servo_goal is not None and max(abs(a - b) for a, b in zip(self.q, self.servo_goal)) > 1e-4)
        return self.state if self.state in (3, 4, 5) else (1 if moving else 2)

    def _pose_mm(self):
        x, y, z, r, p, w = forward(self.meas_q)
        return [x * 1000, y * 1000, z * 1000, r, p, w]

    def _common(self, total):
        return (struct.pack(">IBH", total, (self._reported_state() & 0x0F) | (self.mode << 4), len(self.queue) + (self.active is not None))
                + _f32(list(self.meas_q) + [0.0, 0.0]) + _f32(self._pose_mm()) + _f32(list(self.meas_tau) + [0.0, 0.0]))

    def _report_dev(self):
        return self._common(135) + bytes(48)

    def _normal_tail(self):
        return (bytes([self.mt_brake, self.mt_able, self.err, self.warn]) + _f32(self.offset) + _f32(self.load)
                + bytes([self.collis_sens, self.teach_sens]) + _f32([0.0, 0.0, -1.0]))

    def _report_normal(self):
        return self._common(145) + self._normal_tail()

    def _report_rich(self, total=417):
        b = self._common(total) + self._normal_tail() + bytes([5, 5, 0xAA, 0x55, 0, 0]) + self.version.encode()[:29].ljust(30, b"\0")
        return b.ljust(total, b"\0")

    def _send(self, port, frame):
        for c in list(self._clients[port]):
            try:
                c.send(frame)
            except BlockingIOError:
                pass
            except OSError:
                self._clients[port].remove(c)
                c.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ip", default="127.0.0.5")
    ap.add_argument("--rate", type=float, default=250.0, help="Hz de la caja (la real corre a 250)")
    ap.add_argument("--no-gripper", action="store_true", help="sin gripper: contesta C19 como la caja real")
    ap.add_argument("--duration", type=float, default=0.0, help="segundos; 0 = hasta Ctrl+C")
    a = ap.parse_args()
    box = VirtualControlBox(ip=a.ip, gripper=not a.no_gripper)
    print(f"caja virtual en {a.ip} (502, 503, 30001-30003), versión {box.version}", flush=True)
    t0 = last = time.monotonic()
    try:
        while not a.duration or time.monotonic() - t0 < a.duration:
            time.sleep(1.0 / a.rate)
            now = time.monotonic()
            box.step(now - last)
            last = now
    except KeyboardInterrupt:
        pass
    print("comandos:", dict(box.calls), "| no implementados:", dict(box.unknown), "| error:", box.err, flush=True)
    box.close()


if __name__ == "__main__":
    main()
