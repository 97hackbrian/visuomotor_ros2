"""Pruebas de la caja de control virtual del xArm5 (protocolo de red de UFACTORY), sin ROS, Isaac ni robot.

Ejecutar:  python3 -m pytest tests/test_virtual_control_box.py -q
"""
import math
import random
import socket
import struct
from collections import deque
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/sim/celda_xarm5"))
import virtual_control_box as V  # noqa: E402

HOME3 = (-0.03414, -0.73289, -1.61376, 1.91852, -0.00825)


class TestKinematics(unittest.TestCase):
    def test_official_kinematics(self):
        """Poses con los valores de xarm5_default_kinematics.yaml (xarm_description)."""
        for q, xyz in (([0] * 5, (0.207, 0.0, 0.112)), ([0, 0, 0, -math.pi / 2, 0], (0.228, 0.0, 0.285))):
            for a, b in zip(V.forward(q)[:3], xyz):
                self.assertAlmostEqual(a, b, places=6)

    def test_home3_close_to_real_arm(self):
        """El brazo real tiene su propia calibración: la cinemática nominal queda a < 10 mm (medido: 0,1500 / 0 / 0,7500)."""
        self.assertLess(math.dist(V.forward(HOME3)[:3], (0.150, 0.0, 0.750)), 0.010)

    def test_round_trip(self):
        random.seed(0)
        n = 0
        while n < 1500:
            q = [random.uniform(-2.5, 2.5), random.uniform(-1.2, 1.2), random.uniform(-2.6, -0.2), random.uniform(-1.0, 2.8),
                 random.uniform(-3, 3)]
            f = V.forward(q)
            if abs(q[1] + q[2] + q[3]) > 1.45 or f[2] < 0 or f[0] * math.cos(q[0]) + f[1] * math.sin(q[0]) < 0.12:
                continue
            n += 1
            s = V.inverse(f, q)
            self.assertIsNotNone(s)
            for a, b in zip(q, s):
                self.assertAlmostEqual(a, b, places=6)

    def test_unreachable(self):
        self.assertIsNone(V.inverse((1.5, 0.0, 0.3, math.pi, 0.0, 0.0), HOME3))


class TestProtocol(unittest.TestCase):
    """Cliente mínimo con las tramas del SDK."""

    def setUp(self):
        self.box = V.VirtualControlBox(ip="127.0.0.1", serve=False)
        self.box._listen(0, self.box._serve_control)
        self.sock = socket.create_connection(self.box._socks[0].getsockname())
        self.sock.settimeout(3.0)
        self.tid = 0

    def tearDown(self):
        self.sock.close()
        self.box.close()

    def read(self):
        head = b""
        while len(head) < 6:
            head += self.sock.recv(6 - len(head))
        body = b""
        while len(body) < struct.unpack(">H", head[4:6])[0]:
            body += self.sock.recv(4096)
        return struct.unpack(">H", head[:2])[0], body

    def cmd(self, reg, payload=b""):
        self.tid += 1
        self.sock.sendall(struct.pack(">HHHB", self.tid, 2, len(payload) + 1, reg) + payload)
        tid, body = self.read()
        self.assertEqual((tid, body[0]), (self.tid, reg))
        return body[1], body[2:]

    def run_for(self, seconds, dt=0.004):
        for _ in range(int(seconds / dt)):
            self.box.step(dt)

    def ready(self, mode):
        self.cmd(V.MOTION_EN, bytes([8, 1]))
        self.cmd(V.SET_MODE, bytes([mode]))
        self.cmd(V.SET_STATE, b"\0")

    def test_identifies_as_the_users_arm(self):
        st, out = self.cmd(V.GET_VERSION)
        self.assertTrue(out.startswith(b"5,5,XF1305,DC1305,v2.5.1"))
        self.assertTrue(st & V.ST_NOT_READY)      # recién encendida: detenida

    def test_joint_move_and_finish_notice(self):
        self.ready(0)
        self.cmd(V.SET_FEEDBACK_TYPE, bytes([V.FB_MOTION_FINISH]))
        goal = (0.0, -0.5, -0.27, 1.02, 0.0)
        st, _ = self.cmd(V.MOVE_JOINT, struct.pack("<10f", *goal, 0, 0, 1.0, 10.0, 0))
        self.assertEqual(st, 0)
        move_tid = self.tid
        self.run_for(2.5)
        tid, body = self.read()
        self.assertEqual((tid, body[0], body[2], body[6]), (move_tid, 0xFF, V.FB_MOTION_FINISH, 0))
        for a, b in zip(self.box.q, goal):
            self.assertAlmostEqual(a, b, places=5)

    def test_servo_cartesian_reaches_target(self):
        self.ready(1)
        x0 = V.forward(self.box.q)
        for k in range(1, 81):
            x = [a + (b - a) * k / 80 for a, b in zip(x0, (0.32, 0.08, 0.40, math.pi, 0.0, 0.2))]
            st, _ = self.cmd(V.MOVE_SERVO_CART, struct.pack("<9f", x[0] * 1e3, x[1] * 1e3, x[2] * 1e3, *x[3:], 0, 0, 0))
            self.assertEqual(st, 0)
            self.run_for(0.05)
        self.run_for(0.5)
        self.assertLess(math.dist(V.forward(self.box.q)[:3], (0.32, 0.08, 0.40)), 1e-4)

    def test_sudden_jump_gives_c24(self):
        """Un salto grande de orientación en modo servo pide más velocidad articular que el límite: C24, como el brazo real."""
        self.ready(1)
        x = V.forward(self.box.q)
        self.cmd(V.MOVE_SERVO_CART, struct.pack("<9f", x[0] * 1e3, x[1] * 1e3, x[2] * 1e3, math.pi, 0.0, 0.0, 0, 0, 0))
        self.run_for(0.02)
        self.assertEqual(self.cmd(V.GET_ERROR)[1][0], V.ERR_JOINT_SPEED)

    def test_rejects_like_the_real_box(self):
        move = struct.pack("<10f", 0, -0.5, -0.3, 1.0, 0, 0, 0, 1.0, 10.0, 0)
        self.assertTrue(self.cmd(V.MOVE_JOINT, move)[0] & V.ST_INVALID)                 # motores apagados
        self.ready(1)
        self.assertTrue(self.cmd(V.MOVE_JOINT, move)[0] & V.ST_INVALID)                 # modo equivocado
        self.ready(0)
        self.cmd(V.MOVE_JOINT, struct.pack("<10f", 0, 3.0, -0.3, 1.0, 0, 0, 0, 1.0, 10.0, 0))
        self.assertEqual(self.cmd(V.GET_ERROR)[1][0], V.ERR_JOINT_LIMIT)                 # C23
        self.assertTrue(self.cmd(V.GET_STATE)[0] & V.ST_ERROR)
        self.cmd(V.CLEAN_ERR)
        self.assertEqual(self.cmd(V.GET_ERROR)[1][0], 0)

    def gripper(self, func, addr, count, data=b""):
        return self.cmd(V.RS485_RTU, bytes([9, 8, func]) + struct.pack(">HH", addr, count) + data)

    def test_gripper(self):
        self.gripper(0x10, V.G_ENABLE, 1, b"\x02" + struct.pack(">h", 1))
        self.gripper(0x10, V.G_SPEED, 1, b"\x02" + struct.pack(">h", 1500))
        self.gripper(0x10, V.G_TARGET, 2, b"\x04" + struct.pack(">i", 0))
        self.run_for(2.0)
        self.assertEqual(struct.unpack(">i", self.gripper(0x03, V.G_POS, 2)[1][4:8])[0], 0)
        self.assertAlmostEqual(self.box.gripper_target(), 0.85)                         # drive_joint cerrado

    def test_missing_gripper_gives_c19(self):
        self.box.gripper_present = False
        self.gripper(0x03, V.G_POS, 2)
        self.assertEqual(self.cmd(V.GET_ERROR)[1][0], V.ERR_TOOL_COMM)

    def test_collision_c31_with_measured_joints(self):
        """Isaac frena la junta (choque): pasado COLLISION_HOLD_S con un desvío mayor al umbral, C31 y referencia = medida."""
        self.ready(0)
        self.cmd(V.SET_COLLIS_SENS, bytes([3]))
        self.cmd(V.SET_STATE, b"\0")
        goal = (0.3, -0.73289, -1.61376, 1.91852, -0.00825)
        self.cmd(V.MOVE_JOINT, struct.pack("<10f", *goal, 0, 0, 1.0, 10.0, 0))
        stuck = list(HOME3)
        for _ in range(200):                                   # la medida se queda en HOME3: brazo bloqueado
            self.box.set_measured(stuck)
            self.box.step(0.004)
            if self.box.err:
                break
        self.assertEqual(self.cmd(V.GET_ERROR)[1][0], V.ERR_COLLISION)
        self.assertEqual(self.box.q, stuck)
        self.assertTrue(self.cmd(V.GET_STATE)[0] & V.ST_ERROR)

    def test_no_collision_when_tracking_or_disabled(self):
        self.ready(0)
        goal = (0.3, -0.73289, -1.61376, 1.91852, -0.00825)
        self.cmd(V.MOVE_JOINT, struct.pack("<10f", *goal, 0, 0, 1.0, 10.0, 0))
        for _ in range(400):                                   # la medida sigue a la referencia con un paso de atraso
            self.box.set_measured(self.box.joint_targets())
            self.box.step(0.004)
        self.assertEqual(self.box.err, 0)
        self.cmd(V.SET_COLLIS_SENS, bytes([5]))                # la más sensible: el atraso de Isaac (11 ms) a la velocidad máxima no la dispara
        self.cmd(V.SET_STATE, b"\0")
        self.cmd(V.MOVE_JOINT, struct.pack("<10f", *HOME3, 0, 0, V.MAX_JOINT_SPEED * 0.99, 30.0, 0))
        hist = deque()
        for _ in range(600):
            hist.append(list(self.box.joint_targets()))
            self.box.set_measured(hist[0] if len(hist) > 3 else hist[-1])   # 3 pasos de 4 ms = 12 ms de atraso
            if len(hist) > 3:
                hist.popleft()
            self.box.step(0.004)
        self.assertEqual(self.box.err, 0)
        self.cmd(V.SET_COLLIS_SENS, bytes([0]))                # sensibilidad 0 = sin detección
        self.cmd(V.SET_STATE, b"\0")
        self.cmd(V.MOVE_JOINT, struct.pack("<10f", *HOME3, 0, 0, 1.0, 10.0, 0))
        for _ in range(200):
            self.box.set_measured(goal)
            self.box.step(0.004)
        self.assertEqual(self.box.err, 0)

    def boundary(self, lim_mm):
        self.cmd(V.SET_LIMIT_XYZ, struct.pack(">6i", *lim_mm))

    def test_fence_c35_rejects_targets_outside(self):
        self.ready(1)
        self.boundary((500, 100, 300, -300, 800, 200))
        self.cmd(V.SET_FENCE_ON, b"\x01")
        x = V.forward(self.box.q)
        st, _ = self.cmd(V.MOVE_SERVO_CART, struct.pack("<9f", x[0] * 1e3, x[1] * 1e3, 150.0, *x[3:], 0, 0, 0))   # z < 200 mm
        self.assertEqual(self.cmd(V.GET_ERROR)[1][0], V.ERR_BOUNDARY)
        self.assertIsNone(self.box.servo_goal)

    def test_fence_off_or_inside_moves(self):
        self.ready(1)
        self.boundary((500, 100, 300, -300, 800, 500))
        x = V.forward(self.box.q)
        self.cmd(V.MOVE_SERVO_CART, struct.pack("<9f", x[0] * 1e3, x[1] * 1e3, 400.0, *x[3:], 0, 0, 0))            # cerca apagada: z < 500 mm vale
        self.assertEqual(self.box.err, 0)
        self.cmd(V.SET_FENCE_ON, b"\x01")
        self.ready(1)
        for k in range(1, 41):                                  # rampa de 750 a 600 mm, dentro de la caja
            z = x[2] * 1e3 + (600.0 - x[2] * 1e3) * k / 40
            self.cmd(V.MOVE_SERVO_CART, struct.pack("<9f", x[0] * 1e3, x[1] * 1e3, z, *x[3:], 0, 0, 0))
            self.run_for(0.05)
        self.run_for(0.5)
        self.assertEqual(self.box.err, 0)
        self.assertAlmostEqual(V.forward(self.box.q)[2], 0.600, places=4)

    def test_fence_stops_measured_tcp_outside(self):
        """El TCP medido sale de la caja (Isaac lo empujó): C35 aunque nadie lo haya pedido."""
        self.ready(1)
        self.boundary((500, 100, 300, -300, 800, 200))
        self.cmd(V.SET_FENCE_ON, b"\x01")
        self.cmd(V.SET_STATE, b"\0")
        self.box.set_measured((0.0, 0.0, 0.0, 0.0, 0.0))           # TCP a z = 112 mm
        self.box.step(0.004)
        self.assertEqual(self.box.err, V.ERR_BOUNDARY)

    def test_reduced_states_format(self):
        self.boundary((500, 100, 300, -300, 800, 200))
        self.cmd(V.SET_FENCE_ON, b"\x01")
        st, out = self.cmd(V.GET_REDUCED_STATE)
        self.assertEqual(len(out), 79)
        self.assertEqual(struct.unpack(">6h", out[1:13]), (500, 100, 300, -300, 800, 200))
        self.assertEqual(out[77], 1)

    def test_report_sizes(self):
        for frame, size in ((self.box._report_dev(), 135), (self.box._report_normal(), 145), (self.box._report_rich(), 417)):
            self.assertEqual((len(frame), struct.unpack(">I", frame[:4])[0]), (size, size))


if __name__ == "__main__":
    unittest.main()
