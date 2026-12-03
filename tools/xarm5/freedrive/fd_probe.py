#!/usr/bin/env python3
"""Pruebas del modo Free-Drive del puente SIN el recolector ni la cámara (piloto con el brazo real).

Corre dentro del contenedor de la Jetson (rclpy + xarm_msgs). No llama servicios ni mueve el brazo: solo publica el
latido que espera el vigilante del puente y registra ``/xarm/robot_states`` y ``/xarm5_bridge/free_drive_active``.
Entrar y salir del modo manual se hace aparte (``ros2 service call /xarm5_bridge/free_drive_on|off``).

Modos:
  drift   latido durante --duration s (no tocar el brazo): deriva de posición (mm) y de giro (grados) respecto de la
          primera muestra en modo 2 (criterio P3: < 5 mm y < 1 grado en 10 s).
  move    latido durante --duration s (el usuario mueve el brazo a mano): rango de cada junta y salud del flujo.
  hbloss  latido durante --hb-s s y luego se corta: tiempo hasta que el puente publica free_drive_active=False y
          hasta que el robot sale del modo 2 (criterio P4: <= 1,5 s).
  watch   sin latido: solo registra durante --duration s (modo, frenos, pose).

Al terminar escribe un CSV con las muestras (--out) y un resumen en la salida.
"""
import argparse
import csv
import math
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Empty

try:
    from xarm_msgs.msg import RobotMsg
except ImportError:  # pragma: no cover - solo en la Jetson
    print("falta xarm_msgs: correr dentro del contenedor de la Jetson", file=sys.stderr)
    raise


def rpy_to_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def rot_angle_deg(ra, rb):
    """Ángulo (grados) de la rotación relativa ra^T rb."""
    tr = sum(ra[k][i] * rb[k][i] for i in range(3) for k in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0))))


class Probe(Node):
    def __init__(self, a):
        super().__init__("fd_probe")
        self.a = a
        self.rows = []
        self.fd_active = None
        self.fd_events = []
        self.hb_on = a.mode in ("drift", "move", "hbloss")
        self.hb_pub = self.create_publisher(Empty, a.heartbeat_topic, 10)
        self.create_subscription(RobotMsg, a.robot_states_topic, self._rs_cb, 50)
        self.create_subscription(Bool, a.free_drive_topic, self._fd_cb, 10)
        self.t0 = time.time()
        self.hb_stop_t = None
        self.create_timer(1.0 / a.hb_hz, self._hb_tick)

    def _hb_tick(self):
        if not self.hb_on:
            return
        if self.a.mode == "hbloss" and time.time() - self.t0 >= self.a.hb_s:
            self.hb_on = False
            self.hb_stop_t = time.time()
            self.get_logger().warn("LATIDO CORTADO: el puente debe salir del modo manual en <= %.1f s" % 1.5)
            return
        self.hb_pub.publish(Empty())

    def _fd_cb(self, msg):
        if self.fd_active is None or bool(msg.data) != self.fd_active:
            self.fd_events.append((time.time(), bool(msg.data)))
        self.fd_active = bool(msg.data)

    def _rs_cb(self, m):
        st = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        pose = list(m.pose)[:6]
        self.rows.append([time.time(), st, int(m.mode), int(m.state), int(m.err), int(m.mt_brake), int(m.mt_able)]
                         + pose + list(m.angle)[:5])


def summarize(node, a):
    rows = node.rows
    if not rows:
        print("SIN DATOS de %s" % a.robot_states_topic)
        return 1
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["recv", "stamp", "mode", "state", "err", "mt_brake", "mt_able", "x_mm", "y_mm", "z_mm",
                    "roll", "pitch", "yaw", "j1", "j2", "j3", "j4", "j5"])
        w.writerows(rows)
    dur = rows[-1][1] - rows[0][1]
    gaps = [rows[i][1] - rows[i - 1][1] for i in range(1, len(rows))]
    modes = sorted({r[2] for r in rows})
    print("muestras %d en %.1f s (%.0f Hz), hueco máx %.0f ms, modos vistos %s, err vistos %s"
          % (len(rows), dur, (len(rows) - 1) / dur if dur > 0 else 0, 1000 * max(gaps or [0]), modes,
             sorted({r[4] for r in rows})))
    last = rows[-1]
    print("frenos al final: mt_brake=0b{:05b} mt_able=0b{:05b} (1 = liberado / habilitado)".format(last[5], last[6]))
    m2 = [r for r in rows if r[2] == 2]
    if a.mode in ("drift", "move", "hbloss") and not m2:
        print("NUNCA se vio el modo 2: ¿se llamó free_drive_on?")
    if m2:
        p0, r0 = m2[0][7:10], rpy_to_matrix(*m2[0][10:13])
        dpos = max(math.dist(p0, r[7:10]) for r in m2)
        drot = max(rot_angle_deg(r0, rpy_to_matrix(*r[10:13])) for r in m2)
        span = m2[-1][1] - m2[0][1]
        print("en modo 2: %.1f s; desplazamiento máx %.1f mm, giro máx %.2f grados respecto de la primera muestra"
              % (span, dpos, drot))
        if a.mode == "drift":
            ok = dpos < a.max_drift_mm and drot < a.max_drift_deg
            print("P3 DERIVA: %s (criterio < %.0f mm y < %.0f grado)" % ("APROBADA" if ok else "NO APROBADA",
                                                                       a.max_drift_mm, a.max_drift_deg))
        if a.mode == "move":
            for j in range(5):
                vals = [math.degrees(r[13 + j]) for r in m2]
                print("  J%d: %.1f .. %.1f grados (rango %.1f)" % (j + 1, min(vals), max(vals), max(vals) - min(vals)))
    if a.mode == "hbloss" and node.hb_stop_t:
        t_fd = next((t for t, v in node.fd_events if t > node.hb_stop_t and not v), None)
        t_m0 = next((r[0] for r in rows if r[0] > node.hb_stop_t and r[2] != 2), None)
        print("P4 LATIDO: free_drive_active=False a %s; robot fuera del modo 2 a %s (desde el corte)"
              % ("%.2f s" % (t_fd - node.hb_stop_t) if t_fd else "NUNCA",
                 "%.2f s" % (t_m0 - node.hb_stop_t) if t_m0 else "NUNCA"))
        ok = t_m0 is not None and t_m0 - node.hb_stop_t <= 1.5
        print("P4: %s (criterio <= 1,5 s)" % ("APROBADA" if ok else "NO APROBADA"))
    print("CSV: %s" % a.out)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["drift", "move", "hbloss", "watch"])
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--hb-s", type=float, default=3.0, help="hbloss: segundos con latido antes del corte")
    ap.add_argument("--hb-hz", type=float, default=5.0)
    ap.add_argument("--heartbeat-topic", default="/xarm5_freedrive/heartbeat")
    ap.add_argument("--robot-states-topic", default="/xarm/robot_states")
    ap.add_argument("--free-drive-topic", default="/xarm5_bridge/free_drive_active")
    ap.add_argument("--max-drift-mm", type=float, default=5.0)
    ap.add_argument("--max-drift-deg", type=float, default=1.0)
    ap.add_argument("--out", default="/tmp/fd_probe.csv")
    a = ap.parse_args()
    if a.mode == "hbloss":
        a.duration = max(a.duration, a.hb_s + 4.0)
    rclpy.init()
    node = Probe(a)
    end = time.time() + a.duration
    try:
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    rc = summarize(node, a)
    node.destroy_node()
    rclpy.try_shutdown() if hasattr(rclpy, "try_shutdown") else rclpy.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
