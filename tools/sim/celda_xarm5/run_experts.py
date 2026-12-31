#!/usr/bin/env python3
"""Banco de pruebas de los demostradores expertos en la celda simulada, con el driver y el puente reales. NO graba demostraciones: solo mide.

Con la celda y el launch corriendo (README, «Usarla»), en el contenedor de ROS:
    python3 tools/sim/celda_xarm5/run_experts.py SALIDA --expertos campo,pid --intentos 0:10 [--escenario mesa_real] [--fija]
Cada intento pide un ambiente, pone la herramienta en una posición del sorteo (Halton; la misma para todos los expertos), va a HOME3, se aproxima,
cierra y, para saber si quedó sujeta, la levanta 4 cm. Escribe ``resultados.csv`` (una fila por intento) y ``trazas/*.npz``.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger
from xarm_msgs.msg import RobotMsg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experts as E  # noqa: E402
from visuomotor_bringup.xarm5_interface import arm_azimuth, arm_plane_params, arm_plane_quat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--expertos", default="campo,pid")
ap.add_argument("--intentos", default="0:10")
ap.add_argument("--escenario", default="mesa_real")
ap.add_argument("--nivel", type=int, default=-1)
ap.add_argument("--herramienta", default="")
ap.add_argument("--fija", action="store_true", help="la herramienta en su pose por defecto")
ap.add_argument("--zona", type=float, nargs=4, default=[0.48, 0.66, -0.22, 0.22], help="x0 x1 y0 y1 del origen de la herramienta, en link_base")
ap.add_argument("--giro", type=float, default=60.0, help="giro máximo de la herramienta, a cada lado (grados)")
ap.add_argument("--elevacion", type=float, default=0.0, help="metros que sube la mesa (0.104 = la elevada real)")
ap.add_argument("--limite", type=float, default=0.0, help="corta después de estos segundos de reloj")
a = ap.parse_args()
out = Path(a.out)
(out / "trazas").mkdir(parents=True, exist_ok=True)
rclpy.init()
n = rclpy.create_node("banco_expertos", parameter_overrides=[Parameter("use_sim_time", value=True)])
S = {"robot": None, "grasp": None, "gripper": None, "env": None}
log = []


def now():
    return n.get_clock().now().nanoseconds * 1e-9


def on_robot(m):
    p = np.array(m.pose[:3]) / 1000
    r, b, y = m.pose[3:6]
    q = np.array([math.sin(r / 2) * math.cos(b / 2) * math.cos(y / 2) - math.cos(r / 2) * math.sin(b / 2) * math.sin(y / 2),
                  math.cos(r / 2) * math.sin(b / 2) * math.cos(y / 2) + math.sin(r / 2) * math.cos(b / 2) * math.sin(y / 2),
                  math.cos(r / 2) * math.cos(b / 2) * math.sin(y / 2) - math.sin(r / 2) * math.sin(b / 2) * math.cos(y / 2),
                  math.cos(r / 2) * math.cos(b / 2) * math.cos(y / 2) + math.sin(r / 2) * math.sin(b / 2) * math.sin(y / 2)])
    pitch, yaw = arm_plane_params(q, arm_azimuth(p))
    S["robot"], S["err"] = np.array([*p, -pitch, yaw]), m.err


def on_grasp(m):
    o = m.pose.orientation
    S["grasp"] = (np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z]), math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z)),
                  np.array([2 * (o.x * o.y - o.w * o.z), 1 - 2 * (o.x * o.x + o.z * o.z), 2 * (o.y * o.z + o.w * o.x)]))             # punto, cierre y eje de la parte
    S["mira"] = E.mira_de((o.x, o.y, o.z, o.w))


latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
n.create_subscription(RobotMsg, "/xarm/robot_states", on_robot, 50)
n.create_subscription(PoseStamped, "/sim/herramienta/sujecion", on_grasp, 10)
n.create_subscription(JointState, "/visuomotor/gripper_joint_states", lambda m: S.__setitem__("gripper", m.position[0]), 10)
n.create_subscription(String, "/sim/ambiente/estado", lambda m: S.__setitem__("env", json.loads(m.data)), latched)
pub, pub_grip, pub_env = n.create_publisher(PoseStamped, "/target_frame", 10), n.create_publisher(Float64MultiArray, "/position_controller/commands", 10), n.create_publisher(String, "/sim/ambiente/comando", 5)


def spin(seconds, action=None, period=E.DT):
    """Avanza ``seconds`` de simulación y llama ``action`` a 20 Hz. Si devuelve True, termina antes."""
    end, wall, nxt = now() + seconds, time.monotonic() + 30 + 6 * seconds, now()
    while now() < end and time.monotonic() < wall:
        if action and now() >= nxt - 1e-4:
            nxt += period
            if action():
                return True
        rclpy.spin_once(n, timeout_sec=0.003)
    return False


def call(name, timeout=90):
    c = n.create_client(Trigger, "/xarm5_bridge/" + name)
    if not c.wait_for_service(timeout_sec=15):
        return False, "servicio no disponible"
    f, end = c.call_async(Trigger.Request()), time.monotonic() + timeout
    while not f.done() and time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.02)
    n.destroy_client(c)
    return (f.result().success, f.result().message) if f.done() else (False, "sin respuesta")


def send(q, close, phase):
    m = PoseStamped()
    m.header.frame_id, m.header.stamp = "link_base", n.get_clock().now().to_msg()
    m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, q[:3])
    o = m.pose.orientation
    o.x, o.y, o.z, o.w = map(float, arm_plane_quat(arm_azimuth(q[:3]), -q[3], q[4]))
    pub.publish(m)
    g = Float64MultiArray()
    g.data = [-0.01 if close else 0.0] * 2
    pub_grip.publish(g)
    log.append([now(), phase, *q, *S["robot"], *S["grasp"][0], S["grasp"][1], S["gripper"] if S["gripper"] is not None else math.nan])


def halton(i, b):
    f, r = 1.0, 0.0
    while i:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def trial(i, name):
    log.clear()
    want = {"semilla": 5000 + i, "escenario": a.escenario, "elevacion": a.elevacion, **({"nivel": a.nivel} if a.nivel >= 0 else {}), **({"herramienta": a.herramienta} if a.herramienta else {})}
    x0, x1, y0, y1 = a.zona
    pose = [x0 + (x1 - x0) * halton(i + 1, 2), y0 + (y1 - y0) * halton(i + 1, 3), a.giro * (2 * halton(i + 1, 5) - 1)]
    if not a.fija:
        want.update(xy=pose[:2], giro=pose[2])
    r = {"intento": i, "experto": name, "x": round(pose[0], 4), "y": round(pose[1], 4), "giro": round(pose[2], 1), "exito": 0, "motivo": ""}
    call("disarm", 20)
    ok, msg = call("go_home3")
    if not ok:
        return {**r, "motivo": "HOME3: " + msg[:60]}
    S["env"] = None
    pub_env.publish(String(data=json.dumps(want)))
    spin(6.0, lambda: bool(S["env"] and S["env"]["semilla"] == want["semilla"] and S["env"]["listo"]))
    if not (S["env"] and S["env"]["semilla"] == want["semilla"] and S["env"]["listo"]):
        return {**r, "motivo": "el ambiente no respondió"}
    r.update(escenario=S["env"]["escenario"], mesa_mm=round(1000 * math.hypot(*S["env"]["mesa_dx_dy_m"]), 1))
    spin(0.6)
    ok, msg = call("arm", 30)
    if not ok:
        return {**r, "motivo": "armar: " + msg[:60]}
    expert, start = E.EXPERTS[name](), S["grasp"]
    cmd, t0 = [S["robot"].copy()], now()

    def metas(yaw):
        (p, close, axis), s = S["grasp"], S["env"]["sujecion"]
        return E.metas({**s, "xyz_m": p, "cierre_deg": math.degrees(close), "eje": axis, "mira": s["mira"] and S["mira"]}, yaw)

    def approach():
        p, close, axis = S["grasp"]
        q, done = expert.step(cmd[0], metas(cmd[0][4])[0], p)
        cmd[0] = q
        send(q, False, 0)
        return done or S["err"] != 0

    arrived = spin(22.0, approach) and S["err"] == 0
    spin(0.3, lambda: send(cmd[0], False, 0))
    p, close, axis = S["grasp"]
    q, goal = S["robot"], metas(S["robot"][4])[0]
    r.update(duracion_s=round(now() - t0, 2), empuje_mm=round(1000 * float(np.linalg.norm(p - start[0])), 2), error_xy_mm=round(1000 * float(np.linalg.norm(q[:2] - goal[:2])), 2),
             error_z_mm=round(1000 * float(q[2] - goal[2]), 2), error_giro_deg=round((math.degrees(q[4] - goal[4]) + 180) % 360 - 180, 2), ancho_mm=round(1000 * S["env"]["sujecion"]["ancho_m"], 1))
    if not arrived:
        call("disarm", 20)
        return {**r, "motivo": f"no llegó (error del controlador {S['err']})" if S["err"] else "no llegó"}
    close_on = E.Cierre(cmd[0], metas(cmd[0][4]))
    spin(1.6, lambda: send(close_on.step(S["gripper"]), True, 1))
    hold = close_on.step(S["gripper"])
    r["apertura"] = round(S["gripper"], 5)
    r["corrida_al_cerrar_mm"] = round(1000 * float(np.linalg.norm(S["grasp"][0] - p)), 2)
    z0, t1 = S["grasp"][0][2], now()
    spin(1.6, lambda: send(hold + np.array([0, 0, 0.04 * min(1.0, (now() - t1) / 1.0), 0, 0]), True, 2))
    r["subio_mm"] = round(1000 * float(S["grasp"][0][2] - z0), 1)
    t1 = now()
    spin(1.2, lambda: send(hold + np.array([0, 0, 0.04 * max(0.0, 1 - (now() - t1) / 1.0), 0, 0]), True, 3))
    spin(0.8, lambda: send(hold, False, 4))
    t1 = now()
    spin(0.9, lambda: send(hold + np.array([0, 0, 0.10 * min(1.0, (now() - t1) / 0.8), 0, 0]), False, 5))
    call("disarm", 20)
    r["exito"] = int(r["subio_mm"] > 30)
    r["motivo"] = "" if r["exito"] else ("cerró en vacío" if r["apertura"] <= -0.0085 else "se soltó al levantar")
    return r


w = time.monotonic()
while (now() == 0 or S["robot"] is None or S["grasp"] is None) and time.monotonic() - w < 30:
    rclpy.spin_once(n, timeout_sec=0.05)
if now() == 0 or S["robot"] is None or S["grasp"] is None:
    sys.exit(f"falta el reloj, el robot o la herramienta: {now()}, {S['robot']}, {S['grasp']}")
rows, first = [], time.monotonic()
for i in range(*map(int, a.intentos.split(":"))):
    for name in a.expertos.split(","):
        if a.limite and time.monotonic() - first > a.limite:
            break
        t = time.monotonic()
        r = trial(i, name)
        L = np.array(log, float)
        if len(L):
            np.savez_compressed(out / "trazas" / f"{i:03d}_{name}.npz", L=L)
            m = L[L[:, 1] == 0]
            seen = E.visible(m[:, 7:12], m[:, 12:15]) if len(m) else np.zeros(1)
            v = np.diff(m[:, 2:5], axis=0) / E.DT
            r.update(a_la_vista=round(float(seen.mean()), 3), sacudida_m_s3=round(float(np.sqrt((np.diff(v, n=2, axis=0) ** 2).sum(1).mean()) / E.DT**2), 2) if len(v) > 3 else "",
                     quieto=round(float((np.linalg.norm(v, axis=1) < 0.005).mean()), 3) if len(v) else "")
        r["reloj_s"] = round(time.monotonic() - t, 1)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        keys = list(dict.fromkeys(k for x in rows for k in x))
        with open(out / "resultados.csv", "w", newline="") as f:
            c = csv.DictWriter(f, keys)
            c.writeheader()
            c.writerows(rows)
for name in a.expertos.split(","):
    x = [r for r in rows if r["experto"] == name]
    med = lambda k: round(float(np.median([r[k] for r in x if r.get(k) not in ("", None)] or [math.nan])), 2)
    print(f"RESUMEN {name}: sujeta {sum(r['exito'] for r in x)}/{len(x)} | duración {med('duracion_s')} s | a la vista {med('a_la_vista')} | sacudida {med('sacudida_m_s3')} m/s3 | error xy {med('error_xy_mm')} mm |",
          "fallas", {m: sum(r["motivo"] == m for r in x) for m in {r["motivo"] for r in x if r["motivo"]}}, flush=True)
rclpy.shutdown()
