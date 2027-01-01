#!/usr/bin/env python3
"""Prueba de punta a punta de la celda simulada: driver oficial de UFACTORY + xarm5_bridge contra el robot del USD.

Con la celda corriendo (run_cell.sh) y, en el contenedor de ROS y el mismo ROS_DOMAIN_ID:
    ros2 launch visuomotor_bringup xarm5_real.launch.py robot_ip:=127.0.0.5 dry_run:=false \
        max_linear_speed_m_s:=0.10 max_angular_speed_rad_s:=0.67 \
        extra_params_file:=/ros/visuomotor_bringup/config/xarm5/xarm5_wrist_v2_params.yaml
    python3 tools/sim/celda_xarm5/check_ros_flow.py
Hace la tarea nueva con la primera herramienta del mundo, o la de ``--herramienta`` (con ``--semilla``): HOME3, aproximación al punto de sujeción y cierre del gripper. Tiempos en segundos
simulados. Solo acepta la caja virtual: si el reloj de la simulación no está, no mueve nada. Salida 0 = todo bien.
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger
from xarm_msgs.msg import RobotMsg

import experts
from ament_index_python.packages import get_package_share_directory
from visuomotor_bringup import self_collision
from visuomotor_bringup.xarm5_interface import arm_azimuth, arm_plane_quat

HOME, TILT = np.array([0.1493, 0.0, 0.6689]), -0.7792                 # HOME3 de la muñeca nueva (xarm5_wrist_v2_params.yaml)
GOAL = None                                                          # pose de la brida para cerrar en el punto de sujeción (experts.make_goal)

ap = argparse.ArgumentParser()
ap.add_argument("--semilla", type=int, default=-1, help="pide ese ambiente antes de empezar (sin esto, el mundo queda como esté)")
ap.add_argument("--scene", default="outdoor")
ap.add_argument("--conditions", type=json.loads, help='con --semilla, JSON: {"lighting": "low_sun", "aruco": ["covered", "uncovered"]}; lo que falte lo sortea la semilla')
ap.add_argument("--elevacion", type=float, default=0.0, help="metros que sube la mesa")
ap.add_argument("--herramienta", default="", help="con --semilla: cuál se usa (vacío = la primera del mundo)")
ap.add_argument("--xy", type=float, nargs=2, default=[0.55, 0.0], help="con --semilla: dónde se apoya, en link_base, antes de correr la mesa")
ap.add_argument("--giro", type=float, default=0.0, help="con --semilla: giro de la herramienta (grados)")
ap.add_argument("--apoyo", type=int, help="con --semilla: posición de descanso de la que rueda (recolector); sin esto, la que toque por la semilla")
ap.add_argument("--trial", default="", help="FILE:ID, a trial of an evaluation (evaluation_v11/all_tools.json:12): its whole scene, with the other tools on the table if it has them")
args = ap.parse_args()
ASK = None
if args.trial:
    path, _, which = args.trial.rpartition(":")
    ASK = next(t["request"] for t in json.load(open(path))["trials"] if t["id"] == int(which))
elif args.semilla >= 0:
    ASK = {"seed": args.semilla, "scene": args.scene, "raise_m": args.elevacion, "xy": args.xy, "yaw": args.giro, **({"conditions": args.conditions} if args.conditions else {}),
           **({"tool": args.herramienta} if args.herramienta else {}), **({"rest_pose": args.apoyo} if args.apoyo is not None else {})}
rclpy.init()
n = rclpy.create_node("check_ros_flow", parameter_overrides=[Parameter("use_sim_time", value=True)])
state, grip, count, ok, near, status = [], [None], [0], [], [(1.0, "", "")], [""]
SHAPES = self_collision.load(f"{get_package_share_directory('visuomotor_bringup')}/config/xarm5/self_collision/xarm5_wrist_v2.yaml")


def now():
    return n.get_clock().now().nanoseconds * 1e-9


def on_state(m):
    state.append((now(), m))
    if len(state) % 4 == 0:                                          # cuánto se acerca el brazo a sí mismo, con las juntas que informa el driver
        near[0] = min(near[0], SHAPES.model.distance(list(m.angle[:5])))


def on_joints(_):
    count[0] += 1


def on_grip(m):
    grip[0] = m.position[0]


n.create_subscription(RobotMsg, "/xarm/robot_states", on_state, 200)
n.create_subscription(JointState, "/xarm/joint_states", on_joints, 50)
n.create_subscription(JointState, "/visuomotor/gripper_joint_states", on_grip, 10)
n.create_subscription(String, "/xarm5_bridge/status", lambda m: status.__setitem__(0, m.data), 10)
pub = n.create_publisher(PoseStamped, "/target_frame", 10)
pub_grip = n.create_publisher(Float64MultiArray, "/position_controller/commands", 10)


def report(name, good, text):
    ok.append(bool(good))
    print(f"[{'OK ' if good else 'MAL'}] {name}: {text}", flush=True)


def spin(seconds, action=None):
    end, limit, nxt = now() + seconds, time.monotonic() + 60, 0.0
    while now() < end and time.monotonic() < limit:
        if action and now() >= nxt:
            action()
            nxt = now() + 0.05
        rclpy.spin_once(n, timeout_sec=0.005)


def call(name, timeout=60):
    c = n.create_client(Trigger, "/xarm5_bridge/" + name)
    if not c.wait_for_service(timeout_sec=15):
        return False, "servicio no disponible"
    f, end = c.call_async(Trigger.Request()), time.monotonic() + timeout
    while not f.done() and time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.02)
    return (f.result().success, f.result().message) if f.done() else (False, "sin respuesta")


def send(xyz, pitch, close, yaw=0.0):
    p, o = PoseStamped(), arm_plane_quat(arm_azimuth(xyz), pitch, yaw)
    p.header.frame_id, p.header.stamp = "link_base", n.get_clock().now().to_msg()
    p.pose.position.x, p.pose.position.y, p.pose.position.z = map(float, xyz)
    q = p.pose.orientation
    q.x, q.y, q.z, q.w = map(float, o)
    pub.publish(p)
    g = Float64MultiArray()
    g.data = [-0.01 if close else 0.0] * 2
    pub_grip.publish(g)


def travel(a, b, pa, pb, seconds, ya=0.0, yb=0.0):
    t0 = now()

    def step():
        u = min(1.0, (now() - t0) / seconds)
        u = u * u * (3 - 2 * u)
        send(a + (b - a) * u, pa + (pb - pa) * u, False, ya + (yb - ya) * u)
    spin(seconds, step)


w = time.monotonic()
while (now() == 0 or not state) and time.monotonic() - w < 30:
    rclpy.spin_once(n, timeout_sec=0.05)
if now() == 0 or not state:
    sys.exit("no hay reloj de simulación o el driver no entrega estado: no se mueve nada")
spin(0.5)
state.clear()
count[0], a, b = 0, now(), time.monotonic()
spin(3)
hz = len(state) / (now() - a)
report("estado del driver", 90 < hz < 110, f"{hz:.0f} Hz simulados; la simulación va a {(now() - a) / (time.monotonic() - b):.2f} veces el tiempo real")
if ASK:                                                              # la mesa se corre en cada ambiente: el punto de sujeción, también
    env, pub_env = [None], n.create_publisher(String, "/sim/environment/command", 5)
    n.create_subscription(String, "/sim/environment/state", lambda m: env.__setitem__(0, json.loads(m.data)), QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    call("disarm", 20)
    call("go_home3")                                                 # con el brazo abajo, la herramienta caería sobre el gripper
    spin(1.0)
    pub_env.publish(String(data=json.dumps(ASK)))
    spin(4.0)
    e = env[0]
    done = bool(e and e["seed"] == ASK["seed"] and e["ready"] and len(e["others"]) == len(ASK.get("others", [])))
    report("ambiente", done, "sin respuesta" if not e else f"semilla {e['seed']}, {e['scene']} {e['conditions']}, cielo {e['sky']}, mesa {e['table_dx_dy_m']} m, tapado de cada ArUco {e['aruco_hidden']}, {1 + len(e['others'])} herramientas en la mesa; va a {e['tool']}")
    if done:
        s = e["grasp"]                                            # vertical, o perpendicular a la parte que se toma si está parada (mango del rociador)
        GOAL = experts.meta(s)
if GOAL is None:                                                     # sin --semilla: la herramienta que está en la mesa, donde esté
    seen = []
    n.create_subscription(PoseStamped, "/sim/tool/grasp", seen.append, 10)
    spin(1.0)
    if not seen:
        sys.exit("el mundo no publica /sim/tool/grasp: no se mueve nada")
    p, o = seen[-1].pose.position, seen[-1].pose.orientation
    GOAL = experts.make_goal([p.x, p.y, p.z], math.atan2(2 * (o.w * o.z + o.x * o.y), 1 - 2 * (o.y * o.y + o.z * o.z)),
                             axis=[2 * (o.x * o.y - o.w * o.z), 1 - 2 * (o.x * o.x + o.z * o.z), 2 * (o.y * o.z + o.w * o.x)])
good, msg = call("go_home1", 20)
report("HOME1 bloqueada con el gripper", not good, msg[:80])
good, msg = call("go_home3")
report("HOME3", good, msg[:80])
good, msg = call("arm")
report("armar", good, msg[:80])
grasp, PITCH, YAW = GOAL[:3], -GOAL[3], GOAL[4]
hover = grasp + (0.115 if abs(PITCH) < 0.17 else 0.07) * experts.retreat(GOAL)
state.clear()
travel(HOME, hover, TILT, PITCH, 9.0, 0.0, YAW)
travel(hover, grasp, PITCH, PITCH, 3.0, YAW, YAW)
spin(1.0, lambda: send(grasp, PITCH, False, YAW))
m = state[-1][1]
err = math.dist(grasp * 1000, m.pose[:3])
t = np.array([s[0] for s in state])[::10]
v = np.linalg.norm(np.diff(np.array([s[1].pose[:3] for s in state])[::10], axis=0), axis=1) / 1000 / np.maximum(np.diff(t), 1e-6)
report("llega al punto de sujeción", err < 2.0 and m.err == 0, f"error {err:.2f} mm, velocidad máxima {v.max():.3f} m/s")
state.clear()
spin(3.0, lambda: send(grasp, PITCH, True, YAW))
g, moved = grip[0], max(math.dist(s[1].pose[:3], m.pose[:3]) for s in state)
report("el brazo no se mueve mientras cierra", moved < 1.0 and state[-1][1].err == 0, f"{moved:.2f} mm como máximo")
report("cierra sobre la herramienta", g is not None and -0.0095 < g < -0.001, f"apertura medida {g:.4f} (0 abierto, -0.01 cerrado sin nada)")
spin(1.0, lambda: send(grasp, PITCH, False, YAW))
travel(grasp, hover, PITCH, PITCH, 2.0, YAW, YAW)                        # deja la herramienta suelta y el brazo arriba
word = lambda k: next((w.split("=", 1)[1] for w in status[0].split() if w.startswith(k + "=")), "?")
report("el brazo no se acerca a sí mismo", near[0][0] >= SHAPES.min_distance - 0.0007, f"lo más cerca, {1000 * near[0][0]:.1f} mm ({near[0][1]} - {near[0][2]}; mínimo {1000 * SHAPES.min_distance:.0f}); la cinemática del puente "
       f"tarda {word('ik_ms')} ms, y {word('ik_ms_p99')} en 99 de 100 ciclos")
good, msg = call("disarm")
report("desarmar", good, msg[:80])
print(f"RESUMEN: {sum(ok)}/{len(ok)}", flush=True)
rclpy.shutdown()
sys.exit(0 if all(ok) else 1)
