"""Vuelve a HOME3 con el servicio ~/go_home3 del puente y espera a que el TCP esté de verdad ahí. Se usa entre ensayos
(`run_trial_fast.sh home`); no depende del servidor de política, sirve también para run_trial.sh. SE MUEVE EL BRAZO REAL.

Comportamiento del puente (xarm5_bridge.py, _go_joints):
  - Exige el puente DESARMADO ("Disarm first") y rechaza si algún salto articular supera max_home_joint_delta_rad.
    Este script no desarma: aborta con código 2 si está armado.
  - Con dry_run=True NO mueve el brazo real: solo responde "dry-run: would move..." (con simulate_robot_state teletransporta
    la pose simulada). Por eso, con el puente en dry-run este script no llama al servicio: sale con 0 si el TCP ya está
    en HOME3 y con 5 si no. Con --allow-dry-run lo llama igual (p. ej. con el robot simulado).
  - En modo real el servicio BLOQUEA hasta terminar el movimiento (set_servo_angle con wait=True, timeout
    home_timeout_s = 30 s) a home_speed_rad_s (0.35 rad/s); por eso la llamada usa un timeout amplio. Después se
    confirma por TF.
Códigos de salida: 0 alcanzado; 2 puente armado, error del controlador, sin estado del puente o episodio en curso;
3 el puente rechazó go_home3; 4 timeout esperando el TCP en HOME3; 5 puente en dry-run y TCP fuera de HOME3 (no se
mueve nada).
"""
import argparse, sys, time
import numpy as np, rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
import tf2_ros

# HOME3 de tools/xarm5/real_trials/jetson/preflight.py (TCP medido en link_base, m)
HOME3_DEFAULT = [0.15005, -0.00004, 0.75001]
ap = argparse.ArgumentParser()
ap.add_argument("--timeout", type=float, default=60.0, help="segundos máximos esperando el TCP en HOME3 tras el servicio")
ap.add_argument("--tol-mm", type=float, default=2.0, help="tolerancia al HOME3 (igual que preflight.py)")
ap.add_argument("--home", type=float, nargs=3, default=HOME3_DEFAULT, metavar=("X", "Y", "Z"))
ap.add_argument("--call-timeout", type=float, default=45.0, help="espera máxima de la respuesta del servicio (el puente tarda hasta home_timeout_s + 5)")
ap.add_argument("--allow-dry-run", action="store_true", help="llamar al servicio aunque el puente esté en dry-run (robot simulado)")
args = ap.parse_args()
HOME = np.array(args.home)

rclpy.init(); n = Node("go_home3_cli")
buf = tf2_ros.Buffer(); tf2_ros.TransformListener(buf, n)
d = {}
n.create_subscription(String, "/xarm5_bridge/status", lambda m: d.__setitem__("status", m.data), 5)
n.create_subscription(String, "/policy_node/episode_state", lambda m: d.__setitem__("ep", m.data),
                      QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST))


def spin_for(sec, until=None):
    end = time.time() + sec
    while time.time() < end and not (until and until()):
        rclpy.spin_once(n, timeout_sec=0.05)


def finish(code, msg=None):
    if msg:
        print(msg, flush=True)
    n.destroy_node(); rclpy.shutdown(); sys.exit(code)


def dist_mm():
    try:
        t = buf.lookup_transform("link_base", "xarm_tcp", rclpy.time.Time()).transform.translation
        return float(np.linalg.norm(np.array([t.x, t.y, t.z]) - HOME) * 1000)
    except Exception:
        return None


# 1. Estado del puente: desarmado y sin error
spin_for(3.0, lambda: "status" in d)
st = d.get("status")
if st is None:
    finish(2, "sin /xarm5_bridge/status: ¿puente lanzado?")
if "armed=False" not in st:
    finish(2, "puente armado: desarmar primero (Disarm en RViz2 o ros2 service call /xarm5_bridge/disarm std_srvs/srv/Trigger)")
if " err=0" not in st:
    finish(2, f"el puente reporta un error del controlador: {st[:150]}")
# Con el puente en dry-run, go_home3 no mueve el brazo real: no se espera en vano un movimiento que no ocurrirá
if "dry_run=True" in st and not args.allow_dry_run:
    spin_for(1.0, lambda: dist_mm() is not None)
    d0 = dist_mm()
    if d0 is not None and d0 <= args.tol_mm:
        finish(0, f"HOME3 alcanzado: {d0:.1f} mm (puente en dry-run: no hizo falta moverlo)")
    lejos = f"{d0:.1f} mm" if d0 is not None else "TF no disponible"
    finish(5, f"puente en dry-run: go_home3 NO mueve el brazo real (TCP a {lejos} de HOME3). "
              "Para volver a HOME3, relanzar el puente con dry_run:=false y repetir 'home'.")
# 2. Episodio de la política en curso (si hay servidor)
spin_for(1.0, lambda: "ep" in d)
ep = d.get("ep")
if ep is not None and ep.split()[0] not in ("IDLE", "DONE"):
    finish(2, f"hay un episodio de la política en curso ({ep})")
# 3. Servicio
cli = n.create_client(Trigger, "/xarm5_bridge/go_home3")
if not cli.wait_for_service(timeout_sec=5.0):
    finish(2, "servicio /xarm5_bridge/go_home3 no disponible")
print(f"go_home3: llamando al servicio (bloquea hasta terminar el movimiento; puente: {st[:100]})", flush=True)
fut = cli.call_async(Trigger.Request())
t0 = time.time()
while not fut.done() and time.time() - t0 < args.call_timeout:
    rclpy.spin_once(n, timeout_sec=0.1)
if not fut.done():
    finish(4, f"el servicio go_home3 no respondió en {args.call_timeout:.0f} s (el movimiento puede seguir; revisar el brazo)")
res = fut.result()
print(f"puente: success={res.success} {res.message}", flush=True)
if not res.success:
    finish(3)
# 4. Esperar al TCP en HOME3 durante 0,5 s seguidos
t0 = time.time(); ok_since = None; last_print = 0.0; dist = None
while time.time() - t0 < args.timeout:
    spin_for(0.05)
    dist = dist_mm()
    now = time.time()
    if dist is not None and dist <= args.tol_mm:
        ok_since = ok_since or now
        if now - ok_since >= 0.5:
            finish(0, f"HOME3 alcanzado: {dist:.1f} mm")
    else:
        ok_since = None
    if now - last_print >= 2.0:
        last_print = now
        print("distancia a HOME3: " + (f"{dist:.1f} mm" if dist is not None else "TF no disponible"), flush=True)
finish(4, "timeout esperando HOME3; última distancia: " + (f"{dist:.1f} mm" if dist is not None else "TF no disponible"))
