#!/usr/bin/env python3
"""Detección de colisión (C31) de la caja virtual, probada en Isaac con el driver oficial (sin el puente).

Con la celda corriendo (run_cell.sh) y el driver lanzado (xarm5_real.launch.py robot_ip:=127.0.0.5; el puente queda desarmado), en
el contenedor de ROS y el mismo ROS_DOMAIN_ID:
    python3 tools/sim/celda_xarm5/check_collision.py [--velocidades 100 200] [--z-choque 0.15]

1. Movimiento libre: HOME3 -> sobre la mesa -> baja a 5 cm de ella -> vuelve, a cada velocidad. No debe saltar C31.
2. Choque: baja la brida hasta ``--z-choque`` (la punta del gripper queda dentro de la mesa). Debe saltar C31: informa la altura y
   el tiempo del choque, y cuánto bajó el pedido después del contacto.
3. Al borrar el error, el brazo no debe saltar (la referencia queda en la pose medida). Vuelve a HOME3.

Resultado (2026-12-30, sensibilidad 3, mundo de la portátil del 2026-12-29 con la caja actual): sin C31 en movimiento libre a 0,5, 1, 2 y
3 rad/s; la garra toca la mesa con la brida a 0,128 m; pedido 0,8 cm más abajo, sin C31; 1,3 cm y 2,8 cm, C31 en 1,8–2,0 s, sin
movimiento después (≤ 0,11 mm) ni salto al borrar el error (≤ 0,05 mm).
Repetido el mismo día con el mundo del 2026-12-30 y la garra rígida (armadura de build_robot.py): las puntas tocan la mesa con la brida a
0,187 m; sin C31 en movimiento libre de 0,5 a 3 rad/s (3 de 3 a 3 rad/s) ni pedido 0,5 y 0,8 cm más abajo; 1,3 y 2,8 cm, C31 en 1,1–1,3 s,
sin movimiento después ni salto al borrar el error (0,0 mm). Los umbrales no cambian. Ojo: justo después de run_experts.py (brazo en otra
pose de partida y herramienta en la mesa) salió C31 a 3 rad/s en 3 de 3; con la celda recién arrancada, no.

Solo acepta la caja virtual: si el reloj de la simulación no está, no mueve nada. Usa la sensibilidad que tenga la caja (3 al abrir;
el driver no publica set_collision_sensitivity). Salida 0 = todo bien. Tiempos en segundos simulados.
"""
import argparse
import json
import math
import sys
import time

import rclpy
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock
from xarm_msgs.msg import RobotMsg
from xarm_msgs.srv import Call, MoveJoint, SetInt16, SetInt16ById

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from virtual_control_box import inverse  # noqa: E402  (la cinemática de la caja; no implementa el movimiento lineal)

ap = argparse.ArgumentParser()
ap.add_argument("--velocidades", type=float, nargs="+", default=[0.5, 1.0], help="rad/s del movimiento libre (puente: 1,0)")
ap.add_argument("--xy", type=float, nargs=2, default=[0.45, -0.15], help="punto libre de la mesa (m, link_base)")
ap.add_argument("--z-libre", type=float, default=0.25, help="brida en el movimiento libre (m): el gripper queda a ~5 cm de la mesa")
ap.add_argument("--z-choque", type=float, default=0.10, help="brida pedida en el choque (m)")
ap.add_argument("--solo-choque", action="store_true", help="salta el movimiento libre")
ap.add_argument("--v-choque", type=float, default=0.2, help="rad/s al bajar hacia la mesa")
a = ap.parse_args()

rclpy.init()
n = rclpy.create_node("check_collision", parameter_overrides=[Parameter("use_sim_time", value=True)])
st, clock = [None], [0]
n.create_subscription(RobotMsg, "/xarm/robot_states", lambda m: st.__setitem__(0, m), 50)
n.create_subscription(Clock, "/clock", lambda m: clock.__setitem__(0, clock[0] + 1), 10)


def now():
    return n.get_clock().now().nanoseconds * 1e-9


def spin(s):
    t0 = time.time()
    while time.time() - t0 < s:
        rclpy.spin_once(n, timeout_sec=0.02)


def call(srv, typ, **kw):
    c = n.create_client(typ, srv)
    if not c.wait_for_service(timeout_sec=5):
        raise RuntimeError(f"sin servicio {srv}")
    r = typ.Request()
    for k, v in kw.items():
        setattr(r, k, v)
    f = c.call_async(r)
    rclpy.spin_until_future_complete(n, f, timeout_sec=30)
    return f.result()


spin(2.0)
if clock[0] == 0 or st[0] is None:
    print("sin /clock o sin /xarm/robot_states: solo se prueba contra la celda simulada")
    sys.exit(2)


def pose():
    p = st[0].pose
    return [p[0] / 1000, p[1] / 1000, p[2] / 1000]


def preparar():
    call("/xarm/clean_error", Call)
    call("/xarm/motion_enable", SetInt16ById, id=8, data=1)
    call("/xarm/set_mode", SetInt16, data=0)
    call("/xarm/set_state", SetInt16, data=0)
    spin(0.5)


def mover(xyz, v, vigilar=True, tmax=40.0):
    """Mueve la brida a ``xyz`` (m) con la garra hacia abajo (movimiento articular); devuelve (llegó, err, tiempo, traza)."""
    q = xyz if len(xyz) == 5 else inverse((xyz[0], xyz[1], xyz[2], math.pi, 0.0, math.atan2(xyz[1], xyz[0])), list(st[0].angle))
    call("/xarm/set_servo_angle", MoveJoint, angles=[float(c) for c in q], speed=float(v), acc=10.0, wait=False)
    t0, traza = now(), []
    while now() - t0 < tmax:
        spin(0.05)
        m = st[0]
        traza.append((round(now() - t0, 3), [round(c, 4) for c in pose()], m.err, m.state))
        if m.err:
            return False, m.err, now() - t0, traza
        if now() - t0 > 0.5 and m.state != 1 and max(abs(u - w) for u, w in zip(m.angle, q)) < 0.005:
            return True, 0, now() - t0, traza
    return False, st[0].err, now() - t0, traza


res, ok = {"libre": [], "choque": None}, True
preparar()
home, q_home = pose(), list(st[0].angle)
print("HOME", [round(c, 4) for c in home], "err", st[0].err, "estado", st[0].state, flush=True)
x, y = a.xy
for v in ([] if a.solo_choque else a.velocidades):
    errs = []
    for p in ([x, y, 0.32], [x, y, a.z_libre], [x, y, 0.32], q_home):
        lleg, err, dt, _ = mover(p, v)
        errs.append(err if lleg or err else -1)
        if err:
            preparar()
    r = {"rad_s": v, "errores": [e for e in errs if e], "c31": 31 in errs}
    res["libre"].append(r)
    ok &= not r["errores"]
    print("LIBRE", json.dumps(r), flush=True)

mover([x, y, 0.32], a.v_choque)
mover([x, y, a.z_libre], a.v_choque)
lleg, err, dt, traza = mover([x, y, a.z_choque], a.v_choque, tmax=20.0)
zs = [t[1][2] for t in traza]
z_fin = pose()
spin(1.0)
quieto = math.dist(pose(), z_fin) * 1000
antes = pose()
preparar()
spin(1.0)
salto = math.dist(pose(), antes) * 1000
res["choque"] = {"error": err, "llego_al_pedido": lleg, "t_s": round(dt, 2), "z_brida_al_parar_m": round(z_fin[2], 4),
                 "z_min_m": round(min(zs), 4), "movimiento_tras_parar_mm": round(quieto, 2),
                 "salto_al_borrar_error_mm": round(salto, 2)}
ok &= err == 31 and quieto < 1.0 and salto < 2.0
print("CHOQUE", json.dumps(res["choque"]), flush=True)
mover([x, y, 0.32], 0.5)
mover(q_home, 0.5)
res["vuelve_a_home_mm"] = round(math.dist(pose(), home) * 1000, 2)
res["ok"] = bool(ok)
print("RES " + json.dumps(res), flush=True)
sys.exit(0 if ok else 1)
