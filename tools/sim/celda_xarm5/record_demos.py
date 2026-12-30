#!/usr/bin/env python3
"""Graba demostraciones del experto en la celda simulada, tan rápido como dé el equipo y con la hora de la simulación.

    cd /isaac-sim && ./python.sh record_demos.py MUNDO.usda SALIDA --demos 0:100 [--escenario auto] [--herramientas a,b] [--experto campo]
La cadena es la del robot, con las mismas funciones y frecuencias, pero dentro del simulador y sin red de por medio:
    experto (20 Hz) -> límites de xarm5_bridge (30 Hz) -> caja de control virtual y física (120 Hz) -> cámara de la muñeca (20 imágenes/s)
Por eso no hay que esperar a los nodos de ROS. ``--comparar`` repite las posiciones de run_experts.py para comprobar que el movimiento es el mismo.

Cada demostración: brazo en HOME3 con una variación pequeña, ambiente y herramienta del sorteo, aproximación, cierre y 2 s quieto. Después, sin grabar,
levanta la herramienta: si no sube con la garra, no se guarda. Escribe ``episode_NNNNN.npz`` + ``.json`` + ``.sha256`` (formato de los crudos de Free-Drive,
más el gripper, la orden y el punto de sujeción) y ``resumen.jsonl``. Nunca reescribe: si el episodio existe, lo salta.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("out")
ap.add_argument("--demos", default="0:10")
ap.add_argument("--experto", default="campo")
ap.add_argument("--escenario", default="auto")
ap.add_argument("--nivel", type=int, default=-1)
ap.add_argument("--herramientas", default="", help="nombres separados por comas; se turnan. Vacío = todas las del mundo")
ap.add_argument("--elevada", type=float, default=0.0, help="fracción de demostraciones con la mesa 10,4 cm más alta")
ap.add_argument("--semilla", type=int, default=10000, help="semilla del ambiente de la demostración 0")
ap.add_argument("--comparar", action="store_true", help="posiciones y semillas de run_experts.py, sin variación del inicio")
ap.add_argument("--instancia", type=int, default=0, help="para correr varios a la vez: cada uno con su dirección local")
ap.add_argument("--app", default="isaacsim.exp.base.zero_delay.kit", help="configuración de Isaac; esta entrega cada imagen en su propio ciclo")
ap.add_argument("--turnos", action="store_true", help="varios simuladores con el mismo rango: cada uno toma la siguiente demostración libre (grabar.sh)")
ap.add_argument("--kit", default="", help="argumentos extra para Kit, para experimentos")
ap.add_argument("--perfil", action="store_true", help="imprime en qué funciones de Python se va el tiempo")
ap.add_argument("--params", default=str(HERE / "grabacion_params.yaml"))
ap.add_argument("--puente", nargs="+", default=[str(HERE / "xarm5_real_params.yaml"), str(HERE / "xarm5_wrist_v2_params.yaml")])
a = ap.parse_args()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "width": 640, "height": 480, "disable_viewport_updates": True,
                     "extra_args": ["--/app/omni.graph.scriptnode/enable_opt_in=false", "--/app/omni.graph.scriptnode/opt_in=true", "--/app/player/useFixedTimeStepping=true",
                                    "--/app/runLoops/main/rateLimitEnabled=false", "--/rtx/ecoMode/enabled=true", "--/rtx/post/dlss/execMode=0",
                                    "--/app/hydraEngine/waitIdle=true", "--/app/updateOrder/checkForHydraRenderComplete=1000", *a.kit.split()]},
                    experience=f"{os.environ['EXP_PATH']}/{a.app}" if a.app else "")
import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import yaml  # noqa: E402
from pxr import Usd  # noqa: E402

sys.path.insert(0, str(HERE))
import experts as E  # noqa: E402
import virtual_control_box as B  # noqa: E402
import xarm5_interface as I  # noqa: E402  (visuomotor_bringup: las mismas funciones que usa el puente)

P = yaml.safe_load(open(a.params))
for ext in ("isaacsim.core.nodes", "omni.graph.scriptnode", "isaacsim.ros2.bridge"):
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(ext, True)
app.update()
omni.usd.get_context().open_stage(a.world)
while omni.usd.get_context().get_stage_loading_status()[2] > 0:
    app.update()
stage, tl = omni.usd.get_context().get_stage(), omni.timeline.get_timeline_interface()
FPS = float(P["imagenes_hz"])
carb.settings.get_settings().set("/persistent/simulation/minFrameRate", int(FPS // 2))        # si no, la física recorta sus pasos por cuadro
with Usd.EditContext(stage, stage.GetSessionLayer()):
    stage.SetTimeCodesPerSecond(FPS)
    box_node = next(p for p in stage.Traverse() if p.GetAttribute("inputs:ms_min_por_paso"))
    box_node.GetAttribute("inputs:ms_min_por_paso").Set(0.0)                                  # sin ROS no hay a quién esperar
    box_node.GetAttribute("inputs:ip").Set(f"127.0.0.{5 + a.instancia}")
tl.set_time_codes_per_second(FPS)
tl.play()
for _ in range(30):
    app.update()
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager  # noqa: E402
from omni.graph.scriptnode.ogn.python.nodes import OgnScriptNode  # noqa: E402

G = OgnScriptNode.__dict__                                                 # nodos del mundo: cámara, ambiente y caja de control
CAM, AMB, BOX = G["_CAM"], G["_AMB"], G["_CAJA"].caja
CAM.publicar = False
npa = lambda x: x.numpy() if hasattr(x, "numpy") else np.asarray(x)
art = Articulation("/World/xarm5")
names = list(art.dof_names)
arm, grip = [names.index(f"joint{i}") for i in range(1, 6)], names.index("drive_joint")
sim_time = lambda: SimulationManager._simulation_manager_interface.get_simulation_time_monotonic()
PHYS_HZ = round(1.0 / SimulationManager.get_physics_dt())


class Bridge:
    """Lo que hace xarm5_bridge con cada objetivo: caja y alcance, tope de velocidad y orientación en el plano del brazo."""

    def __init__(self, files):
        g = {}
        for f in files:
            g.update(yaml.safe_load(open(f))["xarm5_bridge"]["ros__parameters"])
        self.box = I.WorkspaceLimits(*(g[f"workspace_{k}"] for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max", "min_radius_xy", "max_radius_xy")))
        self.reach = I.ReachLimit(g["workspace_shoulder_xyz_m"], g["workspace_wrist_offset_m"], g["workspace_max_reach_m"], g["workspace_min_reach_m"])
        self.pitch, self.yaw = (g["arm_plane_pitch_min"], g["arm_plane_pitch_max"]), (g["yaw_min"], g["yaw_max"])
        self.hz, self.far, self.home = g["control_rate_hz"], g["max_target_distance_m"], g["home3_joints_rad"]
        self.closed = g["xarm_gripper_joint_closed"]
        self.rpm, self.target, self.on = g["xarm_gripper_speed"], None, False

    def clamp(self, xyz, quat):
        near = self.box.clamp(xyz)[0]
        return I.clamp_to_workspace(xyz, I.project_arm_plane(quat, I.arm_azimuth(near), *self.pitch)[0], self.box, self.reach)

    def arm(self):
        with BOX.lock:
            BOX.err = BOX.warn = 0
            BOX.mt_able = BOX.mt_brake = 0x1F
            BOX.mode, BOX.state, BOX.servo_goal = B.MODE_SERVO, 0, None
            BOX.grip_on, BOX.grip_rpm = True, float(self.rpm)
            m = B.forward(BOX.meas_q)
        self.xyz, self.rpy, self.target, self.on = np.array(m[:3]), list(m[3:]), None, True

    def grip(self, close):
        with BOX.lock:
            BOX.grip_goal = B.G_OPEN - 1000.0 * (self.closed if close else 0.0)

    def tick(self):
        if not self.on or self.target is None:
            return
        xyz, quat = self.target
        goal, _, valid = self.clamp(xyz, quat)
        if not valid or np.linalg.norm(goal - np.array(B.forward(BOX.meas_q)[:3])) > self.far:
            return
        new, w = I.limit_step(self.xyz, goal, P["limites"]["lineal_m_s"] / self.hz), P["limites"]["angular_rad_s"] / self.hz
        gp, gy, _ = I.project_arm_plane(quat, I.arm_azimuth(goal), *self.pitch)
        cp, cy = I.arm_plane_params(I.rpy_to_quat(*self.rpy), I.arm_azimuth(self.xyz))
        gy = I.clamp_yaw_near(gy, cy, *self.yaw)
        q = I.arm_plane_quat(I.arm_azimuth(new), I.limit_angle_step(cp, gp, w, wrap=False), I.limit_angle_step(cy, gy, w, wrap=False))
        rpy = list(I.continuous_rpy(I.quat_to_rpy(q), self.rpy))
        with BOX.lock:
            BOX._command(B.MOVE_SERVO_CART, struct.pack("<9f", *map(float, I.to_servo_pose(new, rpy)), 0.0, 0.0, 0.0))
            ok = not BOX.err
        if ok:
            self.xyz, self.rpy = new, rpy


bridge = Bridge(a.puente)
S = {"k": 0, "rec": False, "q": npa(art.get_dof_positions())[0]}
robot, images, orders, grasps = [], [], [], []


def before_step(*_):
    if S["k"] % round(PHYS_HZ / bridge.hz) == 0:
        bridge.tick()


def after_step(*_):
    S["k"] += 1
    S["q"], S["t"] = npa(art.get_dof_positions())[0], sim_time()
    if S["rec"]:
        robot.append((S["t"], *S["q"][arm], S["q"][grip]))


SimulationManager.register_callback(before_step, SimulationEvent.PHYSICS_PRE_STEP)
SimulationManager.register_callback(after_step, SimulationEvent.PHYSICS_POST_STEP)


def frame():
    app.update()


def flange():
    m = B.forward(S["q"][arm].tolist())
    pitch, yaw = I.arm_plane_params(I.rpy_to_quat(*m[3:]), I.arm_azimuth(m[:3]))
    return np.array([*m[:3], -pitch, yaw])


def grasp():
    p, o = G["_sujecion_ahora"](AMB.ep)
    w, (x, y, z) = o.GetReal(), o.GetImaginary()
    return np.array(p), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), (x, y, z, w)


def quat_of(q):
    return I.arm_plane_quat(I.arm_azimuth(q[:3]), -q[3], q[4])


def order(q, close):
    """Una orden del experto: 20 por segundo, como la política."""
    bridge.target = (np.array(q[:3]), quat_of(q))
    bridge.grip(close)
    if S["rec"]:
        orders.append((sim_time(), *q[:3], *quat_of(q), -0.01 if close else 0.0))
        p, _, o = grasp()
        grasps.append((sim_time(), *p, *o))
    frame()


def place_arm(joints):
    bridge.on = False
    q = np.zeros((1, len(names)), np.float32)
    q[0, arm] = joints
    art.set_dof_positions(q)
    art.set_dof_velocities(np.zeros_like(q))
    art.set_dof_position_targets(q)
    BOX.reset(list(joints), 0.0)


def halton(i, b):
    f, r = 1.0, 0.0
    while i:
        f /= b
        r += f * (i % b)
        i //= b
    return r


TOOLS = [t for t in a.herramientas.split(",") if t] or [p.split("/")[-1] for p in AMB.c["herramientas"]]
HOME = B.forward(bridge.home)


def pick(i, attempt=0):
    """Ambiente, herramienta y posición de la demostración ``i``. Si el punto de sujeción queda fuera del alcance del brazo, o si es un reintento, sortea otra."""
    z, rng = P["zona"], np.random.default_rng([a.semilla, i, attempt])
    seed = (5000 if a.comparar else a.semilla) + i
    u = [halton(i + 1, b) for b in (2, 3, 5)] if attempt == 0 else rng.uniform(size=3)
    for k in range(40):
        if a.comparar:                                                    # la zona por defecto de run_experts.py
            xy, turn = [0.48 + 0.18 * u[0], -0.22 + 0.44 * u[1]], 60.0 * (2 * u[2] - 1)
        else:
            xy, turn = [z["x_m"][0] + (z["x_m"][1] - z["x_m"][0]) * u[0], z["y_m"][0] + (z["y_m"][1] - z["y_m"][0]) * u[1]], z["giro_deg"] * (2 * u[2] - 1)
        q = {"semilla": seed, "escenario": a.escenario, "nivel": None if a.nivel < 0 else a.nivel, "herramienta": TOOLS[i % len(TOOLS)],
             "xy": [round(v, 4) for v in xy], "giro": round(turn, 2), "elevacion": 0.104 if halton(i + 1, 7) < a.elevada else 0.0}
        s = G["_prever_sujecion"](G["_episodio"](q["semilla"], q["escenario"], q["nivel"], herramienta=q["herramienta"], xy=q["xy"], giro=q["giro"], elevacion=q["elevacion"]))
        goal = E.make_goal(s["xyz_m"], math.radians(s["cierre_deg"]))
        real, _, valid = bridge.clamp(goal[:3], quat_of(goal))
        if valid and np.linalg.norm(real - goal[:3]) < 5e-4:
            return q, k
        u = rng.uniform(size=3)
    raise RuntimeError(f"demostración {i}: 40 posiciones seguidas fuera del alcance")


def demo(i, attempt):
    q, redrawn = pick(i, attempt)
    rng, n = np.random.default_rng([a.semilla, i, attempt, 1]), P["inicio"]
    start = np.array([*HOME[:3], *I.arm_plane_params(I.rpy_to_quat(*HOME[3:]), I.arm_azimuth(HOME[:3]))])
    if not a.comparar:
        start = start + rng.normal(0, [n["ruido_m"]] * 3 + [n["ruido_rad"]] * 2)
    rpy = I.quat_to_rpy(I.arm_plane_quat(I.arm_azimuth(start[:3]), start[3], start[4]))
    joints = B.inverse((*start[:3], *rpy), bridge.home) or bridge.home
    place_arm(joints)
    AMB.pedido = json.dumps(q)
    frame()
    last, calm = None, 0
    for _ in range(90):                                                    # ambiente listo y herramienta quieta
        frame()
        p = grasp()[0]
        calm = calm + 1 if last is not None and np.linalg.norm(p - last) < 1e-4 else 0
        last = p
        if AMB.cuadro >= 24 and calm >= 5:
            break
    r = {"demo": i, "experto": a.experto, "pedido": q, "resorteos": redrawn}
    for b in (robot, images, orders, grasps):
        b.clear()
    bridge.arm()
    cmd, expert, p0 = flange(), E.EXPERTS[a.experto](), grasp()[0]
    S["rec"], CAM.grabar = True, images                                    # la cámara entrega cada imagen con su hora (camera_node.py)
    for _ in range(int(n["quieto_s"] * FPS)):
        order(cmd, False)
    t0, done = sim_time(), False
    while not done and sim_time() - t0 < P["aproximacion_max_s"] and not BOX.err:
        p, close, _ = grasp()
        cmd, done = expert.step(cmd, E.make_goal(p, close, cmd[4]), p)
        order(cmd, False)
    r.update(aproximacion_s=round(sim_time() - t0, 2), empuje_mm=round(1000 * float(np.linalg.norm(grasp()[0] - p0)), 2), error_caja=BOX.err)
    if done:
        for _ in range(int(P["antes_de_cerrar_s"] * FPS)):
            order(cmd, False)
        p, close, _ = grasp()
        f, goal = flange(), E.make_goal(p, close, cmd[4])
        r.update(error_xy_mm=round(1000 * float(np.linalg.norm(f[:2] - goal[:2])), 2), error_giro_deg=round(math.degrees(f[4] - goal[4]), 2))
        t_close = sim_time()
        for _ in range(int((P["cierre_s"] + P["quieto_final_s"]) * FPS)):
            order(cmd, True)
        r.update(t_cierre=t_close, garra=round(-0.01 * float(S["q"][grip]) / bridge.closed, 5))
    for _ in range(3):                                                     # la imagen llega uno o dos cuadros después
        frame()
    S["rec"], CAM.grabar = False, None
    data = [np.array(b, float) for b in (robot, orders, grasps)] + [list(images)]
    r["ambiente"] = G["_estado"](AMB.ep, True)
    if done:                                                               # ¿quedó sujeta? no se graba
        t, z0 = P["prueba_de_agarre"], grasp()[0][2]
        steps = int(t["segundos"] * FPS)
        for k in range(steps):
            order(cmd + np.array([0, 0, t["sube_m"] * min(1.0, 1.25 * (k + 1) / steps), 0, 0]), True)
        r["subio_mm"] = round(1000 * float(grasp()[0][2] - z0), 1)
    r["motivo"] = "" if done and r["subio_mm"] >= 1000 * t["minimo_m"] else ("no llegó" if not done else "no quedó sujeta")
    return r, data


# ----------------------------------------------------------------------------------------------- escritura, en otro proceso (demo_writer.py)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
os.chmod(out, 0o777)
WORLD_SHA = hashlib.sha256(Path(a.world).read_bytes()).hexdigest()
spool = Path(tempfile.mkdtemp(prefix="demos_"))
writer = subprocess.Popen(["bash", str(HERE / "usd_python.sh"), str(HERE / "demo_writer.py"), str(out)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
answers, pending = [], 0
threading.Thread(target=lambda: [answers.append(x.strip()) for x in writer.stdout], daemon=True).start()


def wait_writer(most):
    """Espera a que queden a lo sumo ``most`` demostraciones sin guardar. Corta si alguna falló: grabar sin guardar no sirve."""
    while pending - len(answers) > most:
        assert writer.poll() is None, "se cerró el proceso que guarda"
        time.sleep(0.05)
    bad = [x for x in answers if not x.startswith("ok")]
    assert not bad, bad[:3]


assert CAM.t > 0, "la cámara no entrega imágenes: ¿el contenedor ve la GPU? (nvidia-smi)"


def save(stem, r, data):
    global pending
    wait_writer(2)
    d = spool / stem
    d.mkdir()
    for k, v in (("robot", data[0]), ("orders", data[1]), ("grasps", data[2]), ("t", np.array([x[0] for x in data[3]])), ("color", np.stack([x[1] for x in data[3]])),
                 ("depth", np.stack([x[2] for x in data[3]]))):
        np.save(d / f"{k}.npy", v)
    im = P["imagen"]
    meta = {"format": "xarm5_sim_episode", "format_version": 1, "episode": stem, **r, "garra_cerrada_rad": bridge.closed,
            "camera": {"width": 640, "height": 480, "K": [E.FX, 0.0, E.CX, 0.0, E.FY, E.CY, 0.0, 0.0, 1.0], "image_size": int(im["lado"]), "image_resize": "cv2.INTER_AREA",
                       "depth_resize": "cv2.INTER_NEAREST", "depth_unit_m": 0.001},
            "robot": {"pose_units": "mm_rad", "dof": 5, "pose": "brida (link_eef) en link_base", "home3_joints_rad": bridge.home}, "parametros": P,
            "frecuencias_hz": {"imagenes": FPS, "puente": bridge.hz, "fisica": PHYS_HZ}, "mundo_sha256": WORLD_SHA, "git_commit": os.environ.get("VISUOMOTOR_GIT_COMMIT", ""),
            "creado_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    writer.stdin.write(f"{d}\n")
    writer.stdin.flush()
    pending += 1


if a.perfil:
    import cProfile
    import pstats

    prof = cProfile.Profile()
    prof.enable()
wall, s0, good = time.monotonic(), sim_time(), 0
for i in range(*map(int, a.demos.split(":"))):
    stem = f"episode_{i:05d}"
    if (out / f"{stem}.json").exists():
        continue
    if a.turnos:                                                           # crear el archivo es atómico: solo uno se la queda
        try:
            os.close(os.open(out / f"{stem}.tomada", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
    for attempt in range(1 if a.comparar else 4):                          # si no quedó sujeta o falta alguna imagen, otra vez y en otra posición
        w, s = time.monotonic(), sim_time()
        r, data = demo(i, attempt)
        lost = int(np.rint(np.diff([x[0] for x in data[3]]) * FPS - 1).sum())
        r.update(imagenes=len(data[3]), intento=attempt, reloj_s=round(time.monotonic() - w, 2), simulado_s=round(sim_time() - s, 2))
        r["motivo"] = r["motivo"] or (f"faltan {lost} imágenes" if lost else "")
        if not r["motivo"]:
            save(stem, r, data)
            good += 1
        with open(out / "resumen.jsonl", "a") as f:                        # también los fallidos: dicen cuánto falla el experto y dónde
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("DEMO", json.dumps({k: r.get(k) for k in ("demo", "intento", "motivo", "aproximacion_s", "error_xy_mm", "garra", "subio_mm", "resorteos", "imagenes", "reloj_s")}, ensure_ascii=False), flush=True)
        if not r["motivo"]:
            break
wait_writer(0)
writer.stdin.close()
writer.wait(30)
spool.rmdir()
wall = time.monotonic() - wall
if a.perfil:
    prof.disable()
    st, frames = pstats.Stats(prof).stats, max(1, (S["k"] * FPS) / PHYS_HZ)
    for (file, _, fn), (_, calls, own, cum, _) in sorted(st.items(), key=lambda x: -x[1][2])[:22]:
        print(f"PERFIL {1000 * own / frames:6.2f} ms/cuadro propios | {1000 * cum / frames:6.2f} acumulados | {calls / frames:5.1f} llamadas | {Path(file).name}:{fn}"[:150], flush=True)
print(f"TOTAL guardadas {good} | {wall:.0f} s de reloj | {(sim_time() - s0) / wall:.2f} veces el tiempo real | {3600 * good / wall:.0f} demostraciones por hora", flush=True)
app.close()
