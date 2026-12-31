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
ap.add_argument("--ensayo", action="store_true", help="hace todo el recorrido y no guarda nada: ni imágenes ni episodios ni resumen. Para probar el grabador")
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
import sorteo  # noqa: E402
import virtual_control_box as B  # noqa: E402
import xarm5_interface as I  # noqa: E402  (visuomotor_bringup: las mismas funciones que usa el puente)
from simulated_bridge import Bridge, quat_of  # noqa: E402
from simulated_bridge import flange as flange_of  # noqa: E402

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


bridge = Bridge(a.puente, P["limites"], BOX)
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
    return flange_of(S["q"][arm].tolist())


def grasp():
    """Punto de sujeción ahora: posición, hacia dónde cierran los dedos, cuaternión y eje de la parte que se toma."""
    p, o = G["_sujecion_ahora"](AMB.ep)
    w, (x, y, z) = o.GetReal(), o.GetImaginary()
    return np.array(p), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), (x, y, z, w), np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])


def meta(yaw):
    """Pose de cierre del experto con la herramienta donde está ahora."""
    p, close, o, axis = grasp()
    s = AMB.ep.sujecion
    return E.meta({**s, "xyz_m": p, "cierre_deg": math.degrees(close), "eje": axis, "mira": s["mira"] and E.mira_de(o)}, yaw)


def order(q, close):
    """Una orden del experto: 20 por segundo, como la política."""
    bridge.target = (np.array(q[:3]), quat_of(q))
    bridge.grip(close)
    if S["rec"]:
        orders.append((sim_time(), *q[:3], *quat_of(q), -0.01 if close else 0.0))
        p, _, o, _ = grasp()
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
    """Ambiente, herramienta y posición de la demostración ``i``. Si la herramienta no cabe entera en la mesa, si el punto de sujeción queda fuera del alcance
    del brazo o si es un reintento, sortea otra."""
    z, rng = P["zona"], np.random.default_rng([a.semilla, i, attempt])
    if a.comparar:                                                        # las mismas poses que run_experts.py
        n, seed, u = i % len(TOOLS), 5000 + i, np.array([halton(i + 1, b) for b in (2, 3, 5, 7, 11)])
    else:
        n, u, seed = sorteo.demostracion(i, len(TOOLS), a.semilla)
    raised = u[3] < a.elevada                                             # la altura de la mesa es la del sorteo, aunque haya que repetir o cambiar de lugar
    if attempt:
        u = rng.uniform(size=5)
    for k in range(40):
        if a.comparar:                                                    # la zona por defecto de run_experts.py
            xy, turn = [0.48 + 0.18 * u[0], -0.22 + 0.44 * u[1]], 60.0 * (2 * u[2] - 1)
        else:
            xy, turn = [z["x_m"][0] + (z["x_m"][1] - z["x_m"][0]) * u[0], z["y_m"][0] + (z["y_m"][1] - z["y_m"][0]) * u[1]], z["giro_deg"] * (2 * u[2] - 1)
        tool = TOOLS[n]
        info = next(v for k, v in AMB.c["herramientas"].items() if k.split("/")[-1] == tool)
        only, near = info.get("giro_robot_deg"), info.get("x_min_m")
        if near:
            xy[0] = max(z["x_m"][0], near) + (z["x_m"][1] - max(z["x_m"][0], near)) * u[0]
        if only:                                                          # solo se puede tomar de un lado: giro respecto de la línea que va del robot a la herramienta
            turn = math.degrees(math.atan2(xy[1], xy[0])) + only[0] + only[1] * (2 * u[2] - 1)
            turn = (turn + 180) % 360 - 180
        q = {"semilla": seed, "escenario": a.escenario, "nivel": None if a.nivel < 0 else a.nivel, "herramienta": tool,
             "xy": [round(v, 4) for v in xy], "giro": round(turn, 2), "elevacion": 0.104 if raised else 0.0}
        roll = G["_apoyo_al_azar"](info, u[4])
        if roll is not None:                                              # la que rueda (recolector) aparece en una de sus posiciones naturales, al azar
            q["apoyo"] = roll
        ep = G["_episodio"](q["semilla"], q["escenario"], q["nivel"], herramienta=q["herramienta"], xy=q["xy"], giro=q["giro"], elevacion=q["elevacion"], apoyo=q.get("apoyo"))
        s = G["_prever_sujecion"](ep)
        g = E.meta(s)
        if G["_sobra_en_la_mesa"](ep) >= P["margen_mesa_m"] and not (s["mira"] and E.desvio(g, s["mira"]) > P["mira_desvio_max_deg"]) and bridge.reachable(g):
            return q, k
        u = np.r_[rng.uniform(size=4), u[4]]                              # cómo está rodada no cambia: si no, las posiciones fáciles saldrían más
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
    off = 1000 * float(np.linalg.norm(grasp()[0] - AMB.ep.sujecion["xyz_m"]))
    r = {"demo": i, "experto": a.experto, "pedido": q, "resorteos": redrawn, "corrida_mm": round(off, 1)}
    if off > P["herramienta_corrida_max_mm"]:                              # se cayó, rodó o no se movió: lo que se grabaría no es lo pedido
        return {**r, "motivo": f"la herramienta quedó a {off:.0f} mm de su lugar"}, [np.empty(0)] * 3 + [[]]
    if (tilt := G["_volcada"](AMB.ep)) > P["herramienta_volcada_max_deg"]:
        return {**r, "motivo": f"la herramienta se volcó {tilt:.0f} grados"}, [np.empty(0)] * 3 + [[]]
    for b in (robot, images, orders, grasps):
        b.clear()
    bridge.arm()
    cmd, expert, p0 = flange(), E.EXPERTS[a.experto](), grasp()[0]
    S["rec"], CAM.grabar = True, images                                    # la cámara entrega cada imagen con su hora (camera_node.py)
    for _ in range(int(n["quieto_s"] * FPS)):
        order(cmd, False)
    t0, done = sim_time(), False
    while not done and sim_time() - t0 < P["aproximacion_max_s"] and not BOX.err:
        cmd, done = expert.step(cmd, meta(cmd[4]), grasp()[0])
        order(cmd, False)
    r.update(aproximacion_s=round(sim_time() - t0, 2), empuje_mm=round(1000 * float(np.linalg.norm(grasp()[0] - p0)), 2), error_caja=BOX.err)
    if done:
        for _ in range(int(P["antes_de_cerrar_s"] * FPS)):
            order(cmd, False)
        f, goal = flange(), meta(cmd[4])
        r.update(error_xy_mm=round(1000 * float(np.linalg.norm(f[:2] - goal[:2])), 2), inclinacion_deg=round(math.degrees(goal[3]), 1), error_giro_deg=round((math.degrees(f[4] - goal[4]) + 180) % 360 - 180, 2))
        t_close, moved = sim_time(), 0.0
        for _ in range(int((P["cierre_s"] + P["quieto_final_s"]) * FPS)):
            order(cmd, True)                                               # siempre la misma orden: el brazo no se mueve mientras la garra cierra
            moved = max(moved, 1000 * float(np.linalg.norm(flange()[:3] - f[:3])))
        r.update(t_cierre=t_close, garra=round(-0.01 * float(S["q"][grip]) / bridge.closed, 5), brazo_al_cerrar_mm=round(moved, 2))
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
    r["motivo"] = "no llegó" if not done else "no quedó sujeta" if r["subio_mm"] < 1000 * t["minimo_m"] else ""
    if not r["motivo"] and r["brazo_al_cerrar_mm"] > P["brazo_al_cerrar_max_mm"]:
        r["motivo"] = f"el brazo se movió {r['brazo_al_cerrar_mm']} mm mientras cerraba"
    return r, data


def still_time(r, data):
    """Segundos finales con la garra ya cerrada y el brazo quieto: lo que build_sim_dataset.py marcará como término (``done``)."""
    if "t_cierre" not in r:
        return 0.0
    t, g = data[0][:, 0], -0.01 * data[0][:, 6] / bridge.closed
    xyz = np.array([B.forward(list(q))[:3] for q in data[0][:, 1:6]])
    ok = (t > r["t_cierre"] + 0.3) & (np.abs(g - g[-1]) < 2e-4) & (np.linalg.norm(xyz - xyz[-1], axis=1) < 5e-4)
    first = 0 if ok.all() else len(t) - int(np.argmin(ok[::-1]))
    return round(float(t[-1] - t[min(first, len(t) - 1)]), 2)


# ----------------------------------------------------------------------------------------------- escritura, en otro proceso (demo_writer.py)
out = Path(tempfile.mkdtemp(prefix="ensayo_") if a.ensayo else a.out)       # en un ensayo, una carpeta vacía que se borra al terminar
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
        if a.ensayo:
            r["quieto_al_final_s"] = still_time(r, data)
        elif not r["motivo"]:
            save(stem, r, data)
        good += not r["motivo"]
        if not a.ensayo:
            with open(out / "resumen.jsonl", "a") as f:                    # también los fallidos: dicen cuánto falla el experto y dónde
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("DEMO", json.dumps({k: r.get(k) for k in ("demo", "intento", "motivo", "aproximacion_s", "error_xy_mm", "garra", "brazo_al_cerrar_mm", "subio_mm", "resorteos", "imagenes", "reloj_s", "quieto_al_final_s") if k in r}, ensure_ascii=False), flush=True)
        if not r["motivo"]:
            break
wait_writer(0)
writer.stdin.close()
writer.wait(30)
spool.rmdir()
if a.ensayo:
    out.rmdir()                                                            # falla si algo se guardó
wall = time.monotonic() - wall
if a.perfil:
    prof.disable()
    st, frames = pstats.Stats(prof).stats, max(1, (S["k"] * FPS) / PHYS_HZ)
    for (file, _, fn), (_, calls, own, cum, _) in sorted(st.items(), key=lambda x: -x[1][2])[:22]:
        print(f"PERFIL {1000 * own / frames:6.2f} ms/cuadro propios | {1000 * cum / frames:6.2f} acumulados | {calls / frames:5.1f} llamadas | {Path(file).name}:{fn}"[:150], flush=True)
print(f"TOTAL {'ensayadas sin guardar' if a.ensayo else 'guardadas'} {good} | {wall:.0f} s de reloj | {(sim_time() - s0) / wall:.2f} veces el tiempo real | {3600 * good / wall:.0f} demostraciones por hora", flush=True)
app.close()
