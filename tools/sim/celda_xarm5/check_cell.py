#!/usr/bin/env python3
"""Comprueba la física del robot dentro del mundo de la celda (Isaac Sim sin ventana). No guarda nada en el USD.

    cd /isaac-sim && ./python.sh check_cell.py MUNDO.usda [salida.json]
Mide: que el brazo se sostenga en la pose inicial, que siga un objetivo articular a velocidad de trabajo, y que el gripper cierre y
abra con su par máximo. Imprime una línea ``CHK`` por prueba.
"""
import json
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "extra_args": ["--/app/player/useFixedTimeStepping=true"]})   # el paso lo fija el USD
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402

omni.usd.get_context().open_stage(sys.argv[1])
while omni.usd.get_context().get_stage_loading_status()[2] > 0:
    app.update()
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402

stage = omni.usd.get_context().get_stage()
fps = stage.GetTimeCodesPerSecond()
tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(3):
    app.update()
art = Articulation("/World/xarm5")
names = list(art.dof_names)
arm = [names.index(f"joint{i}") for i in range(1, 6)]
grip = names.index("drive_joint")
paths = art.link_paths[0]
eef = RigidPrim(next(p for p in paths if p.endswith("/link_eef")))
fingers = RigidPrim([next(p for p in paths if p.endswith("/" + n)) for n in ("left_finger", "right_finger")])
npa = lambda x: x.numpy() if hasattr(x, "numpy") else np.asarray(x)
out = {}


def q():
    return npa(art.get_dof_positions())[0]


def target(arm_q=None, g=None):
    t = npa(art.get_dof_position_targets()).copy()
    if arm_q is not None:
        t[0, arm] = arm_q
    if g is not None:
        t[0, grip] = g
    art.set_dof_position_targets(t)


def report(name, **k):
    out[name] = k
    print("CHK", name, json.dumps(k), flush=True)


HOME = npa(art.get_dof_position_targets())[0][arm].astype(float)      # la pose inicial que trae el USD
e = []
for _ in range(int(2 * fps)):
    app.update()
    e.append(np.degrees(np.abs(q()[arm] - HOME)).max())
p = npa(eef.get_world_poses()[0])[0]
report("sostiene_pose_inicial", error_max_grados=round(float(max(e)), 4), brida_m=p.round(4).tolist(), objetivos=np.round(npa(art.get_dof_position_targets())[0][arm], 4).tolist())

goal, cur, lag = HOME + np.array([0.4, 0.3, 0.2, -0.3, 0.5]), HOME.copy(), []
for _ in range(int(2.5 * fps)):
    cur = cur + np.clip(goal - cur, -0.5 / fps, 0.5 / fps)          # 0,5 rad/s
    target(arm_q=cur)
    app.update()
    lag.append(np.degrees(np.abs(q()[arm] - cur)).max())
for _ in range(int(0.5 * fps)):
    app.update()
report("sigue_objetivo", retraso_max_grados=round(float(max(lag)), 3), error_final_grados=round(float(np.degrees(np.abs(q()[arm] - goal)).max()), 4))

for name, g in (("cierra", 0.85), ("abre", 0.0)):
    q0, t95 = q()[grip], None
    target(g=g)
    for i in range(int(3 * fps)):
        app.update()
        if t95 is None and abs(q()[grip] - g) < 0.05 * abs(g - q0):
            t95 = (i + 1) / fps
    f = npa(fingers.get_world_poses()[0])
    others = [float(q()[k]) for k in range(len(names)) if k not in arm + [grip]]
    report("gripper_" + name, objetivo=g, llega=round(float(q()[grip]), 4), segundos_95=t95 and round(t95, 2),
           seguidores=[round(min(others), 4), round(max(others), 4)], entre_dedos_m=round(float(np.linalg.norm(f[0] - f[1])), 4))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
tl.stop()
app.close()
