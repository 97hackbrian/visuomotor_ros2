#!/usr/bin/env python3
"""¿El gripper abierto es rígido al empujarlo contra la mesa, como el real? (Isaac Sim sin ventana; no guarda nada en el USD)

    cd /isaac-sim && ./python.sh check_gripper_stop.py MUNDO.usda [--xy 0.45 -0.15]
Baja la brida, con la garra vertical y abierta, hasta pasar el contacto (brida a ~0,187 m). Las puntas deben quedar en la mesa y las juntas de la
garra en su tope (0 rad): lo que cede es el brazo, y ahí salta C31.

2026-12-30: fallaba (a 7 mm bajo el contacto la garra se abría 0,18 rad más allá del tope, y a 6 cm, 1,18 rad). La causa es la poca inercia de los
eslabones de la garra (23–48 g): PhysX no sostiene sus topes contra el brazo. Seguía igual con las juntas trabadas en [0, 0], sin mimic y con drives
de 1e4 N·m, con PGS y sin autocolisiones. Lo arregla la armadura de build_robot.py (GRIPPER_ARMATURE): 1e-3 kg·m² basta y 1e-4 no. Con 0,005 la
brida se detiene en 0,187 m con la garra en 0,000 rad.
"""
import argparse
import math
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("--xy", type=float, nargs=2, default=[0.45, -0.15])
ap.add_argument("--alturas", type=float, nargs="+", default=[0.25, 0.19, 0.18, 0.16])
a = ap.parse_args()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "extra_args": ["--/app/player/useFixedTimeStepping=true"]})
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from virtual_control_box import inverse  # noqa: E402

omni.usd.get_context().open_stage(a.world)
while omni.usd.get_context().get_stage_loading_status()[2] > 0:
    app.update()
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402

stage = omni.usd.get_context().get_stage()
fps, base_z = stage.GetTimeCodesPerSecond(), 0.425
npa = lambda x: x.numpy() if hasattr(x, "numpy") else np.asarray(x)
omni.timeline.get_timeline_interface().play()
for _ in range(3):
    app.update()
art = Articulation("/World/xarm5")
names, paths = list(art.dof_names), art.link_paths[0]
arm = [names.index(f"joint{i}") for i in range(1, 6)]
grip = [i for i in range(len(names)) if i not in arm]
flange = RigidPrim(next(p for p in paths if p.endswith("/link_eef")))
links = [p for p in paths if p.endswith(("/left_finger", "/right_finger"))]
fingers, shape = RigidPrim(links), []
for p in links:                                                   # puntos de cada dedo en el marco de su eslabón
    x, v = UsdGeom.XformCache(0), []
    inv = x.GetLocalToWorldTransform(stage.GetPrimAtPath(p)).GetInverse()
    for m in Usd.PrimRange(stage.GetPrimAtPath(p), Usd.TraverseInstanceProxies()):
        if m.IsA(UsdGeom.Mesh):
            q = np.array(UsdGeom.Mesh(m).GetPointsAttr().Get(), float)
            v.append((np.c_[q, np.ones(len(q))] @ np.array(x.GetLocalToWorldTransform(m) * inv))[:, :3])
    shape.append(np.concatenate(v))


def tips():
    pos, quat = (npa(v) for v in fingers.get_world_poses())
    out = []
    for v, p, (w, x, y, z) in zip(shape, pos, quat):
        out.append(float((v @ np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]) + p[2]).min()) - base_z)
    return out


cur = npa(art.get_dof_position_targets())[0][arm].astype(float)
prev, ok = cur.tolist(), True
for z in a.alturas:
    prev = inverse((*a.xy, z, math.pi, 0.0, math.atan2(a.xy[1], a.xy[0])), prev)
    for _ in range(int(6 * fps)):
        cur = cur + np.clip(np.array(prev) - cur, -0.5 / fps, 0.5 / fps)
        t = npa(art.get_dof_position_targets()).copy()
        t[0, arm], t[0, names.index("drive_joint")] = cur, 0.0
        art.set_dof_position_targets(t)
        app.update()
        if np.abs(np.array(prev) - cur).max() < 1e-6:
            break
    for _ in range(int(0.7 * fps)):
        app.update()
    q = npa(art.get_dof_positions())[0]
    worst = min(float(q[i]) for i in grip)
    ok &= worst > -0.03
    print(f"CHK pedido {z:.3f} | brida {float(npa(flange.get_world_poses()[0])[0][2]) - base_z:.4f} | puntas {[round(v, 4) for v in tips()]} (mesa 0.020) | la garra pasa su tope {max(0.0, -worst):.3f} rad"
          f" | desvío del brazo {np.abs(q[arm] - prev).max():.4f} rad", flush=True)
print("CHK RESUMEN", "bien: el tope aguanta" if ok else "MAL: la garra se abre más allá de su tope", flush=True)
app.close()
