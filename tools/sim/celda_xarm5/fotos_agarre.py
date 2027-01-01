#!/usr/bin/env python3
"""Fotos de cómo toma el experto cada herramienta en la celda simulada: desde afuera (robot entero y de cerca) y con la cámara de la muñeca. No guarda demostraciones.

    ./python.sh fotos_agarre.py MUNDO.usda SALIDA [--solo sickle,sprayer] [--scene real_table] [--conditions '{"lighting": "dim"}'] [--elevacion 0.104]      # dentro de Isaac, sin ROS
Cada herramienta queda con las hojas hacia adelante (el rociador, con el mango hacia el robot). Escribe ``<herramienta>_{abierta,cerrada}_{lejos,atras,frente,muneca}.jpg``.
Las vistas de afuera muestran el acople del usuario: no se suben a git.
"""
import argparse
import json
import math
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("out")
ap.add_argument("--solo", default="")
ap.add_argument("--scene", default="real_table")
ap.add_argument("--elevacion", type=float, default=0.0)
ap.add_argument("--semilla", type=int, default=700001, help="del ambiente")
ap.add_argument("--conditions", type=json.loads, help='JSON, p. ej. {"lighting": "low_sun", "aruco": ["covered", "partial"]}; lo que falte lo sortea la semilla')
ap.add_argument("--xy", type=float, nargs=2, default=[0.52, 0.0])
ap.add_argument("--apoyos", nargs="?", const="todos", help="de la que rueda, una foto por cada posición natural, o solo las indicadas: 1,6")
ap.add_argument("--corre-mm", type=float, default=0.0, help="prueba el punto de sujeción corrido a lo largo de la parte: + hacia las hojas, - hacia el mango. No cambia el modelo")
ap.add_argument("--instancia", type=int, default=1, help="IP de la caja virtual: otra que la de un simulador que ya corra")
ap.add_argument("--params", default=str(HERE / "grabacion_params.yaml"))
ap.add_argument("--puente", nargs="+", default=[str(HERE / "xarm5_real_params.yaml"), str(HERE / "xarm5_wrist_v2_params.yaml")])
a = ap.parse_args()
sys.path.insert(0, str(HERE))
from celda_sesion import abrir  # noqa: E402

c = abrir(a.world, a.params, a.puente, instancia=a.instancia)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

W, H, P, E = 960, 720, c.P, c.E
stage = omni.usd.get_context().get_stage()
CAMS = {}
with Usd.EditContext(stage, stage.GetSessionLayer()):
    for name, fov in (("lejos", 40.0), ("atras", 34.0), ("frente", 34.0)):
        cam = UsdGeom.Camera.Define(stage, f"/World/CamarasFotos/{name}")
        wide = 20.0 * math.tan(math.radians(fov) / 2)
        cam.CreateFocalLengthAttr(10.0)
        cam.CreateHorizontalApertureAttr(wide)
        cam.CreateVerticalApertureAttr(wide * H / W)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
        CAMS[name] = [UsdGeom.Xformable(cam).AddTransformOp(), rep.AnnotatorRegistry.get_annotator("rgb")]
        CAMS[name][1].attach(rep.create.render_product(str(cam.GetPath()), (W, H)))
BASE = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/xarm5")).ExtractTranslation())


def look(name, eye, target):
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye + BASE)), Gf.Vec3d(*map(float, target + BASE)), Gf.Vec3d(0, 0, 1)).GetInverse()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        CAMS[name][0].Set(m)


def shoot(tool, when, cmd, closed, frames):
    for _ in range(40):                                                     # quieto: el trazado de rayos termina de acumular
        c.orden(cmd, closed)
    for name, (_, an) in CAMS.items():
        cv2.imwrite(f"{a.out}/{tool}_{when}_{name}.jpg", np.asarray(an.get_data())[:, :, 2::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(f"{a.out}/{tool}_{when}_muneca.jpg", frames[-1][1][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    cuerpos = [x[c.ENV.ep.tool] for x in (c.ENV.bodies, c.ENV.arms) if c.ENV.ep.tool in x]
    poses = [[list(map(float, p)), [q.GetReal(), *q.GetImaginary()]] for p, q in map(c.G["_pose"], cuerpos)]           # para dibujar la garra sobre el modelo
    Path(f"{a.out}/{tool}_{when}.json").write_text(json.dumps({"brida": c.brida().tolist(), "base": BASE.tolist(), "cuerpos": poses, "bisagra_deg": c.bisagra(), "apertura": c.apertura()}))


try:
    Path(a.out).mkdir(parents=True, exist_ok=True)
    todo = [(t, k) for t in c.herramientas() if not a.solo or t in a.solo.split(",") for k in range(len(c.info_herramienta(t).get("rest_poses") or [0]))
            if (k == 0 if not a.apoyos else a.apoyos == "todos" or str(k) in a.apoyos.split(","))]
    for tool in {t for t, _ in todo} if a.corre_mm else ():
        info = c.info_herramienta(tool)
        info["grasp"] = (np.array(info["grasp"]) + np.array(info["axis"]) * a.corre_mm / 1000).tolist()
    for tool, k in todo:
        q = {"rest_pose": k, "seed": a.semilla, "scene": a.scene, "conditions": a.conditions, "tool": tool, "xy": list(a.xy), "yaw": 0.0, "raise_m": a.elevacion}
        ax = c.prever(q)["axis"]
        stands = abs(ax[2]) >= 0.17
        q["yaw"] = 180.0 if stands else -math.degrees(math.atan2(ax[1], ax[0]))
        if stands:
            q["xy"][0] += 0.08
        if c.prever(q)["facing"]:                                             # atravesada, para que el brazo pueda alinearse con hacia dónde mira
            def falta(turn):
                s = c.prever({**q, "yaw": float(turn)})
                g = E.meta(s)
                return E.desvio(g, s["facing"]) + 0.02 * abs(turn + 90) + (0 if c.bridge.reachable(g) else 90)
            q["yaw"] = float(min(range(-180, 180, 5), key=falta))
        c.CAM.grabar = None
        c.colocar_brazo(c.bridge.home)
        off = c.pedir_ambiente(q)
        frames = []
        c.CAM.grabar = frames
        c.armar()
        expert, cmd, ready = E.EXPERTS["campo"](), c.brida(), False
        for _ in range(10):
            c.orden(cmd, False)
        for _ in range(400):
            cmd, ready = expert.step(cmd, c.meta(cmd[4]), c.sujecion()[0])
            c.orden(cmd, False)
            del frames[:-3]
            if ready or c.BOX.err:
                break
        p = c.sujecion()[0]
        tool += f"_{k}" if a.apoyos else ""
        look("lejos", np.array([1.35, -1.25, 0.75]), np.array([0.30, 0.0, 0.28]))
        d = np.array([-0.10, -0.60, 0.17]) if stands else np.array([-0.24, -0.42, 0.24])
        look("atras", p + d, p + [0.02, 0, 0.035])
        look("frente", p + (np.array([0.10, 0.60, 0.17]) if stands else np.array([0.20, 0.46, 0.22])), p + [0.02, 0, 0.035])
        shoot(tool, "abierta", cmd, False, frames)
        z0 = c.sujecion()[0][2]
        shoot(tool, "cerrada", cmd, True, frames)
        moved = 1000 * float(np.linalg.norm(c.sujecion()[0] - p))
        opening, base = c.apertura(), c.brida()
        for k in range(30):
            c.orden(base + np.array([0, 0, 0.04 * min(1.0, (k + 1) / 24), 0, 0]), True)
        print("FOTO", tool, "llegó" if ready else "NO llegó", f"error {int(c.BOX.err)}, corrida {off:.1f} mm, apertura {opening:.5f}, empujada {moved:.1f} mm, subió {1000 * (c.sujecion()[0][2] - z0):.0f} mm", flush=True)
except BaseException:
    traceback.print_exc()                                                     # app.close() termina el proceso: sin esto, el error no se ve
    sys.stderr.flush()
    raise
finally:
    c.app.close()
