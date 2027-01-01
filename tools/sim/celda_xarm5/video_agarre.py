#!/usr/bin/env python3
"""Graba cómo toma el experto una herramienta, para comparar puntos de sujeción en video: dos vistas desde afuera y la cámara de la muñeca. No guarda demostraciones.

    ./python.sh video_agarre.py MUNDO.usda SALIDA --solo fruit_picker [--apoyos 0,1,2] [--conditions '{"lighting": "low_sun"}'] [--elevacion 0.104]      # dentro de Isaac, sin ROS
Escribe ``<herramienta>_<posición>/{cerca,frente,muneca}_NNNN.jpg`` (20 por segundo de simulación) y ``datos.json`` con, por cuadro, cuánto se movió la herramienta desde el
principio, la abertura, la brida y la fase, y cuánto se movió el brazo al cerrar. ``fotos_agarre.py`` hace lo mismo con fotos fijas. Las vistas de afuera muestran el acople del usuario: no se suben a git.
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
ap.add_argument("--solo", required=True)
ap.add_argument("--apoyos", default="0")
ap.add_argument("--scene", default="real_table")
ap.add_argument("--elevacion", type=float, default=0.0)
ap.add_argument("--semilla", type=int, default=700001, help="del ambiente")
ap.add_argument("--conditions", type=json.loads, help='JSON, p. ej. {"lighting": "low_sun", "aruco": ["covered", "partial"]}; lo que falte lo sortea la semilla')
ap.add_argument("--xy", type=float, nargs=2, default=[0.52, 0.0])
ap.add_argument("--abierta-rad", type=float, default=0.0, help="cuánto cerrada viaja la garra: 0 = abierta del todo (89 mm); 0.36 = 55 mm")
ap.add_argument("--desde-m", type=float, default=0.16, help="empieza a grabar cuando a la garra le falta esto para llegar")
ap.add_argument("--instancia", type=int, default=1)
ap.add_argument("--params", default=str(HERE / "grabacion_params.yaml"))
ap.add_argument("--puente", nargs="+", default=[str(HERE / "xarm5_real_params.yaml"), str(HERE / "xarm5_wrist_v2_params.yaml")])
a = ap.parse_args()
sys.path.insert(0, str(HERE))
from celda_sesion import abrir  # noqa: E402

c = abrir(a.world, a.params, a.puente, instancia=a.instancia)
c.bridge.opened = a.abierta_rad
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

W, H, P, E = 800, 600, c.P, c.E
stage = omni.usd.get_context().get_stage()
CAMS = {}
with Usd.EditContext(stage, stage.GetSessionLayer()):
    for name, fov in (("cerca", 34.0), ("frente", 34.0)):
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


try:
    for k in map(int, a.apoyos.split(",")):
        q = {"seed": a.semilla, "scene": a.scene, "conditions": a.conditions, "tool": a.solo, "xy": list(a.xy), "yaw": 0.0, "raise_m": a.elevacion, "rest_pose": k}

        def falta(turn):
            s = c.prever({**q, "yaw": float(turn)})
            g = E.meta(s)
            return (E.desvio(g, s["facing"]) if s["facing"] else 0) + 0.02 * abs(turn + 90) + (0 if c.bridge.reachable(g) else 90)

        q["yaw"] = float(min(range(-180, 180, 5), key=falta))
        out = Path(a.out) / f"{a.solo}_{k}"
        out.mkdir(parents=True, exist_ok=True)
        c.CAM.grabar = None
        c.colocar_brazo(c.bridge.home)
        c.pedir_ambiente(q)
        frames, log = [], []
        c.CAM.grabar = frames
        c.armar()
        p0 = c.sujecion()[0]
        look("cerca", p0 + np.array([-0.24, -0.42, 0.24]), p0 + [0.02, 0, 0.035])
        look("frente", p0 + np.array([0.20, 0.46, 0.22]), p0 + [0.02, 0, 0.035])
        expert, cmd = E.EXPERTS["campo"](), c.brida()

        def paso(cmd, cerrar, fase):
            c.orden(cmd, cerrar)
            del frames[:-3]
            n = len(log)
            for name, (_, an) in CAMS.items():
                cv2.imwrite(str(out / f"{name}_{n:04d}.jpg"), np.asarray(an.get_data())[:, :, 2::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out / f"muneca_{n:04d}.jpg"), frames[-1][1][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            p = c.sujecion()[0]
            log.append({"fase": fase, "brida": c.brida().round(5).tolist(), "corrida_mm": round(1000 * float(np.linalg.norm((p - p0)[:2] if fase != "sube" else 0)), 1), "alto_mm": round(1000 * float(p[2] - p0[2]), 1),
                        "apertura": round(c.apertura(), 5)})

        for _ in range(10 + int(20 * min(a.abierta_rad, 1))):
            c.orden(cmd, False)
        for _ in range(400):
            goal = c.meta(cmd[4])
            cmd, ready = expert.step(cmd, goal, c.sujecion()[0])
            if np.linalg.norm(c.brida()[:3] - goal[:3]) < a.desde_m:
                paso(cmd, False, "aproximacion")
            else:
                c.orden(cmd, False)
                del frames[:-3]
            if ready or c.BOX.err:
                break
        push = 1000 * float(np.linalg.norm(c.sujecion()[0] - p0))
        for _ in range(int(P["antes_de_cerrar_s"] * c.FPS)):
            paso(cmd, False, "aproximacion")
        for _ in range(int((P["cierre_s"] + 0.3) * c.FPS)):
            paso(cmd, True, "cierre")
        b = np.array([q["brida"][:3] for q in log if q["fase"] == "cierre"])
        base, z0 = c.brida(), c.sujecion()[0][2]
        for i in range(40):
            paso(base + np.array([0, 0, 0.06 * min(1.0, (i + 1) / 30), 0, 0]), True, "sube")
        r = {"llego": bool(ready), "error_caja": int(c.BOX.err), "empuje_antes_de_cerrar_mm": round(push, 1),
             "brazo_al_cerrar_mm": round(1000 * float(np.linalg.norm(b - b[0], axis=1).max()), 2), "subio_mm": round(1000 * float(c.sujecion()[0][2] - z0), 1), "fps": c.FPS}
        (out / "datos.json").write_text(json.dumps({**r, "pedido": q, "cuadros": log}, indent=1))
        print("VIDEO", out.name, json.dumps(r), f"{len(log)} cuadros", flush=True)
except BaseException:
    traceback.print_exc()                                                     # app.close() termina el proceso: sin esto, el error no se ve
    sys.stderr.flush()
    raise
finally:
    c.app.close()
