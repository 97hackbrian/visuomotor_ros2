#!/usr/bin/env python3
"""Imágenes del mundo de la celda desde una o varias cámaras (Isaac Sim sin ventana).

    cd /isaac-sim && ./python.sh render_cell.py MUNDO.usda SALIDA --shots shots.json
``shots.json``: lista de {"name", "size": [w, h], "K": [fx, fy, cx, cy], "T": 4x4 cámara óptica -> mundo (x derecha, y abajo, z
adelante)}, {"name", "size", "fov_deg", "eye": [...], "target": [...]} o {"name", "size", "prim": ruta de una cámara del mundo}. No guarda nada en el USD.
"""
import json
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "width": 640, "height": 480})
import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402

world, out, shots = sys.argv[1], sys.argv[2], json.load(open(sys.argv[sys.argv.index("--shots") + 1]))
settings = carb.settings.get_settings()
settings.set("/rtx/dlss/frameGeneration", False)
omni.usd.get_context().open_stage(world)
stage = omni.usd.get_context().get_stage()
while omni.usd.get_context().get_stage_loading_status()[2] > 0:
    app.update()
stage.SetEditTarget(stage.GetSessionLayer())
annots = []
for i, s in enumerate(shots):
    w, h = s["size"]
    if "prim" in s:                                   # cámara que ya está en el mundo (p. ej. la de la muñeca)
        a = rep.AnnotatorRegistry.get_annotator("rgb")
        a.attach(rep.create.render_product(s["prim"], (w, h)))
        annots.append(a)
        continue
    cam = UsdGeom.Camera.Define(stage, f"/World/CamarasPrueba/c{i}")
    f = 10.0
    if "K" in s:
        fx, fy, cx, cy = s["K"]
        T = np.array(s["T"], float) @ np.diag([1.0, -1.0, -1.0, 1.0])            # óptica (OpenCV) -> cámara USD
        cam.CreateHorizontalApertureOffsetAttr(float((w / 2 - cx) / fx * f))
        cam.CreateVerticalApertureOffsetAttr(float((cy - h / 2) / fy * f))
    else:
        eye, tgt = Gf.Vec3d(*s["eye"]), Gf.Vec3d(*s["target"])
        T = np.array(Gf.Matrix4d().SetLookAt(eye, tgt, Gf.Vec3d(0, 0, 1)).GetInverse()).T
        fx = fy = w / 2 / np.tan(np.radians(s["fov_deg"]) / 2)
    cam.CreateFocalLengthAttr(f)
    cam.CreateHorizontalApertureAttr(float(w / fx * f))
    cam.CreateVerticalApertureAttr(float(h / fy * f))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
    UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d(*T.T.flatten().tolist()))
    rp = rep.create.render_product(str(cam.GetPath()), (w, h))
    a = rep.AnnotatorRegistry.get_annotator("rgb")
    a.attach(rp)
    annots.append(a)
settings.set("/omni/replicator/captureOnPlay", False)
for _ in range(30):                                   # compila sombreadores y carga texturas
    app.update()
for _ in range(4):
    rep.orchestrator.step(rt_subframes=24)
rep.orchestrator.wait_until_complete()
import cv2  # noqa: E402

for s, a in zip(shots, annots):
    im = np.asarray(a.get_data())[:, :, :3]
    cv2.imwrite(f"{out}/{s['name']}.png", im[:, :, ::-1])
    print("IMG", s["name"], im.shape, "media", im.reshape(-1, 3).mean(0).round(1).tolist(), flush=True)
app.close()
