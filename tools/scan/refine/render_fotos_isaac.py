#!/usr/bin/env python3
"""Dibuja en Isaac Sim el modelo terminado desde la misma cámara que cada foto real (las vistas de foto_vs_modelo.py).

    ./python.sh render_fotos_isaac.py SALIDA/vistas.json SALIDA [--modelos CARPETA]        # dentro de Isaac; escribe render_<nombre>.png
``--modelos``: carpeta con ``<herramienta>/modelo.usda`` y ``textura.png``, si las rutas de vistas.json no existen dentro del contenedor. Cada herramienta se apoya en un piso
gris claro, del lado contrario a la cámara. Con el trazado de rayos en tiempo real: el de caminos sale negro si faltan los pesos del reductor de ruido de OptiX.
"""
import argparse
import json
import math

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("vistas")
ap.add_argument("salida")
ap.add_argument("--modelos")
a = ap.parse_args()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "width": 1000, "height": 1000})
import carb  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

V, s = json.load(open(a.vistas)), carb.settings.get_settings()
for k, v in (("/rtx/dlss/frameGeneration", False), ("/rtx/post/dlss/execMode", 2), ("/rtx/post/tonemap/op", 1), ("/rtx/post/histogram/enabled", False), ("/omni/replicator/captureOnPlay", False)):
    s.set(k, v)
omni.usd.get_context().new_stage()
st = omni.usd.get_context().get_stage()
UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
piso = UsdShade.Material.Define(st, "/World/piso")
sh = UsdShade.Shader.Define(st, "/World/piso/s")
sh.CreateIdAttr("UsdPreviewSurface")
sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.78, 0.78, 0.79))
sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
piso.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
UsdLux.DomeLight.Define(st, "/World/cielo").CreateIntensityAttr(520.0)
lado = math.ceil(math.sqrt(len(V)))
for i, v in enumerate(V):                                                  # cada vista, con su propia copia de la herramienta, a 6 m de las demás
    b, arriba = f"/World/v{i}", 1 if v["elevacion_deg"] > 0 else -1
    UsdGeom.Xform.Define(st, b).AddTranslateOp().Set(Gf.Vec3d(6.0 * (i % lado), 6.0 * (i // lado), 0))
    h = UsdGeom.Xform.Define(st, b + "/herramienta")
    h.GetPrim().GetReferences().AddReference(f"{a.modelos}/{v['herramienta']}/modelo.usda" if a.modelos else v["modelo"])
    for p in Usd.PrimRange(h.GetPrim()):
        if p.GetName() == "colision":
            UsdGeom.Imageable(p).MakeInvisible()
    z, m, q = v["z_m"][0] - 5e-4 if arriba > 0 else v["z_m"][1] + 5e-4, UsdGeom.Mesh.Define(st, b + "/piso"), 1.6
    m.CreatePointsAttr([(-q, -q, z), (q, -q, z), (q, q, z), (-q, q, z)])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(piso)
    luz = UsdLux.SphereLight.Define(st, b + "/luz")
    luz.CreateRadiusAttr(0.22)
    luz.CreateIntensityAttr(13000.0)
    luz.CreateColorAttr(Gf.Vec3f(1, 0.985, 0.96))
    luz.AddTranslateOp().Set(Gf.Vec3d(-0.7, 0.5, 1.5 * arriba))
    cam, (w, alto), (fx, fy, cx, cy), f = UsdGeom.Camera.Define(st, b + "/camara"), v["tamano"], v["K"], 10.0
    T = np.array(v["T"]) @ np.diag([1.0, -1.0, -1.0, 1.0])                  # óptica (OpenCV) -> cámara USD
    cam.CreateFocalLengthAttr(f)
    cam.CreateHorizontalApertureAttr(w / fx * f)
    cam.CreateVerticalApertureAttr(alto / fy * f)
    cam.CreateHorizontalApertureOffsetAttr((w / 2 - cx) / fx * f)
    cam.CreateVerticalApertureOffsetAttr((cy - alto / 2) / fy * f)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20))
    cam.AddTransformOp().Set(Gf.Matrix4d(*T.T.flatten().tolist()))
while omni.usd.get_context().get_stage_loading_status()[2] > 0:
    app.update()
for _ in range(20):
    app.update()
for i, v in enumerate(V):
    rp, an = rep.create.render_product(f"/World/v{i}/camara", tuple(v["tamano"])), rep.AnnotatorRegistry.get_annotator("rgb")
    an.attach(rp)
    for _ in range(3):
        rep.orchestrator.step(rt_subframes=32)
    rep.orchestrator.wait_until_complete()
    im = np.asarray(an.get_data())[:, :, :3]
    cv2.imwrite(f"{a.salida}/render_{v['nombre']}.png", im[:, :, ::-1])
    print("IMG", v["nombre"], im.reshape(-1, 3).mean(0).round(1).tolist(), flush=True)
    an.detach()
    rp.destroy()
app.close()
