"""Prueba del USD de una herramienta escaneada en Isaac Sim 6.0 (correr con ./python.sh del contenedor de Isaac).

Suelta la herramienta desde 5 cm sobre un piso, simula 3 s y comprueba que se apoye quieta, que traiga masa, colisión y
punto_de_sujecion, y guarda una imagen de RTX con su textura.

    ./python.sh check_usd_isaac.py <carpeta_refinado> <imagen.png>
"""
import json
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "width": 1280, "height": 720})
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

D, IMG = sys.argv[1], sys.argv[2]
omni.usd.get_context().new_stage()
st = omni.usd.get_context().get_stage()
UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdPhysics.Scene.Define(st, "/World/fisica").CreateGravityMagnitudeAttr(9.81)
piso = UsdGeom.Cube.Define(st, "/World/piso")
piso.CreateSizeAttr(1.0)
x = UsdGeom.Xformable(piso)
x.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.005))
x.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 0.01))
piso.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.85, 0.85)])
UsdPhysics.CollisionAPI.Apply(piso.GetPrim())
UsdLux.DomeLight.Define(st, "/World/cielo").CreateIntensityAttr(1000.0)
h = UsdGeom.Xform.Define(st, "/World/herramienta")
h.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.05))
h.GetPrim().GetReferences().AddReference(f"{D}/herramienta.usda")
for _ in range(20):
    app.update()
prim = h.GetPrim()
rep = {"cuerpo_rigido": prim.HasAPI(UsdPhysics.RigidBodyAPI),
       "masa_kg": UsdPhysics.MassAPI(prim).GetMassAttr().Get(),
       "colision": any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim)),
       "punto_de_sujecion": st.GetPrimAtPath("/World/herramienta/punto_de_sujecion").IsValid()}
tl = omni.timeline.get_timeline_interface()
tl.play()
zs = []
for k in range(180):
    app.update()
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    zs.append(m.ExtractTranslation()[2])
tl.pause()
bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
    st.GetPrimAtPath("/World/herramienta/visual")).ComputeAlignedRange()
rep.update({"z_inicial_m": round(zs[0], 4), "z_final_m": round(zs[-1], 5),
            "movimiento_ultimo_s_mm": round(1000 * (max(zs[-60:]) - min(zs[-60:])), 3),
            "base_visual_final_m": round(bb.GetMin()[2], 4)})
import omni.replicator.core as rep_  # noqa: E402

cam = UsdGeom.Camera.Define(st, "/World/camara")
cam.CreateFocalLengthAttr(24.0)
cam.CreateHorizontalApertureAttr(20.955)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 10))
look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.16, -0.20, 0.20), Gf.Vec3d(0, 0, 0.01), Gf.Vec3d(0, 0, 1)).GetInverse()
UsdGeom.Xformable(cam).AddTransformOp().Set(look)
import carb  # noqa: E402

carb.settings.get_settings().set("/rtx/post/tonemap/op", 1)          # lineal, como la celda: los colores se pueden comparar
rp = rep_.create.render_product("/World/camara", (1280, 720))
ann = rep_.AnnotatorRegistry.get_annotator("rgb")
ann.attach([rp])
for _ in range(40):
    rep_.orchestrator.step(rt_subframes=4)
import cv2  # noqa: E402

cv2.imwrite(IMG, cv2.cvtColor(np.asarray(ann.get_data())[..., :3], cv2.COLOR_RGB2BGR))
print("PRUEBA_USD " + json.dumps(rep), flush=True)
app.close()
