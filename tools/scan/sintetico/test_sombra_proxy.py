from isaacsim import SimulationApp
app=SimulationApp({"headless":True})
import numpy as np, json, os
import omni.usd, omni.timeline
from pxr import Usd, UsdGeom, UsdLux, Gf
OUT="/workspace/robo_imitate/xarm_bringup/isaac/celda_xarm5/prueba_gsplat"
ctx=omni.usd.get_context(); ctx.new_stage(); st=ctx.get_stage(); UsdGeom.SetStageUpAxis(st,"Z"); UsdGeom.SetStageMetersPerUnit(st,1.0)
UsdGeom.Xform.Define(st,"/World")
g=UsdGeom.Cube.Define(st,"/World/suelo"); g.CreateSizeAttr(1.0); xg=UsdGeom.Xformable(g); xg.AddTranslateOp().Set(Gf.Vec3d(0,0,-0.005)); xg.AddScaleOp().Set(Gf.Vec3f(2,2,0.01)); g.CreateDisplayColorAttr([Gf.Vec3f(0.5,0.5,0.5)])
from pxr import Sdf
X={"A_splat_solo":-0.27,"B_splat_mas_malla_oculta":-0.09,"C_malla_visible":0.09,"D_malla_oculta_sola":0.27}
def splat(nm,x):
    b=UsdGeom.Xform.Define(st,f"/World/{nm}"); UsdGeom.Xformable(b).AddTranslateOp().Set(Gf.Vec3d(x,0,0.025)); st.DefinePrim(f"/World/{nm}/bola").GetReferences().AddReference(OUT+"/bola_5cm.usda")
def esfera(nm,x,oculta):
    s=UsdGeom.Sphere.Define(st,f"/World/{nm}"); s.CreateRadiusAttr(0.025 if not oculta else 0.024); s.CreateDisplayColorAttr([Gf.Vec3f(0.8,0.2,0.2)]); UsdGeom.Xformable(s).AddTranslateOp().Set(Gf.Vec3d(x,0,0.025))
    if oculta: s.GetPrim().CreateAttribute("primvars:hideForCamera",Sdf.ValueTypeNames.Bool,custom=False).Set(True)
splat("A_splat_solo",X["A_splat_solo"]); splat("B_splat",X["B_splat_mas_malla_oculta"]); esfera("B_proxy",X["B_splat_mas_malla_oculta"],True)
esfera("C_malla",X["C_malla_visible"],False); esfera("D_proxy",X["D_malla_oculta_sola"],True)
dl=UsdLux.DistantLight.Define(st,"/World/sol"); dl.CreateIntensityAttr(2000); dl.CreateAngleAttr(0.53); UsdGeom.Xformable(dl).AddRotateXYZOp().Set(Gf.Vec3f(0,-50,0))
UsdLux.DomeLight.Define(st,"/World/cielo").CreateIntensityAttr(150)
c=UsdGeom.Camera.Define(st,"/World/cam"); c.CreateFocalLengthAttr(24); c.CreateClippingRangeAttr(Gf.Vec2f(0.01,100))
m=Gf.Matrix4d().SetLookAt(Gf.Vec3d(0,-0.75,0.55),Gf.Vec3d(0,0,0),Gf.Vec3d(0,0,1)).GetInverse(); UsdGeom.Xformable(c).AddTransformOp().Set(m)
for _ in range(30): app.update()
import omni.replicator.core as rep
from PIL import Image
rp=rep.create.render_product("/World/cam",(640,480)); an=rep.AnnotatorRegistry.get_annotator("rgb"); an.attach(rp)
for _ in range(4): rep.orchestrator.step(rt_subframes=32)
im=np.asarray(an.get_data())[...,:3]; Image.fromarray(im).save(f"{OUT}/sombra_proxy_oculto.png")
# proyectar los centros y medir ground oscuro al lado (la luz viene de -x hacia +x: sombra hacia +x)
cam=st.GetPrimAtPath("/World/cam"); gc=UsdGeom.Camera(cam).GetCamera(); fr=gc.frustum
W,H=640,480; I=im.astype(int).sum(2)
def proj(p):
    vm=fr.ComputeViewMatrix(); pm=fr.ComputeProjectionMatrix(); q=pm.Transform(vm.Transform(Gf.Vec3d(*p))); return ((q[0]+1)/2*W,(1-q[1])/2*H)
ground=np.median(I[300:,:]); out={"suelo_mediana":float(ground)}
for nm,x in X.items():
    u,v=proj((x,0,0.0)); u2,v2=proj((x+0.08,0,0.0)); 
    # ventana en el suelo del lado de la sombra (+x), sin tocar el objeto
    xs=slice(int(u)+10,int(u2)); ys=slice(int(v)-6,int(v)+6); win=I[ys,xs]
    cen=im[int(proj((x,0,0.025))[1])-4:int(proj((x,0,0.025))[1])+4,int(proj((x,0,0.025))[0])-4:int(proj((x,0,0.025))[0])+4].reshape(-1,3).mean(0)
    out[nm]={"rgb_centro":[round(float(c),1) for c in cen],"px_centro":[round(u,1),round(v,1)],"min_ventana":int(win.min()),"pix_oscuros(<0.75*suelo)":int((win<0.75*ground).sum()),"pix_ventana":int(win.size)}
print("SOMBRA",json.dumps(out),flush=True); json.dump(out,open(f"{OUT}/resultado_sombra_proxy.json","w"),indent=1)
app.close()
