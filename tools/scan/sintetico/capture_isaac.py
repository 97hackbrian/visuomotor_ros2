"""F5, punto 1: captura sintetica tipo D435i de la tijera de poda sobre el ChArUco A3 (Isaac Sim 6.0, sin ventana).
Salida en OUT: color/NNNN.png (1920x1080), depth_gt/NNNN.npy (1280x720, float32 m, distancia al plano de imagen),
poses_gt.json (T_board_cam, OpenCV: x der, y abajo, z adelante, marco del tablero OpenCV), intrinsics.json, board.png,
gt_mesh.ply (malla exacta de la tijera en el marco del tablero, metros)."""
from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"renderer":"RealTimePathTracing","width":1920,"height":1080})
import sys, os, json, math
sys.path += ["/isaac-sim/exts/omni.pip.compute/pip_prebundle"]
import numpy as np, cv2, carb
carb.settings.get_settings().set("/rtx/dlss/frameGeneration", False)
carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
import omni.usd
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Sdf, Gf, Vt
OUT=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 300
SHEARS="/workspace/robo_imitate/xarm_bringup/isaac/others/Pruning_shears/scene.usdc"
for d in ("color","depth_gt"): os.makedirs(f"{OUT}/{d}",exist_ok=True)
# --- tablero ChArUco A3 (charuco_board.yaml): DICT_5X5_100, 9x7, 36/27 mm; 10 px/mm
PX=10; SQ=0.036; MK=0.027; SX,SY=9,7
board=cv2.aruco.CharucoBoard((SX,SY),SQ,MK,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
pat=board.generateImage((int(SX*SQ*1000*PX),int(SY*SQ*1000*PX)),marginSize=0,borderBits=1)
A3=(420,297); mx=(A3[0]-SX*36)/2; my=(A3[1]-SY*36)/2
img=np.full((A3[1]*PX,A3[0]*PX),255,np.uint8); img[int(my*PX):int(my*PX)+pat.shape[0],int(mx*PX):int(mx*PX)+pat.shape[1]]=pat
cv2.imwrite(f"{OUT}/board.png",img)
# marco: mundo x = X_b, y = -Y_b, z = -Z_b (Z_b de OpenCV entra al tablero). Origen del tablero = esquina sup. izq. del patron
ctx=omni.usd.get_context(); ctx.new_stage(); st=ctx.get_stage(); UsdGeom.SetStageUpAxis(st,"Z"); UsdGeom.SetStageMetersPerUnit(st,1.0)
UsdGeom.Xform.Define(st,"/World")
x0,x1=-mx/1000,(A3[0]-mx)/1000; y0,y1=-(A3[1]-my)/1000,my/1000      # mundo
mesh=UsdGeom.Mesh.Define(st,"/World/tablero")
mesh.CreatePointsAttr([Gf.Vec3f(x0,y0,0),Gf.Vec3f(x1,y0,0),Gf.Vec3f(x1,y1,0),Gf.Vec3f(x0,y1,0)])
mesh.CreateFaceVertexCountsAttr([4]); mesh.CreateFaceVertexIndicesAttr([0,1,2,3]); mesh.CreateNormalsAttr([Gf.Vec3f(0,0,1)]*4)
st_=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st",Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying); st_.Set([Gf.Vec2f(0,0),Gf.Vec2f(1,0),Gf.Vec2f(1,1),Gf.Vec2f(0,1)])
m=UsdShade.Material.Define(st,"/World/Mat/tablero"); sh=UsdShade.Shader.Define(st,"/World/Mat/tablero/S"); sh.CreateIdAttr("UsdPreviewSurface")
tx=UsdShade.Shader.Define(st,"/World/Mat/tablero/T"); tx.CreateIdAttr("UsdUVTexture"); tx.CreateInput("file",Sdf.ValueTypeNames.Asset).Set(f"{OUT}/board.png")
rd=UsdShade.Shader.Define(st,"/World/Mat/tablero/R"); rd.CreateIdAttr("UsdPrimvarReader_float2"); rd.CreateInput("varname",Sdf.ValueTypeNames.Token).Set("st")
tx.CreateInput("st",Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(),"result")
sh.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(),"rgb"); tx.CreateOutput("rgb",Sdf.ValueTypeNames.Float3)
sh.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(0.9); m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),"surface")
UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(m)
# --- tijera: misma escala que new_world_3 (0.0003 sobre cm -> 0.214 m), acostada; centro del tablero, giro 20 grados
cx_w,cy_w=SX*SQ/2,-SY*SQ/2
t=UsdGeom.Xform.Define(st,"/World/tijera"); xt=UsdGeom.Xformable(t)
xt.AddTranslateOp().Set(Gf.Vec3d(cx_w,cy_w,0)); xt.AddRotateZOp().Set(20.0); xt.AddRotateXOp().Set(180.0); xt.AddScaleOp().Set(Gf.Vec3f(0.0003,0.0003,0.0003))
st.DefinePrim("/World/tijera/modelo").GetReferences().AddReference(SHEARS)
for _ in range(10): app.update()
# apoyar en z=0 (min z = 0)
bc=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render"],useExtentsHint=False); r=bc.ComputeWorldBound(t.GetPrim()).ComputeAlignedRange()
dz=-r.GetMin()[2]+0.0005; xt.GetOrderedXformOps()[0].Set(Gf.Vec3d(cx_w,cy_w,dz)); bc.Clear()
r=bc.ComputeWorldBound(t.GetPrim()).ComputeAlignedRange(); print("TIJERA bbox mundo",[round(v,4) for v in r.GetMin()],[round(v,4) for v in r.GetMax()],flush=True)
# malla exacta en el marco del tablero (OpenCV): P_b = diag(1,-1,-1) P_w
W2B=np.diag([1.0,-1.0,-1.0]); V=[];F=[];off=0; xc=UsdGeom.XformCache()
for p in Usd.PrimRange(t.GetPrim()):
    if p.IsA(UsdGeom.Mesh):
        g=UsdGeom.Mesh(p); pts=np.array(g.GetPointsAttr().Get(),float); M=np.array(xc.GetLocalToWorldTransform(p))
        pw=pts@M[:3,:3]+M[3,:3]; cnt=np.array(g.GetFaceVertexCountsAttr().Get()); idx=np.array(g.GetFaceVertexIndicesAttr().Get())
        k=0
        for c in cnt:
            for j in range(1,c-1): F.append([idx[k]+off,idx[k+j]+off,idx[k+j+1]+off])
            k+=c
        V.append(pw@W2B.T); off+=len(pts)
V=np.concatenate(V); F=np.array(F)
with open(f"{OUT}/gt_mesh.ply","w") as f:
    f.write(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
    for v in V: f.write(f"{v[0]:.7f} {v[1]:.7f} {v[2]:.7f}\n")
    for a in F: f.write(f"3 {a[0]} {a[1]} {a[2]}\n")
print("GTMESH",len(V),len(F),flush=True)
# --- luz difusa pareja (dos lamparas con papel + cielo)
UsdLux.DomeLight.Define(st,"/World/cielo").CreateIntensityAttr(500)
for i,(x,y) in enumerate(((0.6,0.4),(-0.4,-0.6))):
    l=UsdLux.RectLight.Define(st,f"/World/lampara{i}"); l.CreateIntensityAttr(6000); l.CreateWidthAttr(0.5); l.CreateHeightAttr(0.5)
    m4=Gf.Matrix4d().SetLookAt(Gf.Vec3d(cx_w+x,cy_w+y,0.8),Gf.Vec3d(cx_w,cy_w,0),Gf.Vec3d(0,0,1)).GetInverse(); UsdGeom.Xformable(l).AddTransformOp().Set(m4)
# --- camaras: color 1920x1080 y profundidad 1280x720 alineada (misma pose y campo)
K1=dict(w=1920,h=1080,fx=1365.21,fy=1364.58,cx=964.48,cy=573.12)   # 640x480 real x 2,25 + 240 px de recorte en x
s=1280/1920; K2=dict(w=1280,h=720,fx=K1["fx"]*s,fy=K1["fy"]*s,cx=(K1["cx"]+0.5)*s-0.5,cy=(K1["cy"]+0.5)*s-0.5)
json.dump({"color":K1,"depth":K2,"nota":"OpenCV pinhole; depth alineada al color"},open(f"{OUT}/intrinsics.json","w"),indent=1)
fl=10.0
def mkcam(path,K):
    c=UsdGeom.Camera.Define(st,path); c.CreateFocalLengthAttr(fl); c.CreateHorizontalApertureAttr(K["w"]/K["fx"]*fl); c.CreateVerticalApertureAttr(K["h"]/K["fy"]*fl)
    c.CreateHorizontalApertureOffsetAttr((K["w"]/2-K["cx"])/K["fx"]*fl); c.CreateVerticalApertureOffsetAttr((K["cy"]-K["h"]/2)/K["fy"]*fl); c.CreateClippingRangeAttr(Gf.Vec2f(0.02,10))
    op=UsdGeom.Xformable(c).AddTransformOp(); return op
op1=mkcam("/World/cam_color",K1); op2=mkcam("/World/cam_depth",K2)
import omni.replicator.core as rep
rp1=rep.create.render_product("/World/cam_color",(1920,1080)); a1=rep.AnnotatorRegistry.get_annotator("rgb"); a1.attach(rp1)
rp2=rep.create.render_product("/World/cam_depth",(1280,720)); a2=rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); a2.attach(rp2)
# trayectoria: 3 vueltas (baja 25, media 45, alta 70 grados), radio 0.28-0.40 m, mirada al centro con jitter
rng=np.random.default_rng(7); poses=[]; tgt0=np.array([cx_w,cy_w,0.01])
per=[N//3,N//3,N-2*(N//3)]
for ring,(el,n) in enumerate(zip((25.0,45.0,70.0),per)):
    for k in range(n):
        az=2*math.pi*k/n+ring*0.4; d=rng.uniform(0.28,0.40); e=math.radians(el+rng.normal(0,3))
        eye=tgt0+d*np.array([math.cos(e)*math.cos(az),math.cos(e)*math.sin(az),math.sin(e)]); tgt=tgt0+rng.normal(0,0.015,3)*[1,1,0.3]
        Mu=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,tgt)),Gf.Vec3d(0,0,1)).GetInverse()
        # roll aleatorio pequeno (mano)
        Mu=Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),float(rng.normal(0,6))))*Mu
        poses.append(Mu)
for _ in range(30): app.update()
out=[]
for i,Mu in enumerate(poses):
    op1.Set(Mu); op2.Set(Mu)
    rep.orchestrator.step(rt_subframes=8,delta_time=0.0)
    rgb=np.asarray(a1.get_data())[...,:3]; dep=np.asarray(a2.get_data()).astype(np.float32)
    cv2.imwrite(f"{OUT}/color/{i:04d}.png",rgb[...,::-1]); np.save(f"{OUT}/depth_gt/{i:04d}.npy",dep)
    Tw=np.array(Mu).T                       # columna: camara USD -> mundo
    Tcv=Tw@np.diag([1,-1,-1,1])             # camara OpenCV -> mundo
    Tb=np.diag([1,-1,-1,1])@Tcv             # camara OpenCV -> tablero OpenCV
    out.append({"i":i,"T_board_cam":Tb.tolist()})
    if i%25==0: print("FRAME",i,float(np.nanmin(dep[dep>0])) if (dep>0).any() else None,flush=True)
json.dump(out,open(f"{OUT}/poses_gt.json","w"))
print("DONE",len(out),flush=True)
app.close()
