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
carb.settings.get_settings().set("/rtx/post/tonemap/op", 1)   # curva lineal, como la celda (ACES oscurece los tonos oscuros hasta 3x)
def reset_dlss(n=3):
    """DLSS arrastra la vista anterior por cientos de cuadros tras un salto de cámara: se reinicia 3 cuadros."""
    st = carb.settings.get_settings()
    st.set("/rtx-transient/post/dlss/forceParamReset", True)
    for _ in range(n): app.update()
    st.set("/rtx-transient/post/dlss/forceParamReset", False)
carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
import omni.usd
from pxr import Usd, UsdGeom, UsdLux, UsdShade, Sdf, Gf, Vt
import argparse
ap=argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("n",type=int,nargs="?",default=300)
ap.add_argument("--pieza",action="store_true",help="placa de unión con un ArUco por lado (DICT_6X6_50, ids 0 y 1), sujeta a la tijera")
ap.add_argument("--volteada",action="store_true",help="segunda cara: el conjunto girado 180 grados sobre el eje largo de la tijera")
ap.add_argument("--giro_z",type=float,default=20.0); ap.add_argument("--desplaz",type=float,nargs=2,default=(0.0,0.0))
ap.add_argument("--seed",type=int,default=7)
ap.add_argument("--taco",type=float,default=0.0,help="alto (m) de un taco mate de 35 x 35 mm bajo la herramienta (0 = apoyada en el tablero)")
ap.add_argument("--taco_dx",type=float,default=0.03,help="corrimiento del taco a lo largo de la herramienta (m)")
A=ap.parse_args(); OUT=A.out; N=A.n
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
# conjunto = tijera (+ placa de unión). Marco del conjunto: centrado en la tijera, z hacia arriba, eje largo en x.
cj=UsdGeom.Xform.Define(st,"/World/conjunto"); xc=UsdGeom.Xformable(cj)
op_t=xc.AddTranslateOp(); op_rz=xc.AddRotateZOp(); op_rx=xc.AddRotateXOp()
t=UsdGeom.Xform.Define(st,"/World/conjunto/tijera"); xt=UsdGeom.Xformable(t)
op_tt=xt.AddTranslateOp(); xt.AddRotateXOp().Set(180.0); xt.AddScaleOp().Set(Gf.Vec3f(0.0003,0.0003,0.0003))
st.DefinePrim("/World/conjunto/tijera/modelo").GetReferences().AddReference(SHEARS)
for _ in range(10): app.update()
bc=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render"],useExtentsHint=False)
r=bc.ComputeLocalBound(t.GetPrim()).ComputeAlignedRange(); c0=(r.GetMin()+r.GetMax())/2
op_tt.Set(Gf.Vec3d(-c0[0],-c0[1],-c0[2])); bc.Clear()                 # tijera centrada en el origen del conjunto
r=bc.ComputeLocalBound(t.GetPrim()).ComputeAlignedRange(); tmin,tmax=r.GetMin(),r.GetMax()
print("TIJERA local",[round(v,4) for v in tmin],[round(v,4) for v in tmax],flush=True)
PIEZA={}
if A.pieza:
    # placa de 40 x 40 x 3 mm que sale por el costado (+y) de la tijera, a media altura; marcador A arriba, B abajo
    PT,PS,MS=0.003,0.040,0.030; pc_=np.array([0.0,tmax[1]+PS/2-0.008,0.0])
    pl=UsdGeom.Cube.Define(st,"/World/conjunto/placa"); pl.CreateSizeAttr(1.0); xp=UsdGeom.Xformable(pl)
    xp.AddTranslateOp().Set(Gf.Vec3d(*map(float,pc_))); xp.AddScaleOp().Set(Gf.Vec3f(PS,PS,PT)); pl.CreateDisplayColorAttr([Gf.Vec3f(0.95,0.95,0.95)])
    adict=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50); eps=0.0001
    for mid,sign in ((0,1.0),(1,-1.0)):
        im=cv2.aruco.generateImageMarker(adict,mid,600); cv2.imwrite(f"{OUT}/pieza_{mid}.png",im)
        o=pc_+np.array([0,0,sign*(PT/2+eps)]); Rm=np.diag([1.0,sign,sign])     # A: ejes del conjunto; B: girado 180 sobre x
        s_=MS/2; corners=[Rm@np.array(v)+o for v in ((-s_,s_,0),(s_,s_,0),(s_,-s_,0),(-s_,-s_,0))]
        q=UsdGeom.Mesh.Define(st,f"/World/conjunto/marcador_{mid}"); q.CreatePointsAttr([Gf.Vec3f(*map(float,c)) for c in corners])
        q.CreateFaceVertexCountsAttr([4]); q.CreateFaceVertexIndicesAttr([0,1,2,3] if sign>0 else [0,3,2,1])
        pv=UsdGeom.PrimvarsAPI(q).CreatePrimvar("st",Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.faceVarying)
        pv.Set([Gf.Vec2f(0,1),Gf.Vec2f(1,1),Gf.Vec2f(1,0),Gf.Vec2f(0,0)] if sign>0 else [Gf.Vec2f(0,1),Gf.Vec2f(0,0),Gf.Vec2f(1,0),Gf.Vec2f(1,1)])
        mm=UsdShade.Material.Define(st,f"/World/Mat/m{mid}"); sh2=UsdShade.Shader.Define(st,f"/World/Mat/m{mid}/S"); sh2.CreateIdAttr("UsdPreviewSurface")
        tx2=UsdShade.Shader.Define(st,f"/World/Mat/m{mid}/T"); tx2.CreateIdAttr("UsdUVTexture"); tx2.CreateInput("file",Sdf.ValueTypeNames.Asset).Set(f"{OUT}/pieza_{mid}.png")
        rd2=UsdShade.Shader.Define(st,f"/World/Mat/m{mid}/R"); rd2.CreateIdAttr("UsdPrimvarReader_float2"); rd2.CreateInput("varname",Sdf.ValueTypeNames.Token).Set("st")
        tx2.CreateInput("st",Sdf.ValueTypeNames.Float2).ConnectToSource(rd2.ConnectableAPI(),"result"); tx2.CreateOutput("rgb",Sdf.ValueTypeNames.Float3)
        sh2.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).ConnectToSource(tx2.ConnectableAPI(),"rgb"); sh2.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(0.9)
        mm.CreateSurfaceOutput().ConnectToSource(sh2.ConnectableAPI(),"surface"); UsdShade.MaterialBindingAPI.Apply(q.GetPrim()).Bind(mm)
        Tm=np.eye(4); Tm[:3,:3]=Rm; Tm[:3,3]=o; PIEZA[mid]=Tm                         # marcador -> conjunto (OpenCV: x der, y arriba, z hacia fuera)
# pose del conjunto: centro del tablero (+ desplazamiento), giro en z y volteo sobre x; apoyado en z = 0
op_rz.Set(float(A.giro_z)); op_rx.Set(180.0 if A.volteada else 0.0)
zlow=tmax[2] if A.volteada else -tmin[2]                    # apoyada en el tablero
op_t.Set(Gf.Vec3d(cx_w+A.desplaz[0],cy_w+A.desplaz[1],float(zlow)+0.0005+A.taco))
if A.taco>0:                                                     # taco: se ve en la toma, no es parte de la herramienta
    tc=UsdGeom.Cube.Define(st,"/World/taco"); tc.CreateSizeAttr(1.0); xtc=UsdGeom.Xformable(tc)
    a_=math.radians(A.giro_z); xtc.AddTranslateOp().Set(Gf.Vec3d(cx_w+A.desplaz[0]+A.taco_dx*math.cos(a_),cy_w+A.desplaz[1]+A.taco_dx*math.sin(a_),A.taco/2))
    xtc.AddRotateZOp().Set(float(A.giro_z)); xtc.AddScaleOp().Set(Gf.Vec3f(0.035,0.035,float(A.taco))); tc.CreateDisplayColorAttr([Gf.Vec3f(0.45,0.42,0.38)])
for _ in range(5): app.update()
xcache=UsdGeom.XformCache(); T_w_cj=np.array(xcache.GetLocalToWorldTransform(cj.GetPrim())).T
W2Bh=np.diag([1.0,-1.0,-1.0,1.0]); T_b_cj=W2Bh@T_w_cj
json.dump({"T_board_conjunto":T_b_cj.tolist(),"T_conjunto_marcador":{str(k):v.tolist() for k,v in PIEZA.items()},"volteada":A.volteada},open(f"{OUT}/conjunto_gt.json","w"),indent=1)
bc.Clear(); r=bc.ComputeWorldBound(t.GetPrim()).ComputeAlignedRange(); print("TIJERA bbox mundo",[round(v,4) for v in r.GetMin()],[round(v,4) for v in r.GetMax()],flush=True)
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
rng=np.random.default_rng(A.seed); poses=[]; tgt0=np.array([cx_w,cy_w,0.01])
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
    reset_dlss()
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
