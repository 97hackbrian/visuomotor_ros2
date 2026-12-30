"""Metodo B: gsplat 2DGS con supervision de profundidad (D435i simulada), consistencia de normales, distorsion y
afinado de poses por toma. Malla: fusion TSDF de la profundidad mediana renderizada (poses afinadas). Salidas en metros."""
import sys, os, json, time, math, argparse, numpy as np, cv2, torch, open3d as o3d
sys.path.insert(0,"/work/scripts"); from common import *
from gsplat import rasterization_2dgs
from gsplat.strategy import DefaultStrategy
ap=argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--init",required=True)
ap.add_argument("--iters",type=int,default=15000); ap.add_argument("--lambda_depth",type=float,default=20.0)
ap.add_argument("--lambda_normal",type=float,default=0.05); ap.add_argument("--lambda_dist",type=float,default=100.0)
ap.add_argument("--pose_opt",type=int,default=0); ap.add_argument("--vox",type=float,default=0.0005); ap.add_argument("--seed",type=int,default=0); ap.add_argument("--depth_kind",default="expected"); ap.add_argument("--reg_start",type=int,default=3000); ap.add_argument("--max_scale",type=float,default=0.005); ap.add_argument("--log_every",type=int,default=1000); ap.add_argument("--pose_lr",type=float,default=1e-5)
a=ap.parse_args(); D=a.data; OUT=a.out; os.makedirs(OUT,exist_ok=True); torch.manual_seed(a.seed); np.random.seed(a.seed)
dev="cuda"; t0=time.time(); torch.cuda.reset_peak_memory_stats()
K,gt,ch,train,test=load(D); kd=K["depth"]; W,H=kd["w"],kd["h"]; Kt=torch.tensor(Kmat(kd),dtype=torch.float32,device=dev)
G=gt_mesh(D); lo,hi=roi_from_gt(G)
# --- datos de entrenamiento (en GPU, 1280x720)
board_poly=np.array([[-0.048,-0.0225,0],[0.372,-0.0225,0],[0.372,0.2745,0],[-0.048,0.2745,0]])   # A3 en el marco del tablero
imgs=[];deps=[];masks=[];Tch=[]
for i in train:
    c=cv2.cvtColor(cv2.resize(cv2.imread(f"{D}/color_d435i/{i:04d}.jpg"),(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    d=cv2.imread(f"{D}/depth_d435i/{i:04d}.png",cv2.IMREAD_UNCHANGED).astype(np.float32)/1e4
    T=np.array(ch[i]["T_board_cam"]); Tcb=np.linalg.inv(T); p=(Kmat(kd)@(Tcb[:3,:3]@board_poly.T+Tcb[:3,3:4])); uv=(p[:2]/p[2]).T
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.round(uv).astype(np.int32)],1)
    imgs.append(torch.from_numpy(c)); deps.append(torch.from_numpy(d)); masks.append(torch.from_numpy(m.astype(bool))); Tch.append(torch.tensor(T,dtype=torch.float32))
imgs=torch.stack(imgs).to(dev).float()/255; deps=torch.stack(deps).to(dev); masks=torch.stack(masks).to(dev); Tch=torch.stack(Tch).to(dev)
NV=len(train); print("vistas",NV,flush=True)
# --- inicializacion desde la nube de la TSDF (metodo A), dentro del tablero
pc=o3d.io.read_triangle_mesh(a.init); P=np.asarray(pc.vertices); C=np.asarray(pc.vertex_colors)
sel=(P[:,0]>-0.05)&(P[:,0]<0.375)&(P[:,1]>-0.025)&(P[:,1]<0.277)&(P[:,2]>-0.08)&(P[:,2]<0.01); P=P[sel];C=C[sel]
if len(P)>400000: k=np.random.choice(len(P),400000,replace=False); P=P[k];C=C[k]
pcd=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); dd=np.asarray(pcd.compute_nearest_neighbor_distance()); dd=np.clip(dd,2e-4,3e-3)
N=len(P); print("gaussianas iniciales",N,flush=True)
def inv_sig(x): return math.log(x/(1-x))
params=torch.nn.ParameterDict({
 "means":torch.nn.Parameter(torch.tensor(P,dtype=torch.float32,device=dev)),
 "scales":torch.nn.Parameter(torch.log(torch.tensor(dd,dtype=torch.float32,device=dev))[:,None].repeat(1,3)),
 "quats":torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(N,4,device=dev),dim=-1)),
 "opacities":torch.nn.Parameter(torch.full((N,),inv_sig(0.5),device=dev)),
 "sh0":torch.nn.Parameter(((torch.tensor(C,dtype=torch.float32,device=dev)-0.5)/0.28209479)[:,None,:]),
 "shN":torch.nn.Parameter(torch.zeros(N,15,3,device=dev))})
sc_lr=1.0
lrs={"means":1.6e-4*0.3,"scales":5e-3,"quats":1e-3,"opacities":5e-2,"sh0":2.5e-3,"shN":2.5e-3/20}
opt={k:torch.optim.Adam([{"params":params[k],"lr":lrs[k],"name":k}],eps=1e-15) for k in params}
sched=torch.optim.lr_scheduler.ExponentialLR(opt["means"],gamma=0.01**(1.0/a.iters))
# afinado de poses: delta se(3) por vista
dpose=torch.nn.Parameter(torch.zeros(NV,6,device=dev)); popt=torch.optim.Adam([dpose],lr=a.pose_lr if a.pose_opt else 0.0)
def se3_exp(x):
    w=x[:,:3]; v=x[:,3:]; th=w.norm(dim=-1,keepdim=True).clamp_min(1e-9); k=w/th
    Kx=torch.zeros(len(x),3,3,device=x.device); Kx[:,0,1]=-k[:,2];Kx[:,0,2]=k[:,1];Kx[:,1,0]=k[:,2];Kx[:,1,2]=-k[:,0];Kx[:,2,0]=-k[:,1];Kx[:,2,1]=k[:,0]
    s=torch.sin(th)[...,None];c=torch.cos(th)[...,None]; R=torch.eye(3,device=x.device)+s*Kx+(1-c)*(Kx@Kx)
    T=torch.eye(4,device=x.device).repeat(len(x),1,1); T[:,:3,:3]=R; T[:,:3,3]=v; return T
strategy=DefaultStrategy(verbose=False,key_for_gradient="gradient_2dgs",refine_start_iter=500,refine_stop_iter=int(a.iters*0.6),
                         grow_grad2d=0.0002,prune_opa=0.05,reset_every=3000)
strategy.check_sanity(params,opt); state=strategy.initialize_state(scene_scale=0.3)
def render(idx,Tbc,mode="RGB+ED"):
    vm=torch.linalg.inv(Tbc)
    colors=torch.cat([params["sh0"],params["shN"]],1)
    return rasterization_2dgs(means=params["means"],quats=params["quats"],scales=torch.exp(params["scales"]),opacities=torch.sigmoid(params["opacities"]),
        colors=colors,viewmats=vm,Ks=Kt[None].repeat(len(vm),1,1),width=W,height=H,sh_degree=min(3,step//1000) if 'step' in globals() else 3,
        render_mode=mode,distloss=True,near_plane=0.05,far_plane=3.0,packed=False,absgrad=False)
log=[]
for step in range(a.iters):
    j=np.random.randint(NV); T=Tch[j:j+1]@se3_exp(dpose[j:j+1]) if a.pose_opt and step>1000 else Tch[j:j+1]
    rc,ra,rn,sn,rd,rm,info=render([j],T)
    rgb=rc[...,:3][0]; ed=rc[...,3][0]; m=masks[j]
    l_rgb=(rgb-imgs[j]).abs()[m].mean()
    dm=deps[j]; vd=m&(dm>0)
    l_d=((ed if a.depth_kind=='expected' else rm[0,...,0])-dm).abs()[vd].mean() if vd.any() else torch.zeros((),device=dev)
    l_n=(1-(rn[0]*sn.reshape(H,W,3)*ra[0].detach()).sum(-1))[m&(ra[0,...,0]>0.5)].mean() if step>a.reg_start else torch.zeros((),device=dev)
    l_dist=rd[0,...,0][m].mean() if step>a.reg_start else torch.zeros((),device=dev)
    loss=l_rgb+a.lambda_depth*l_d+a.lambda_normal*l_n+a.lambda_dist*l_dist
    strategy.step_pre_backward(params,opt,state,step,info)
    loss.backward()
    for o in opt.values(): o.step(); o.zero_grad(set_to_none=True)
    if a.pose_opt and step>1000:
        with torch.no_grad(): keep_rows=dpose.detach().clone()
        popt.step()
        with torch.no_grad(): r=dpose.data[j].clone(); dpose.data.copy_(keep_rows); dpose.data[j]=r
    popt.zero_grad(set_to_none=True); sched.step()
    strategy.step_post_backward(params,opt,state,step,info,packed=False)
    with torch.no_grad(): params["scales"].data.clamp_(max=math.log(a.max_scale))
    if step%a.log_every==0 or step==a.iters-1:
        e={"step":step,"N":len(params["means"]),"l_rgb":round(l_rgb.item(),4),"l_depth_mm":round(l_d.item()*1000,3),"l_n":round(float(l_n),4),"l_dist":round(float(l_dist),6),
           "scale_max_mm":round(float(torch.exp(params["scales"][:,:2]).max()*1000),2),"scale_p99_mm":round(float(torch.quantile(torch.exp(params["scales"][:,:2].max(1).values[:100000]),0.99)*1000),3),"opa_med":round(float(torch.sigmoid(params["opacities"]).median()),3),"lr_means":opt["means"].param_groups[0]["lr"],"pose_dt_mm":round(float(dpose[:,3:].norm(dim=-1).mean()*1000),3),"min":round((time.time()-t0)/60,2)}
        log.append(e); print("LOG",json.dumps(e),flush=True)
train_min=(time.time()-t0)/60; vram=torch.cuda.max_memory_allocated()/2**30
# --- poses afinadas frente a las exactas
with torch.no_grad():
    Tref=(Tch@se3_exp(dpose)).cpu().numpy() if a.pose_opt else Tch.cpu().numpy()
def perr(Ts): 
    et=[np.linalg.norm(T[:3,3]-gt[i][:3,3])*1000 for T,i in zip(Ts,train)]; return round(float(np.median(et)),3),round(float(np.percentile(et,95)),3)
# alinear (las poses afinadas pueden derivar en bloque): error relativo tras quitar la transformacion rigida media no se hace; se reporta crudo
pose_rep={"charuco_mm(mediana,p95)":perr(Tch.cpu().numpy()),"afinadas_mm(mediana,p95)":perr(Tref)}
# --- splat .ply (formato 3DGS; 2DGS: escala_2 ~ 0)
with torch.no_grad():
    Pm=params["means"].cpu().numpy(); S=params["scales"].cpu().numpy().copy(); S[:,2]=math.log(1e-7); Q=torch.nn.functional.normalize(params["quats"],dim=-1).cpu().numpy()
    O=params["opacities"].cpu().numpy(); F0=params["sh0"][:,0].cpu().numpy(); FR=params["shN"].transpose(1,2).reshape(len(Pm),-1).cpu().numpy()
    props=["x","y","z","nx","ny","nz"]+[f"f_dc_{k}" for k in range(3)]+[f"f_rest_{k}" for k in range(FR.shape[1])]+["opacity"]+[f"scale_{k}" for k in range(3)]+[f"rot_{k}" for k in range(4)]
    arr=np.concatenate([Pm,np.zeros_like(Pm),F0,FR,O[:,None],S,Q],1).astype("<f4")
    with open(f"{OUT}/splat_2dgs_marco_tablero.ply","wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"%len(Pm)+"".join("property float %s\n"%p for p in props)+"end_header\n").encode()); f.write(arr.tobytes())
# --- malla: TSDF de la profundidad mediana renderizada en las vistas de entrenamiento (poses afinadas)
vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=a.vox,sdf_trunc=4*a.vox,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
intr=o3d.camera.PinholeCameraIntrinsic(W,H,kd["fx"],kd["fy"],kd["cx"],kd["cy"])
with torch.no_grad():
    for j in range(NV):
        T=torch.tensor(Tref[j:j+1],device=dev); rc,ra,rn,sn,rd,rm,_=render([j],T)
        col=(rc[0,...,:3].clamp(0,1)*255).byte().cpu().numpy(); dep=rm[0,...,0].clone(); dep[ra[0,...,0]<0.5]=0
        rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(col)),o3d.geometry.Image(dep.cpu().numpy().astype(np.float32)),depth_scale=1.0,depth_trunc=0.6,convert_rgb_to_intensity=False)
        vol.integrate(rgbd,intr,np.linalg.inv(Tref[j]))
m=vol.extract_triangle_mesh(); m.compute_vertex_normals(); o3d.io.write_triangle_mesh(f"{OUT}/escena_2dgs_tsdf.ply",m)
rec=crop_mesh(m,lo,hi); o3d.io.write_triangle_mesh(f"{OUT}/objeto_2dgs.ply",rec)
total_min=(time.time()-t0)/60
res={"metodo":"B: gsplat 2DGS + profundidad + normales + distorsion"+(" + afinado de poses" if a.pose_opt else ""),"args":vars(a),"tomas_usadas":NV,
     "minutos_entrenamiento":round(train_min,2),"minutos_total":round(total_min,2),"vram_pico_GiB_torch":round(vram,2),"gaussianas":len(Pm),"poses":pose_rep,
     "superficie":surface_metrics(rec,G,lo,hi),"cotas":cotas(rec,G,lo,hi),"log":log}
# --- tomas de prueba: IoU (malla, pose exacta) y PSNR del splat (pose ChArUco, sin afinar: como en uso real)
ious=[];psn=[];ious_s=[]
obj=torch.tensor(np.stack([lo,hi]),device=dev,dtype=torch.float32)
for i in test:
    kc=dict(fx=kd["fx"],fy=kd["fy"],cx=kd["cx"],cy=kd["cy"])
    mg,_=raycast_mask_depth(crop_mesh(G,lo,hi),gt[i],kc,W,H); mr,_=raycast_mask_depth(rec,gt[i],kc,W,H); ious.append(iou(mg,mr))
    Tt=torch.tensor(np.array(ch[i]["T_board_cam"]) if ch[i]["ok"] else gt[i],dtype=torch.float32,device=dev)[None]
    with torch.no_grad():
        rc,ra,*_=render([0],Tt); img=(rc[0,...,:3].clamp(0,1)*255).cpu().numpy()
        # silueta del splat del objeto: solo gaussianas dentro del ROI
        keep=((params["means"]>obj[0])&(params["means"]<obj[1])).all(-1)
        sv=rasterization_2dgs(means=params["means"][keep],quats=params["quats"][keep],scales=torch.exp(params["scales"][keep]),opacities=torch.sigmoid(params["opacities"][keep]),
            colors=torch.ones(1,int(keep.sum()),3,device=dev),viewmats=torch.linalg.inv(torch.tensor(gt[i],dtype=torch.float32,device=dev))[None],Ks=Kt[None],width=W,height=H,render_mode="RGB")[1][0,...,0].cpu().numpy()>0.5
    ious_s.append(iou(mg,sv))
    ref=cv2.cvtColor(cv2.resize(cv2.imread(f"{D}/color/{i:04d}.png"),(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    psn.append(psnr(img,ref,mg))
res["iou_silueta_test_malla"]={"mediana":round(float(np.median(ious)),4),"min":round(float(np.min(ious)),4),"n":len(ious)}
res["iou_silueta_test_splat"]={"mediana":round(float(np.median(ious_s)),4),"min":round(float(np.min(ious_s)),4)}
res["psnr_test_splat_en_silueta_dB"]={"mediana":round(float(np.median(psn)),2),"min":round(float(np.min(psn)),2)}
res["vram_pico_GiB_torch_final"]=round(torch.cuda.max_memory_allocated()/2**30,2)
json.dump(res,open(f"{OUT}/metricas.json","w"),indent=1); print("RES",json.dumps({k:v for k,v in res.items() if k!="log"},ensure_ascii=False),flush=True)
