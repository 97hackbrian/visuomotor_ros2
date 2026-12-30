"""Metodo A (linea base clasica): fusion TSDF (Open3D) de la profundidad ruidosa con las poses del ChArUco."""
import sys, json, time, numpy as np, cv2, open3d as o3d
sys.path.insert(0,"/work/scripts"); from common import *
D=sys.argv[1]; OUT=sys.argv[2]; vox=float(sys.argv[3]) if len(sys.argv)>3 else 0.0006
step_mm=float(sys.argv[4]) if len(sys.argv)>4 else 0.0     # paso de la profundidad (realsense-ros: 1 mm); 0 = tal cual (0,1 mm)
os.makedirs(OUT,exist_ok=True); t0=time.time()
K,gt,ch,train,test=load(D); kd=K["depth"]; G=gt_mesh(D); lo,hi=roi_from_gt(G)
vol=o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=vox,sdf_trunc=4*vox,color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
intr=o3d.camera.PinholeCameraIntrinsic(kd["w"],kd["h"],kd["fx"],kd["fy"],kd["cx"],kd["cy"])
for i in train:
    col=cv2.cvtColor(cv2.resize(cv2.imread(f"{D}/color_d435i/{i:04d}.jpg"),(kd["w"],kd["h"]),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    dep=cv2.imread(f"{D}/depth_d435i/{i:04d}.png",cv2.IMREAD_UNCHANGED)
    if step_mm>0: dep=(np.round(dep/(10*step_mm))*(10*step_mm)).astype(np.uint16)
    rgbd=o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(col),o3d.geometry.Image(dep),depth_scale=1e4,depth_trunc=0.6,convert_rgb_to_intensity=False)
    T=np.array(ch[i]["T_board_cam"]); vol.integrate(rgbd,intr,np.linalg.inv(T))
m=vol.extract_triangle_mesh(); m.compute_vertex_normals()
o3d.io.write_triangle_mesh(f"{OUT}/escena_tsdf.ply",m)
rec=crop_mesh(m,lo,hi); o3d.io.write_triangle_mesh(f"{OUT}/objeto_tsdf.ply",rec)
tmin=(time.time()-t0)/60
res={"metodo":"A: TSDF Open3D, poses ChArUco","voxel_mm":vox*1000,"paso_profundidad_mm":step_mm or 0.1,"tomas_usadas":len(train),"minutos":round(tmin,2),
     "superficie":surface_metrics(rec,G,lo,hi),"cotas":cotas(rec,G,lo,hi)}
ious=[];psn=[]
for i in test:
    kc=K["color"]; w,h=kc["w"]//2,kc["h"]//2; kk=dict(fx=kc["fx"]/2,fy=kc["fy"]/2,cx=(kc["cx"]+0.5)/2-0.5,cy=(kc["cy"]+0.5)/2-0.5)
    mg,_=raycast_mask_depth(crop_mesh(G,lo,hi),gt[i],kk,w,h); mr,r=raycast_mask_depth(rec,gt[i],kk,w,h); ious.append(iou(mg,mr))
    # PSNR de la malla con color de vertices (pose del tablero, como en uso real) dentro de la silueta exacta
    _,r2=raycast_mask_depth(rec,np.array(ch[i]["T_board_cam"]) if ch[i]["ok"] else gt[i],kk,w,h)
    tid=r2["primitive_ids"].numpy(); uv=r2["primitive_uvs"].numpy(); ok=tid!=o3d.t.geometry.RaycastingScene.INVALID_ID
    F=np.asarray(rec.triangles); C=np.asarray(rec.vertex_colors)*255; img=np.zeros((h,w,3))
    t=tid[ok]; a=uv[ok]; img[ok]=C[F[t,0]]*(1-a[:,0:1]-a[:,1:2])+C[F[t,1]]*a[:,0:1]+C[F[t,2]]*a[:,1:2]
    ref=cv2.cvtColor(cv2.resize(cv2.imread(f"{D}/color/{i:04d}.png"),(w,h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    psn.append(psnr(img,ref,mg))
res["iou_silueta_test"]={"mediana":round(float(np.median(ious)),4),"min":round(float(np.min(ious)),4),"n":len(ious)}
res["psnr_test_en_silueta_dB"]={"mediana":round(float(np.median(psn)),2),"min":round(float(np.min(psn)),2)}
json.dump(res,open(f"{OUT}/metricas.json","w"),indent=1); print(json.dumps(res,ensure_ascii=False))
