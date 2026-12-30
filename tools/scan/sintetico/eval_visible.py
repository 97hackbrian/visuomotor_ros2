"""Completitud solo sobre la parte VISIBLE de la malla exacta (la cara apoyada en el tablero no la ve ninguna toma).
Un punto de la malla exacta es visible si en alguna toma de entrenamiento coincide (<1 mm) con la profundidad exacta."""
import sys, json, numpy as np, open3d as o3d
sys.path.insert(0,"/work/scripts"); from common import *
D=sys.argv[1]; meshes=sys.argv[2:]
K,gt,ch,train,test=load(D); kd=K["depth"]; Km=Kmat(kd); G=gt_mesh(D); lo,hi=roi_from_gt(G); gtc=crop_mesh(G,lo,hi)
P=np.asarray(gtc.sample_points_uniformly(200000).points); vis=np.zeros(len(P),bool)
for i in train[::2]:
    Tcb=np.linalg.inv(gt[i]); pc=P@Tcb[:3,:3].T+Tcb[:3,3]; uv=pc@Km.T; z=pc[:,2]; u=np.round(uv[:,0]/z).astype(int); v=np.round(uv[:,1]/z).astype(int)
    ok=(z>0)&(u>=0)&(u<kd["w"])&(v>=0)&(v<kd["h"]); d=np.load(f"{D}/depth_gt/{i:04d}.npy")
    zz=np.full(len(P),np.inf); zz[ok]=d[v[ok],u[ok]]; vis|=ok&(np.abs(zz-z)<0.001)
print("fraccion visible de la malla exacta",round(vis.mean(),4))
out={"fraccion_visible":round(float(vis.mean()),4)}
for mp in meshes:
    R=o3d.io.read_triangle_mesh(mp); sc=o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(R))
    dd=sc.compute_distance(o3d.core.Tensor(P[vis].astype(np.float32))).numpy()*1000
    out[mp]={"completitud_visible_mm":{"mediana":round(float(np.median(dd)),3),"p95":round(float(np.percentile(dd,95)),3)},"frac_visible_a_menos_de_1mm":round(float((dd<1).mean()),4)}
print(json.dumps(out,ensure_ascii=False))
