"""Utilidades comunes de F5: carga de datos, recorte del objeto y metricas contra la malla exacta."""
import json, glob, os, numpy as np, cv2, open3d as o3d
# ROI de la herramienta en el marco del tablero (OpenCV: Z entra al tablero; lo que sobresale tiene Z < 0)
def load(D, split_every=10):
    K=json.load(open(f"{D}/intrinsics.json")); gt={p["i"]:np.array(p["T_board_cam"]) for p in json.load(open(f"{D}/poses_gt.json"))}
    ch={p["i"]:p for p in json.load(open(f"{D}/poses_charuco.json"))}
    ids=sorted(gt); test=[i for i in ids if i%split_every==5]; train=[i for i in ids if i not in test and ch[i]["ok"]]
    return K,gt,ch,train,test
def Kmat(k): return np.array([[k["fx"],0,k["cx"]],[0,k["fy"],k["cy"]],[0,0,1.0]])
def gt_mesh(D):
    m=o3d.io.read_triangle_mesh(f"{D}/gt_mesh.ply"); m.compute_vertex_normals(); return m
def roi_from_gt(m, margin=0.02):
    v=np.asarray(m.vertices); lo=v.min(0)-margin; hi=v.max(0)+margin; lo[2]=v.min(0)[2]-margin; hi[2]=-0.0012   # quita el tablero (Z>-1.2 mm)
    return lo,hi
def crop_mesh(m, lo, hi):
    bb=o3d.geometry.AxisAlignedBoundingBox(lo,hi); c=m.crop(bb)
    # quedarse con la componente conexa mas grande y las de >1 % de area (quita islas sueltas del tablero)
    if len(c.triangles)==0: return c
    tri,cnt,area=c.cluster_connected_triangles(); tri=np.asarray(tri); area=np.asarray(area)
    keep=area>=0.01*area.max(); c.remove_triangles_by_mask(~keep[tri]); c.remove_unreferenced_vertices(); return c
def surface_metrics(rec, gt, lo, hi, n=300000):
    gtc=crop_mesh(gt,lo,hi)
    def dist(src,dst):
        pts=np.asarray(src.sample_points_uniformly(n).points,np.float32)
        sc=o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(dst))
        return sc.compute_distance(o3d.core.Tensor(pts)).numpy()
    a=dist(rec,gtc)*1000; c=dist(gtc,rec)*1000
    return {"precision_rec_a_gt_mm":{"mediana":round(float(np.median(a)),3),"p95":round(float(np.percentile(a,95)),3)},
            "completitud_gt_a_rec_mm":{"mediana":round(float(np.median(c)),3),"p95":round(float(np.percentile(c,95)),3)},
            "chamfer_sim_mediana_mm":round(float((np.median(a)+np.median(c))/2),3),
            "frac_gt_a_menos_de_1mm":round(float((c<1).mean()),4)}
def dims(m_pts, axes):
    p=m_pts@axes.T; lo=np.percentile(p,0.05,axis=0); hi=np.percentile(p,99.95,axis=0); return hi-lo
def cotas(rec, gt, lo, hi):
    gtc=crop_mesh(gt,lo,hi); G=np.asarray(gtc.sample_points_uniformly(300000).points); R=np.asarray(rec.sample_points_uniformly(300000).points)
    c=G[:,:2]-G[:,:2].mean(0); w,v=np.linalg.eigh(c.T@c); a1=np.r_[v[:,1],0]; a2=np.r_[v[:,0],0]; axes=np.stack([a1,a2,[0,0,1.0]])
    g=dims(G,axes)*1000; r=dims(R,axes)*1000
    return {n:{"exacta_mm":round(float(gv),2),"reconstruida_mm":round(float(rv),2),"error_mm":round(float(rv-gv),2)} for n,gv,rv in zip(("largo","ancho","espesor"),g,r)}
def raycast_mask_depth(mesh, T_board_cam, K, w, h):
    sc=o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    rays=o3d.t.geometry.RaycastingScene.create_rays_pinhole(intrinsic_matrix=o3d.core.Tensor(Kmat(K)),extrinsic_matrix=o3d.core.Tensor(np.linalg.inv(T_board_cam)),width_px=w,height_px=h)
    r=sc.cast_rays(rays); t=r["t_hit"].numpy(); return np.isfinite(t), r
def iou(a,b): return float((a&b).sum()/max((a|b).sum(),1))
def psnr(a,b,mask):
    d=(a.astype(np.float64)-b.astype(np.float64))[mask]; mse=(d**2).mean(); return float(10*np.log10(255**2/max(mse,1e-12)))
