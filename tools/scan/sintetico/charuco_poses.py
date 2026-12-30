"""Poses de la camara con el ChArUco (como en la captura real): detectCharucoBoard + solvePnP. Compara con poses_gt.json."""
import sys, json, glob, numpy as np, cv2
D=sys.argv[1]; K=json.load(open(f"{D}/intrinsics.json"))["color"]
Km=np.array([[K["fx"],0,K["cx"]],[0,K["fy"],K["cy"]],[0,0,1]]); dist=np.zeros(5)
board=cv2.aruco.CharucoBoard((9,7),0.036,0.027,cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
det=cv2.aruco.CharucoDetector(board)
gt={p["i"]:np.array(p["T_board_cam"]) for p in json.load(open(f"{D}/poses_gt.json"))}
out=[]; et=[]; er=[]
for f in sorted(glob.glob(f"{D}/color/*.png")):
    i=int(f[-8:-4]); im=cv2.imread(f,cv2.IMREAD_GRAYSCALE)
    cc,ci,_,_=det.detectBoard(im)
    if ci is None or len(ci)<8: out.append({"i":i,"ok":False,"n":0 if ci is None else int(len(ci))}); continue
    obj=board.getChessboardCorners()[ci.flatten()]
    ok,rv,tv=cv2.solvePnP(obj,cc,Km,dist,flags=cv2.SOLVEPNP_ITERATIVE)
    R,_=cv2.Rodrigues(rv); Tcb=np.eye(4); Tcb[:3,:3]=R; Tcb[:3,3]=tv.ravel(); Tbc=np.linalg.inv(Tcb)
    g=gt[i]; dt=np.linalg.norm(Tbc[:3,3]-g[:3,3])*1000; dR=np.degrees(np.arccos(np.clip((np.trace(Tbc[:3,:3].T@g[:3,:3])-1)/2,-1,1)))
    et.append(dt); er.append(dR); out.append({"i":i,"ok":True,"n":int(len(ci)),"T_board_cam":Tbc.tolist(),"err_t_mm":round(dt,3),"err_r_deg":round(dR,4)})
json.dump(out,open(f"{D}/poses_charuco.json","w"))
et=np.array(et); er=np.array(er)
print(json.dumps({"tomas":len(out),"con_pose":int(len(et)),"err_t_mm_mediana":round(float(np.median(et)),3),"err_t_mm_p95":round(float(np.percentile(et,95)),3),"err_r_deg_mediana":round(float(np.median(er)),4),"err_r_deg_p95":round(float(np.percentile(er,95)),4)}))
