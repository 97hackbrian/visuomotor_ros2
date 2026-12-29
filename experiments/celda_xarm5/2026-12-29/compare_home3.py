import cv2, numpy as np, yaml, sys
z=np.load('/tmp/ref_home3.npz'); T=z['T'].astype(float); K=z['K640'].astype(float)
m=yaml.safe_load(open('/ros/visuomotor_bringup/config/realsense/table_markers.yaml'))['table_markers']['corners_base_m']
def proj(P):
    R,t=T[:3,:3],T[:3,3]; p=(np.asarray(P,float)-t)@R; return np.c_[K[0,0]*p[:,0]/p[:,2]+K[0,2],K[1,1]*p[:,1]/p[:,2]+K[1,2]]
d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
try: P=cv2.aruco.DetectorParameters(); D=cv2.aruco.ArucoDetector(d,P); det=lambda g: D.detectMarkers(g)
except AttributeError: P=cv2.aruco.DetectorParameters_create(); det=lambda g: cv2.aruco.detectMarkers(g,d,parameters=P)
def corners(f):
    g=cv2.imread(f,0); g=cv2.resize(g,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC); c,i,_=det(g); return {int(k):(v.reshape(4,2)+0.5)/2-0.5 for k,v in zip(i.ravel() if i is not None else [],c)}
real,sim=corners('/tmp/ref_home3.png'),corners(sys.argv[1]); print('detectados real',sorted(real),'sim',sorted(sim))
for k in (12,14):
    c=np.array(m[k]); flat=c.copy(); flat[:,2]=0.020
    e=proj(flat); r=real.get(k); s=sim.get(k)
    print(k,'esperado (proyección)',e.mean(0).round(1),'| sim',None if s is None else s.mean(0).round(1),'dif',None if s is None else (s-e).mean(0).round(2),'| real',None if r is None else r.mean(0).round(1),'dif sim-real',None if r is None or s is None else (s-r).mean(0).round(1), '| orden de esquinas igual', None if r is None or s is None else bool(np.linalg.norm(s-r,axis=1).max()<25))
a,b=cv2.imread('/tmp/ref_home3.png'),cv2.imread(sys.argv[1])
for n,(x0,x1,y0,y1) in {'mantel centro':(260,360,90,160),'mantel cerca':(250,350,320,370),'amarillo':(160,215,425,455),'caja negra':(280,370,430,450),'papel del ArUco':(192,196,180,200)}.items(): print(f'{n:16s} real RGB',a[y0:y1,x0:x1].reshape(-1,3).mean(0)[::-1].round().astype(int),'sim',b[y0:y1,x0:x1].reshape(-1,3).mean(0)[::-1].round().astype(int))
