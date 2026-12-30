# Desfase entre el sello de la imagen y la pose del brazo: el ArUco no se mueve, así que con el desfase correcto se reproyecta siempre en su lugar.
import numpy as np, cv2, glob, sys, math
cv2.setNumThreads(1)
sys.path.insert(0,'/ros/visuomotor_bringup'); from visuomotor_bringup.xarm5_interface import rpy_to_quat, quat_to_matrix
dic=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50); det=(lambda g:cv2.aruco.ArucoDetector(dic,cv2.aruco.DetectorParameters()).detectMarkers(g)) if hasattr(cv2.aruco,'ArucoDetector') else (lambda g:cv2.aruco.detectMarkers(g,dic))
A=math.radians(18); CAM=np.array([.1106,0,-.0167]); FX,FY,CX,CY=606.76,606.48,321.99,254.72
C=np.array([[0,1,0],[-math.cos(A),0,-math.sin(A)],[-math.sin(A),0,math.cos(A)]])      # brida -> cámara óptica (x derecha, y abajo, z adelante)
def uno(f):
    z=np.load(f); o,b,t=z['color_jpeg_offset'],z['color_jpeg'],z['image_stamp']; r,p=z['robot_stamp'],z['robot_pose'].copy(); p[:,3:]=np.unwrap(p[:,3:],axis=0); U=[];T=[]
    for i in range(len(t)):
        c,ids,_=det(cv2.imdecode(b[o[i]:o[i+1]],0))
        if ids is not None and 12 in ids.ravel(): U.append(c[ids.ravel().tolist().index(12)].reshape(4,2).mean(0)); T.append(t[i])
    if len(U)<25: return f"{f[-9:-4]} ArUco visible en {len(U)} imágenes: no alcanza"
    U,T=np.array(U),np.array(T); res=[]
    for dt in np.arange(-.10,.151,.005):
        q=np.stack([np.interp(T+dt,r,p[:,j]) for j in range(6)],1); M=np.stack([C@quat_to_matrix(rpy_to_quat(*v[3:])).T for v in q]); d=-np.einsum('nij,nj->ni',M,q[:,:3]/1000)-C@CAM      # punto en cámara = M P + d
        a,c=(U[:,0]-CX)/FX,(U[:,1]-CY)/FY; L=np.concatenate([a[:,None]*M[:,2]-M[:,0],c[:,None]*M[:,2]-M[:,1]]); y=-np.concatenate([a*d[:,2]-d[:,0],c*d[:,2]-d[:,1]]); P=np.linalg.lstsq(L,y,rcond=None)[0]
        k=M@P+d; e=np.c_[CX+FX*k[:,0]/k[:,2],CY+FY*k[:,1]/k[:,2]]-U; res.append((math.sqrt((e**2).sum(1).mean()),dt,P))
    m=min(res,key=lambda v:v[0]); z0=min(res,key=lambda v:abs(v[1])); return f"{f[-9:-4]} imágenes con ArUco {len(U)} | mejor desfase {m[1]*1000:+.0f} ms, error {m[0]:.2f} px | con 0 ms {z0[0]:.2f} px | ArUco en {m[2].round(4).tolist()}"
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(6) as pool:
        for l in pool.imap(uno,sorted(glob.glob(sys.argv[1]+'/episode_*.npz'))): print(l,flush=True)
