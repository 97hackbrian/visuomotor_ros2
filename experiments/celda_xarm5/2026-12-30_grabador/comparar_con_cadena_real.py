# ¿El grabador rápido mueve el brazo igual que la cadena real (driver + puente + ROS)? Mismas posiciones: distancia entre recorridos alineados en el tiempo.
import numpy as np, sys, json, glob
sys.path[:0]=['/ros/tools/sim/celda_xarm5']; import experts as E
ros,fast=sys.argv[1],sys.argv[2]; out=[]
for f in sorted(glob.glob(fast+'/episode_*.npz')):
    i=int(f.split('_')[-1][:5]); m=json.load(open(f[:-4]+'.json')); L=np.load(f'{ros}/{i:03d}_{m["experto"]}.npz')['L']; L=L[L[:,1]==0]; z=np.load(f)
    a_t,a=L[:,0]-L[0,0],L[:,7:10]*1000; b_t,b=z['robot_stamp']-z['robot_stamp'][0],z['robot_pose'][:,:3]
    a_t,k=np.unique(a_t,return_index=True); a=a[k]; best=None
    for s in np.arange(-.3,1.2,.01):                                 # desfase entre los dos arranques
        g=np.arange(0,a_t[-1],.05); d=np.linalg.norm(np.stack([np.interp(g,a_t,a[:,j])-np.interp(g+s,b_t,b[:,j]) for j in range(3)],1),axis=1)
        if best is None or np.median(d)<best[0]: best=(np.median(d),np.percentile(d,95),d.max(),s,d[-1])
    G=np.linalg.norm(L[-1,12:15]-z['grasp_pose_xyzquat'][len(z['grasp_pose_xyzquat'])//2,:3])*1000
    out.append(best); print(i,'distancia mm mediana/p95/máx',np.round(best[:3],2).tolist(),'final',round(best[4],2),'| desfase s',round(best[3],2),'| punto de sujeción difiere mm',round(G,2),'| duración ROS',round(a_t[-1],2),'rápido',m['aproximacion_s'])
o=np.array(out); print('RESUMEN n',len(o),'mediana',np.median(o[:,0]).round(2),'p95',np.median(o[:,1]).round(2),'peor',o[:,2].max().round(2),'mm')
