import sys,glob,json,numpy as np,cv2
sys.path.insert(0,"/work/scripts"); from common import *
D=sys.argv[1]; K,gt,ch,train,test=load(D); kd=K["depth"]; G=gt_mesh(D); lo,hi=roi_from_gt(G); gc=crop_mesh(G,lo,hi)
fr=[];err=[]
for i in sorted(gt)[::5]:
    m,_=raycast_mask_depth(gc,gt[i],kd,kd["w"],kd["h"]); d=cv2.imread(f"{D}/depth_d435i/{i:04d}.png",-1); g=np.load(f"{D}/depth_gt/{i:04d}.npy")
    if m.sum()<100: continue
    fr.append(float((d[m]==0).mean())); v=m&(d>0); err.append(np.sqrt(np.mean((d[v]/1e4-g[v])**2))*1000)
print(json.dumps({"huecos_sobre_herramienta_mediana":round(float(np.median(fr)),3),"p90":round(float(np.percentile(fr,90)),3),"rms_error_mm_mediana":round(float(np.median(err)),3),"n":len(fr)}))
