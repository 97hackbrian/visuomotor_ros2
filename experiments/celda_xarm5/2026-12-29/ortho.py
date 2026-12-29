# Vista cenital (ortofoto) y alturas de la celda real en link_base, desde las demos de Free-Drive (pose de los encoders).
import zarr, numpy as np, cv2, json
z=zarr.open('/ros/datasets/demonstrations_real_v8v9fd_xarm5_2026-12-06b.zarr','r')
eps=[k for k in sorted(z.group_keys(),key=lambda k:int(k.split('_')[1])) if z[k].attrs.get('source')=='fd']
no=[k for k in eps if not z[k].attrs.get('support_raised')]; si=[k for k in eps if z[k].attrs.get('support_raised')]
print('fd',len(eps),'mesa baja',len(no),'elevada',len(si))
def cloud(keys,step,first=None,zmin=-0.7,zmax=0.6):
    P,C=[],[]
    for k in keys:
        g=z[k]; K=np.array(g.attrs['camera_K_256'],float).reshape(3,3); n=g['image'].shape[0]
        idx=range(0,min(n,first or n),step)
        for i in idx:
            d=g['depth'][i].astype(float)*0.001*0.986; im=g['image'][i]; T=g['cam_pose_base'][i].astype(float)
            v,u=np.mgrid[0:256,0:256]; m=(d>0.2)&(d<2.0)
            # bordes de profundidad (pixeles mezclados) fuera
            gx=np.abs(cv2.Sobel(d,cv2.CV_64F,1,0,ksize=3)); gy=np.abs(cv2.Sobel(d,cv2.CV_64F,0,1,ksize=3)); m&=(gx+gy)<0.15
            x=(u-K[0,2])/K[0,0]*d; y=(v-K[1,2])/K[1,1]*d
            p=np.stack([x,y,d],-1)[m]; p=p@T[:3,:3].T+T[:3,3]; c=im[m]
            q=(p[:,2]>zmin)&(p[:,2]<zmax); P.append(p[q]); C.append(c[q])
    return np.concatenate(P),np.concatenate(C)
def ortho(P,C,name,x0=-0.2,x1=1.4,y0=-0.8,y1=0.8,res=0.0025,zlo=-0.6,zhi=0.5):
    H=int((x1-x0)/res); W=int((y1-y0)/res)
    r=((x1-P[:,0])/res).astype(int); c=((y1-P[:,1])/res).astype(int); ok=(r>=0)&(r<H)&(c>=0)&(c<W); r,c,q,col=r[ok],c[ok],P[ok,2],C[ok]
    s=np.zeros((H,W,3)); n=np.zeros((H,W)); hz=np.zeros((H,W)); np.add.at(s,(r,c),col); np.add.at(n,(r,c),1); np.add.at(hz,(r,c),q)
    im=(s/np.maximum(n,1)[...,None]).astype(np.uint8); hz=np.where(n>0,hz/np.maximum(n,1),np.nan)
    np.save(f'/tmp/{name}_z.npy',hz); np.save(f'/tmp/{name}_rgb.npy',im)
    big=im[:,:,::-1].copy()
    for xm in np.arange(np.ceil(x0*10)/10,x1,0.1):
        rr=int((x1-xm)/res); cv2.line(big,(0,rr),(W-1,rr),(0,200,0) if abs(xm%0.5)>1e-6 else (0,0,255),1); cv2.putText(big,f'x={xm:.1f}',(2,rr-2),0,0.4,(255,0,255),1)
    for ym in np.arange(np.ceil(y0*10)/10,y1,0.1):
        cc=int((y1-ym)/res); cv2.line(big,(cc,0),(cc,H-1),(0,200,0),1); cv2.putText(big,f'{ym:.1f}',(cc+1,H-4),0,0.4,(255,0,255),1)
    cv2.imwrite(f'/tmp/{name}.png',big); return hz,im
P,C=cloud(no,6); print('puntos',len(P))
hz,im=ortho(P,C,'ortho_low')
hist,ed=np.histogram(P[:,2],bins=np.arange(-0.6,0.3,0.005)); o=np.argsort(hist)[::-1][:12]; print('alturas mas frecuentes z(m):',[(round(ed[i],3),int(hist[i])) for i in sorted(o)])
hsv=cv2.cvtColor(C.reshape(-1,1,3),cv2.COLOR_RGB2HSV).reshape(-1,3); y=(hsv[:,0]>18)&(hsv[:,0]<35)&(hsv[:,1]>120)&(hsv[:,2]>90)&(P[:,0]<0.45)
print('amarillo n',y.sum(),'x p2/50/98',np.percentile(P[y,0],[2,50,98]).round(3),'y',np.percentile(P[y,1],[2,50,98]).round(3),'z',np.percentile(P[y,2],[2,50,98]).round(3))
