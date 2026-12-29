import numpy as np
z=np.load('/tmp/ortho_low_z.npy'); im=np.load('/tmp/ortho_low_rgb.npy').astype(int); x1,y1,res=1.4,0.8,0.0025
X=lambda r: x1-(r+0.5)*res; Y=lambda c: y1-(c+0.5)*res
white=(im.min(2)>120)&((im.max(2)-im.min(2))<40)&(z>-0.02)&(z<0.09)
print('ancho de la mesa (y) por franja de x:')
W=[]
for x in np.arange(0.42,1.09,0.05):
    r=int((x1-x)/res); c=np.where(white[r-3:r+4].mean(0)>0.5)[0]
    if len(c): print(f'  x={x:.2f}  y_izq={Y(c[0]):+.3f}  y_der={Y(c[-1]):+.3f}  ancho={Y(c[0])-Y(c[-1]):.3f}'); W.append((Y(c[0]),Y(c[-1])))
W=np.array(W); print('mediana izq/der/ancho',np.median(W,0).round(3),round(float(np.median(W[:,0]-W[:,1])),3))
print('largo de la mesa (x) por franja de y:'); L=[]
for y in np.arange(-0.35,0.351,0.1):
    c=int((y1-y)/res); r=np.where(white[:,c-3:c+4].mean(1)>0.5)[0]
    if len(r): print(f'  y={y:+.2f}  x_lejos={X(r[0]):.3f}  x_cerca={X(r[-1]):.3f}  largo={X(r[0])-X(r[-1]):.3f}'); L.append((X(r[0]),X(r[-1])))
L=np.array(L); print('mediana lejos/cerca/largo',np.median(L,0).round(3),round(float(np.median(L[:,0]-L[:,1])),3))
rr,cc=np.where(white); A=np.c_[X(rr),Y(cc),np.ones(len(rr))]; b=z[rr,cc]; s,_,_,_=np.linalg.lstsq(A,b,rcond=None); print('plano de la mesa: pendiente x,y (grados)',np.degrees(np.arctan(s[:2])).round(2),'z en (0.6,0)=',round(float(s@[0.6,0,1]),4))
hsv_y=(im[:,:,0]>120)&(im[:,:,1]>90)&(im[:,:,2]<70)&(im[:,:,0]-im[:,:,2]>70); r,c=np.where(hsv_y); m=(X(r)<0.45)&(X(r)>0.2); print('amarillo x',X(r[m]).min().round(3),X(r[m]).max().round(3),'y',Y(c[m]).min().round(3),Y(c[m]).max().round(3),'z mediana',np.nanmedian(z[r[m],c[m]]).round(3))
dark=(im.max(2)<60)&(z>-0.2)&(z<0.03); r,c=np.where(dark); m=(X(r)<0.45); print('negro (frente) x',np.percentile(X(r[m]),[1,99]).round(3),'y',np.percentile(Y(c[m]),[1,99]).round(3),'z',np.nanpercentile(z[r[m],c[m]],[5,50,95]).round(3))
fl=(z<-0.3)&(z>-0.5); print('suelo z mediana/p10/p90',np.nanmedian(z[fl]).round(3),np.nanpercentile(z[fl],[10,90]).round(3))
for n,col in (('pared izq',(slice(None),slice(0,60))),('suelo der',(slice(None),slice(560,640)))): 
    q=fl[col]; print('color',n,np.median(im[col][q],0))
print('color mesa',np.median(im[white],0))
