"""Degrada la captura sintetica como una D435i real.
Color: desenfoque de movimiento aleatorio (0-4 px), ruido gaussiano sigma 2 DN, JPEG calidad 92 (como la grabacion).
Profundidad (1280x720 alineada): sigma(z) = 0.3 mm * (z / 0.28)^2 (ruido axial), cuantizacion 0.1 mm (depth units 1e-4),
huecos: (a) bordes de discontinuidad (|grad z| > 4 mm/px, dilatado 2 px) con prob. 0.7, (b) estructuras finas (lo que sobresale >3 mm
de la mediana local 31 px y desaparece con una apertura de 3 px), (c) 1 % de pixeles al azar en manchas de 3x3,
(d) sin dato fuera de 0.16-3.0 m. Salida: color/*.jpg, depth/*.png (uint16, unidades de 0.1 mm, 0 = hueco)."""
import sys, os, glob, numpy as np, cv2
D=sys.argv[1]; rng=np.random.default_rng(11)
os.makedirs(f"{D}/color_d435i",exist_ok=True); os.makedirs(f"{D}/depth_d435i",exist_ok=True)
for f in sorted(glob.glob(f"{D}/color/*.png")):
    n=os.path.basename(f)[:-4]; im=cv2.imread(f).astype(np.float32)
    L=int(rng.integers(0,5))
    if L>1:
        k=np.zeros((L*2+1,L*2+1),np.float32); a=rng.uniform(0,np.pi); c=L
        for t in np.linspace(-L,L,4*L+1): k[int(round(c+t*np.sin(a))),int(round(c+t*np.cos(a)))]=1
        im=cv2.filter2D(im,-1,k/k.sum())
    im=np.clip(im+rng.normal(0,2,im.shape),0,255).astype(np.uint8)
    cv2.imwrite(f"{D}/color_d435i/{n}.jpg",im,[cv2.IMWRITE_JPEG_QUALITY,92])
    z=np.load(f"{D}/depth_gt/{n}.npy").astype(np.float64); z[~np.isfinite(z)]=0
    valid=(z>0.16)&(z<3.0)
    zn=z+rng.normal(0,1,z.shape)*0.0003*(z/0.28)**2
    gy,gx=np.gradient(z); edge=(np.hypot(gx,gy)>0.004)
    edge=cv2.dilate(edge.astype(np.uint8),np.ones((5,5),np.uint8))>0
    holes=edge&(rng.random(z.shape)<0.7)
    small=cv2.resize(z.astype(np.float32),(z.shape[1]//6,z.shape[0]//6),interpolation=cv2.INTER_NEAREST); bg=cv2.resize(cv2.medianBlur(cv2.medianBlur(small,5),5),(z.shape[1],z.shape[0]),interpolation=cv2.INTER_LINEAR).astype(np.float64); fg=valid&(z<bg-0.003)   # lo que sobresale >3 mm del entorno
    thin=fg&~(cv2.morphologyEx(fg.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0)
    spk=cv2.dilate((rng.random(z.shape)<0.01/9).astype(np.uint8),np.ones((3,3),np.uint8))>0
    out=np.where(valid&~holes&~thin&~spk,np.round(zn*1e4),0).astype(np.uint16)
    cv2.imwrite(f"{D}/depth_d435i/{n}.png",out)
print("ok",len(glob.glob(f"{D}/depth_d435i/*.png")))
