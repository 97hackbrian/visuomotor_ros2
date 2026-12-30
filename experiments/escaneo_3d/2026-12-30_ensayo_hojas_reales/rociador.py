"""Rociador parado y acostado: en cuántas de las 78 paradas se ven el tablero (>= 4 marcadores enteros) y la pieza de unión, según dónde se pegue."""
import numpy as np, cv2
from pathlib import Path
E=Path(__file__).with_name('visibilidad.py')
s=open(E).read(); exec(s[:s.index('D = b.cv.getDictionary()')])
c=b.center; x,y=c[:2]
def fin(center, nrm, up):                                    # marcador de 30 mm: centro (x, y, altura), normal y "arriba" con z hacia arriba
    f=lambda v: np.array([v[0],v[1],-v[2]],float); n,u=f(nrm),f(up); r=np.cross(u,n); o=f(center); return np.array([o+.015*(a*r+b_*u) for a,b_ in ((-1,1),(1,1),(1,-1),(-1,-1))]), n
def run(name, boxes, fins, dist, aim):
    n=dict(tab=0,piece=0,both=0); tot=0
    for el,k,d in ((22,24,dist),(42,24,dist),(62,18,dist),(80,12,dist)):
        for j in range(k):
            a,e=2*np.pi*j/k,np.radians(el); tg=c+np.array([0,0,-aim]); eye=tg+d*np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),-np.sin(e)]); Tci=np.linalg.inv(look_at(eye,tg))
            def seen(P):
                q=P@Tci[:3,:3].T+Tci[:3,3]; uv=(q[:,:2]/q[:,2:3])*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]; return (q[:,2]>0)&(uv[:,0]>5)&(uv[:,0]<1915)&(uv[:,1]>5)&(uv[:,1]<1075)&~hit(eye,P,boxes)
            t=sum(seen(np.vstack([m,(m+m.mean(0))/2])).all() for m in M)>=4; p=False
            for P,nr in fins:
                v=eye-P.mean(0); v/=np.linalg.norm(v); p|=bool(v@nr>np.cos(np.radians(62)) and seen(np.vstack([P,P.mean(0)[None]])).all())
            tot+=1; n['tab']+=t; n['piece']+=p; n['both']+=t and p
    print(f"{name:66s} tablero {n['tab']:2d}/{tot}   tablero y pieza {n['both']:2d}/{tot}")
W=.12
paro=[box(x,y,0,W,W,.20),box(x,y,.20,.16,.07,.08),box(x+.10,y,.12,.04,.04,.14)]                       # pico hacia -x, mango hacia +x
aleta=lambda px,h: [fin((px,y,h),(0,1,0),(0,0,1)),fin((px,y,h),(0,-1,0),(0,0,1))]
for d in (.45,.52,.58): run(f'PARADO, aleta en el costado bajo el pico, a {100*d:.0f} cm', paro, aleta(x-W/2-.02,.14), d, .13)
run('PARADO, pieza plana pegada a la botella (sin sobresalir), 52 cm', paro, [fin((x,y-W/2-.003,.12),(0,-1,0),(0,0,1))], .52, .13)
aco=[box(x-.03,y,0,.20,W,W),box(x+.11,y,.025,.08,.16,.07),box(x+.03,y+.10,.04,.14,.04,.04)]            # eje a lo largo, pico hacia -y, mango hacia +y
for d in (.45,.52,.58): run(f'ACOSTADO sin taco, la misma aleta (queda horizontal), a {100*d:.0f} cm', aco, [fin((x+.03,y-W/2-.02,W/2),(0,0,1),(1,0,0))], d, .07)
