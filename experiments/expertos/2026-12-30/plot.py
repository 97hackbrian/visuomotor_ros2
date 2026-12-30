import json, sys, numpy as np, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
src=open('/ros/experiments/expertos/2026-12-30/compare_experts.py').read().split('def pid(i)')[0]; exec(src)
z=np.load('/tmp/expertos.npz'); R=json.load(open('/ros/experiments/expertos/2026-12-30/resultados.json'))['resultados']
E=[('P','PID actual','#8a8f98'),('M','Mínima sacudida','#d9a02e'),('S','Optimizada con visibilidad','#7b5ea7'),('F','Campo autónomo con visibilidad','#2a78d6')]
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlelocation':'left'}); f,ax=plt.subplots(2,3,figsize=(16.5,9.2))
a=ax[0,0]
for k,n,c in E:
    q=z[k+'1']; s=np.linalg.norm(q[:,:2]-z['g'][1,:2],axis=1); a.plot(100*s,100*q[:,2],color=c,lw=2.4,label=n)
a.invert_xaxis(); a.set_xlabel('distancia horizontal al punto de sujeción (cm)'); a.set_ylabel('altura de la brida (cm)'); a.set_title('Camino hasta la herramienta')
a=ax[0,1]
for k,n,c in E:
    for i in range(6):
        q=torch.tensor(z[k+str(i)]); u,v,d,_=view(q,torch.tensor(z['g'][i]).expand(len(q),3)); a.plot(u,v,color=c,lw=1.6,alpha=.85)
a.add_patch(plt.Rectangle((0,0),640,480,fill=False,lw=2,color='k')); a.set_xlim(-60,700); a.set_ylim(780,-60); a.text(8,-14,'imagen de la cámara',fontsize=10); a.set_title('Dónde ve la cámara el punto de sujeción'); a.set_xlabel('columna (px)'); a.set_ylabel('fila (px)')
def bar(a,key,t,yl,fmt,log=False,idx=1):
    v=[R[n][key] if not isinstance(R[n][key],list) else R[n][key][idx] for _,n,_ in E]; b=a.bar(range(4),v,color=[c for *_,c in E],width=.62); a.bar_label(b,[fmt%x for x in v],padding=3); a.set_xticks([]); a.set_title(t); a.set_ylabel(yl); 
    if log: a.set_yscale('log'); a.set_ylim(min(v)*.5,max(v)*2.2)
    else: a.set_ylim(0,max(v)*1.18)
bar(ax[0,2],'visible_frac','Tiempo con el punto a la vista','fracción del recorrido','%.2f'); bar(ax[1,0],'sacudida_rms_m_s3','Sacudida (menos es más suave)','m/s³, escala logarítmica','%.2f',True); bar(ax[1,1],'duracion_s','Duración mediana','segundos','%.1f'); bar(ax[1,2],'accion_no_predecible','Acción no predecible desde la observación\n(menos es más fácil de imitar)','error relativo','%.2f')
f.legend(handles=[plt.Line2D([],[],color=c,lw=6) for *_,c in E],labels=[n for _,n,_ in E],loc='upper center',ncol=4,frameon=False,bbox_to_anchor=(.5,.955)); f.suptitle('Demostradores expertos: ensayo cinemático con 200 posiciones de herramienta (sin simulador)',fontsize=15,fontweight='bold'); f.tight_layout(rect=(0,0,1,.92)); f.savefig('/ros/experiments/expertos/2026-12-30/comparacion_expertos.png',dpi=120)
