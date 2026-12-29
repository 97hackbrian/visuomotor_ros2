"""CAD de SolidWorks (SLDPRT, SLDASM) a USD con el convertidor HOOPS de Isaac Sim 6.0, sin ventana.

Uso (en el contenedor de Isaac):  cd /isaac-sim && ./python.sh cad2usd.py CARPETA_SALIDA pieza1.SLDPRT ensamble.SLDASM ...
Imprime una línea "CADRES {json}" por archivo. El USD sale en milímetros (metersPerUnit 0.001) y con Y hacia arriba.
"""
import sys, os, json, time
from isaacsim import SimulationApp
app=SimulationApp({"headless":True})
import omni.kit.app, asyncio
em=omni.kit.app.get_app().get_extension_manager(); em.set_extension_enabled_immediate("omni.kit.converter.hoops_core",True)
for _ in range(10): app.update()
from omni.kit.converter.hoops_core import HoopsConverterHelper
out=sys.argv[1]; os.makedirs(out,exist_ok=True)
async def one(f,dst):
    h=HoopsConverterHelper(); r=h.create_import_task(f,dst,{})
    return await r if asyncio.iscoroutine(r) or isinstance(r,asyncio.Future) or hasattr(r,'__await__') else r
for f in sys.argv[2:]:
    dst=os.path.join(out,os.path.splitext(os.path.basename(f))[0].replace(' ','_').replace('(','').replace(')','')+'.usd'); t=time.time()
    task=asyncio.ensure_future(one(f,dst))
    while not task.done(): app.update(); time.sleep(0.01)
    try: res=task.result()
    except Exception as e: res=repr(e)
    print("CADRES",json.dumps({"in":f,"out":dst,"ok":os.path.exists(dst),"s":round(time.time()-t,1),"res":str(res)[:300]}),flush=True)
app.close()
