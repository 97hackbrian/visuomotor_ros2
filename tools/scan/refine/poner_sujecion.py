"""Pone o corrige el punto de sujeción de una herramienta ya refinada, sin repetir el escaneo (por si los clics con G faltaron o quedaron mal).

    bash usd_python.sh poner_sujecion.py CARPETA --centro 0.014 0.0015 0.009 --cierre-deg 90 --ancho-m 0.063

``CARPETA`` es la salida de refine.py (``modelo.usda``, ``herramienta.usda``). Coordenadas en el marco de la herramienta (m); ``--cierre-deg``: hacia dónde
cierran los dedos, alrededor de z (90 = a lo largo de y); las hojas quedan 90 grados más allá, y el robot las deja siempre adelante. ``--eje``: si la parte que se toma está parada, para que la garra llegue perpendicular a ella. Sin ``--centro`` solo muestra el punto actual. Comprueba la medida contra la malla: qué ancho hay ahí.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom

APERTURA_M = 0.0890                                                        # gripper AG1011 abierto; con 5 mm de holgura, los 84 mm de scan_capture.py
DEDO_M = 0.020                                                             # ancho de la yema

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("carpeta", type=Path)
ap.add_argument("--centro", type=float, nargs=3)
ap.add_argument("--cierre-deg", type=float, default=90.0)
ap.add_argument("--eje", type=float, nargs=3, help="eje de la parte que se toma, si está parada (tubo del mango del rociador): la garra llega perpendicular a él y no desde arriba")
ap.add_argument("--mira", type=float, nargs=3, help="hacia dónde tiene que mirar la cámara al cerrar (hacia adentro de la boca del recolector): la garra llega en esa dirección")
ap.add_argument("--masa-g", type=float, help="corrige la masa del cuerpo rígido")
ap.add_argument("--ancho-m", type=float, help="sin darlo, el medido en la malla")
a = ap.parse_args()

if a.masa_g:
    from pxr import UsdPhysics
    body = Usd.Stage.Open(str(a.carpeta / "herramienta.usda"))
    m = UsdPhysics.MassAPI(body.GetDefaultPrim())
    print(f"masa: de {1000 * m.GetMassAttr().Get():.0f} a {a.masa_g:.0f} g")
    m.GetMassAttr().Set(a.masa_g / 1000)
    body.GetRootLayer().Save()
    f = a.carpeta / "refinado.json"
    if f.exists():
        r = json.loads(f.read_text())
        r["fisica"]["masa_kg"] = a.masa_g / 1000
        f.write_text(json.dumps(r, indent=1, ensure_ascii=False))
st = Usd.Stage.Open(str(a.carpeta / "modelo.usda"))
root = st.GetDefaultPrim().GetPath()
path = f"{root}/punto_de_sujecion"
if a.centro is None:
    p = st.GetPrimAtPath(path)
    print(UsdGeom.Xformable(p).GetLocalTransformation() if p else "sin punto de sujeción", dict(p.GetCustomData()) if p else "")
    raise SystemExit
c, h = np.array(a.centro), math.radians(a.cierre_deg)
V = np.array(UsdGeom.Mesh(st.GetPrimAtPath(f"{root}/visual")).GetPointsAttr().Get(), float) - c
x, y = V[:, :2] @ [math.cos(h), math.sin(h)], V[:, :2] @ [-math.sin(h), math.cos(h)]
near = x[(np.abs(y) < DEDO_M / 2) & (np.abs(V[:, 2]) < 0.010) & (np.abs(x) < APERTURA_M / 2)]
assert len(near), "no hay herramienta en ese punto"
measured, shift = float(near.max() - near.min()), float(near.max() + near.min()) / 2
width = a.ancho_m or measured
print(f"ancho en la malla: {1000 * measured:.1f} mm; el centro está corrido {1000 * shift:+.1f} mm en la dirección de cierre")
if width > APERTURA_M - 0.005:
    print(f"AVISO: {1000 * width:.0f} mm no entra con holgura en el gripper ({1000 * APERTURA_M:.0f} mm)")
if st.GetPrimAtPath(path):
    st.RemovePrim(path)
g = UsdGeom.Xform.Define(st, path)
g.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
q = (math.cos(h / 2), 0.0, 0.0, math.sin(h / 2))
if a.eje:                                                                  # x = cierre, y = eje de la parte (hacia arriba), z = hacia donde se retira la garra
    y_ = np.array(a.eje) / np.linalg.norm(a.eje) * math.copysign(1, a.eje[2])
    x_ = np.array([math.cos(h), math.sin(h), 0.0])
    x_ = x_ - (x_ @ y_) * y_
    x_ /= np.linalg.norm(x_)
    m = Gf.Matrix3d(*x_.tolist(), *y_.tolist(), *np.cross(x_, y_).tolist())                              # Gf guarda los ejes por filas
    r_ = m.ExtractRotation().GetQuat()
    q = (r_.GetReal(), *r_.GetImaginary())
if a.mira:                                                                 # z, contra esa dirección; y sigue siendo el eje de la parte
    z_ = -np.array(a.mira) / np.linalg.norm(a.mira)
    y_ = np.array([-math.sin(h), math.cos(h), 0.0])
    y_ = y_ - (y_ @ z_) * z_
    y_ /= np.linalg.norm(y_)
    r_ = Gf.Matrix3d(*np.cross(y_, z_).tolist(), *y_.tolist(), *z_.tolist()).ExtractRotation().GetQuat()
    q = (r_.GetReal(), *r_.GetImaginary())
    g.GetPrim().SetCustomDataByKey("alinear", True)
g.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
g.GetPrim().SetCustomDataByKey("ancho_m", float(width))
g.GetPrim().SetCustomDataByKey("ejes", "x = cierre de los dedos, y = eje de la parte que se toma, z = hacia donde se retira la garra")
st.GetRootLayer().Save()
f = a.carpeta / "refinado.json"
if f.exists():
    rep = json.loads(f.read_text())
    rep["punto_de_sujecion"] = {"centro": c.tolist(), "quat_wxyz": list(q), "ancho_m": width, "pasada": "puesto a mano (poner_sujecion.py)", "supera_apertura": width > APERTURA_M,
                                **({"mira": (-z_).tolist()} if a.mira else {})}
    f.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
print("puesto en", a.carpeta, "| falta rehacer la forma de choque alrededor del punto nuevo: colision.py")
