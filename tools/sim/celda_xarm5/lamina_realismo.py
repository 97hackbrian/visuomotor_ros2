#!/usr/bin/env python3
"""Cada herramienta en la celda vista desde donde el usuario tomó su foto real, con distintos ambientes, y sola: para juzgar a ojo el realismo. No guarda demostraciones.

    ./python.sh lamina_realismo.py MUNDO.usda POSES/ SALIDA/ [--solo sickle,sprayer]      # dentro de Isaac, sin ROS
``POSES/pose_<herramienta>.json``: ``T_herramienta_camara`` (OpenCV), la pose de la cámara de la foto en el marco del modelo. La herramienta se apoya en la mesa sobre la cara que
quedaba abajo en la foto, y se sostiene ahí en cada cuadro. Los ambientes son los de las demostraciones: la mesa real y, al aire libre, sol pleno, sombra de hojas, sol bajo y nublado. La exposición y los blancos se ajustan como en la cámara simulada (camera_node.py).
Escribe ``<herramienta>_<ambiente>.png``.

Con ``--en-poses 5`` no hacen falta las poses de las fotos: cada herramienta aparece en la zona de las demostraciones como la dejaría un sorteo (apoyada por la física en cada una de sus caras o
posiciones naturales, con otro giro), en un ambiente distinto cada vez, vista de costado. Escribe ``<herramienta>_pose<k>_<ambiente>.png``.
"""
import argparse
import json
import math
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("poses", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--solo", default="")
ap.add_argument("--ambientes", default="", help="solo estos: real_table,full_sun,leaf_shadow,low_sun,overcast,alone")
ap.add_argument("--en-poses", type=int, default=0, help="cuántas poses de cada herramienta, en la zona de las demostraciones")
ap.add_argument("--foto", type=float, nargs=3, default=[1792, 4000, 2773], help="ancho, alto y distancia focal de la foto, en píxeles")
ap.add_argument("--alto", type=int, default=1500)
ap.add_argument("--instancia", type=int, default=0)
ap.add_argument("--params", default=str(HERE / "grabacion_params.yaml"))
ap.add_argument("--puente", nargs="+", default=[str(HERE / "xarm5_real_params.yaml"), str(HERE / "xarm5_wrist_v2_params.yaml")])
a = ap.parse_args()
sys.path.insert(0, str(HERE))
from celda_sesion import abrir  # noqa: E402

c = abrir(a.world, a.params, a.puente, instancia=a.instancia)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402

G, stage = c.G, omni.usd.get_context().get_stage()
W, H = int(round(a.alto * a.foto[0] / a.foto[1] / 8)) * 8, a.alto
CENTRO = np.array([0.72, -0.02])                                              # lejos del brazo, que espera en HOME3
with Usd.EditContext(stage, stage.GetSessionLayer()):
    cam = UsdGeom.Camera.Define(stage, "/World/CamarasFotos/foto")
    cam.CreateFocalLengthAttr(10.0)
    cam.CreateHorizontalApertureAttr(10.0 * a.foto[0] / a.foto[2])
    cam.CreateVerticalApertureAttr(10.0 * a.foto[1] / a.foto[2])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
    for at in stage.GetPrimAtPath(c.ENV.c["camera"]).GetAttributes():           # la misma exposición que la cámara de la muñeca
        if at.GetName().startswith("exposure") and at.Get() is not None:
            cam.GetPrim().CreateAttribute(at.GetName(), at.GetTypeName()).Set(at.Get())
    pose_cam = UsdGeom.Xformable(cam).AddTransformOp()
expo = cam.GetPrim().GetAttribute("exposure:time")
an = rep.AnnotatorRegistry.get_annotator("rgb")
an.attach(rep.create.render_product(str(cam.GetPath()), (W, H)))


def quat(R):
    w = math.sqrt(max(1 + np.trace(R), 1e-12)) / 2
    if w > 0.05:
        return [w, (R[2, 1] - R[1, 2]) / 4 / w, (R[0, 2] - R[2, 0]) / 4 / w, (R[1, 0] - R[0, 1]) / 4 / w]
    val, vec = np.linalg.eigh(np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                                        [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                                        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3, UPLO="L")
    x, y, z, w = vec[:, -1]
    return [w, x, y, z]


def apoyo_de(V, mira):
    """Hacia dónde queda «arriba» en el marco de la herramienta: la cara de su envolvente que mejor le hace de base, con la cámara casi encima, y el centro adentro."""
    from scipy.spatial import ConvexHull
    h, com = ConvexHull(V[:: max(1, len(V) // 20000)]), V.mean(0)
    P, mejor = V[:: max(1, len(V) // 20000)], None
    for n in np.unique(h.equations[:, :3].round(3), axis=0):
        n = n / np.linalg.norm(n)
        if n @ mira < 0.90:                                                   # la cara de abajo mira para el mismo lado que la cámara
            continue
        toca = P[P @ n > (P @ n).max() - 0.0008]
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.8 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        q = np.c_[toca @ e1, toca @ np.cross(n, e1)]
        try:
            eq = ConvexHull(q).equations
        except Exception:  # noqa: BLE001 - se apoya en una línea
            continue
        adentro = -(eq[:, :2] @ [com @ e1, com @ np.cross(n, e1)] + eq[:, 2]).max()
        if adentro > 0 and (mejor is None or n @ mira + min(adentro, 0.02) > mejor[0]):
            mejor = (n @ mira + min(adentro, 0.02), -n)
    return mejor[1] if mejor else -mira / np.linalg.norm(mira)


def ajustar(x, meta):
    """Un paso de la exposición automática de camera_node.py; devuelve la luz media."""
    s = x[4::16, 4::16, :3].reshape(-1, 3).astype(np.float32) / 255.0
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    y = float((lin @ [0.2126, 0.7152, 0.0722]).mean())
    expo.Set(float(np.clip(expo.Get() * (meta / max(y, 1e-4)) ** 0.75, 1e-6, 5.0)))
    return lin, y


def blancos(x, fuerza):
    s = x[..., :3].astype(np.float32) / 255.0
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    m = lin[4::12, 4::12].reshape(-1, 3)
    y = m @ [0.2126, 0.7152, 0.0722]
    util = (y > 0.12) & (y < 0.92) & (m.max(1) - m.min(1) < 0.45 * m.max(1))
    if fuerza > 0 and util.sum() > 200:
        g = (m[util].mean(0)[1] / np.maximum(m[util].mean(0), 1e-4)) ** fuerza
        lin = lin * np.clip(g / g[1], 0.6, 1.7)
    return (255 * np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 1e-6, None) ** (1 / 2.4) - 0.055)).clip(0, 255).astype(np.uint8)


def en_poses(tool, ambientes):
    ruta, orden = next(p for p in c.ENV.c["tools"] if p.split("/")[-1] == tool), ("real_table", "full_sun", "overcast", "leaf_shadow", "low_sun")
    apoyos = c.info_herramienta(tool).get("rest_poses") or [None]
    V = np.concatenate([np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float) for p in Usd.PrimRange(stage.GetPrimAtPath(ruta)) if p.IsA(UsdGeom.Mesh) and p.GetName() == "visual"])
    medio, largo = (V.min(0) + V.max(0)) / 2, float(np.linalg.norm(np.ptp(V, axis=0)))
    for k in range(a.en_poses):
        amb = orden[k % len(orden)]
        giro = 35.0 + 137.0 * k
        pide = {**ambientes[amb], "tool": tool, "xy": [0.56, 0.05 * (-1) ** k], "yaw": (giro + 180) % 360 - 180}
        if apoyos[0]:
            pide["rest_pose"] = int(round(k * len(apoyos) / a.en_poses)) % len(apoyos)
        c.colocar_brazo(c.bridge.home)
        corrida = c.pedir_ambiente(pide)
        p, o = c.G["_pose"](c.ENV.bodies[ruta])                                # la herramienta donde la dejó la física
        centro = np.array(p + Gf.Rotation(o).TransformDir(Gf.Vec3d(*medio.tolist())))
        az, el = math.radians(-65.0 + 32.0 * k), math.radians((34.0, 48.0, 40.0, 56.0, 30.0)[k % 5])
        ojo = centro + 1.02 * largo / (2 * math.tan(math.atan(0.5 * a.foto[1] / a.foto[2]))) * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            pose_cam.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*ojo.tolist()), Gf.Vec3d(*centro.tolist()), Gf.Vec3d(0, 0, 1)).GetInverse())
        for j in range(66):
            c.cuadro()
            if 14 < j < 50 and j % 4 == 0:
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    ajustar(np.asarray(an.get_data()), c.CAM.objetivo0 * c.ENV.ep.target)
        im = blancos(np.asarray(an.get_data()), 1.0 if amb == "real_table" else c.ENV.p["camera"]["white_strength"])
        cv2.imwrite(str(a.out / f"{tool}_pose{k}_{amb}.png"), im[:, :, ::-1])
        print("LAMINA", tool, f"pose {k}", amb, "apoyo", pide.get("rest_pose"), f"quedó a {corrida:.1f} mm de su lugar", flush=True)


# Mesa real y cuatro luces de afuera, sin nada sobre los ArUco ni sobre la herramienta
SIN_NADA = {"aruco": ["uncovered", "uncovered"]}
AFUERA = {**SIN_NADA, "leaves_on_tool": "none", "wind": "light", "dust": "absent", "branch": "absent", "passerby": "absent"}

try:
    a.out.mkdir(parents=True, exist_ok=True)
    ambientes = {"real_table": {"seed": 700003, "scene": "real_table", "conditions": {"lighting": "normal", **SIN_NADA}},
                 **{k: {"seed": 700010 + i, "scene": "outdoor", "conditions": {"lighting": k, **AFUERA}} for i, k in enumerate(("full_sun", "leaf_shadow", "low_sun", "overcast"))}}
    for tool in [t for t in c.herramientas() if not a.solo or t in a.solo.split(",")]:
        if a.en_poses:
            en_poses(tool, ambientes)
            continue
        T = np.array(json.loads((a.poses / f"pose_{tool}.json").read_text())["T_herramienta_camara"])
        ruta = next(p for p in c.ENV.c["tools"] if p.split("/")[-1] == tool)
        V = np.concatenate([np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float) for p in Usd.PrimRange(stage.GetPrimAtPath(ruta)) if p.IsA(UsdGeom.Mesh) and p.GetName() == "visual"])
        z = apoyo_de(V, T[:3, 2])
        x = -T[:3, 1] - z * (-T[:3, 1] @ z)                                     # lo de arriba de la foto queda hacia el fondo de la mesa (+x)
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z])                                    # herramienta -> mundo
        Q = V @ R.T
        c.CAM.grabar = None
        sube = [np.array([2 * (x * z_ - w * y), 2 * (y * z_ + w * x), 1 - 2 * (x * x + y * y)]) for w, x, y, z_ in (q["rest_quat"] for q in c.info_herramienta(tool).get("rest_poses") or [])]
        cara = {"rest_pose": int(np.argmax([u @ z for u in sube]))} if sube else {}                          # la cara de la foto: la correa de la tijera tiene una forma para cada una
        for amb, q in [x for x in [*ambientes.items(), ("alone", None)] if not a.ambientes or x[0] in a.ambientes.split(",")]:
            pide = q or ambientes["real_table"]
            c.colocar_brazo(c.bridge.home)
            c.pedir_ambiente({**pide, "tool": tool, "xy": CENTRO.tolist(), "yaw": 180.0, **cara})
            with Usd.EditContext(stage, stage.GetSessionLayer()):               # como en la foto: sin hojas (y la herramienta no queda donde el sorteo la puso)
                G["_show"]("/World/Environment/loose", False)
            if not q:                                                         # sola: sin mesa ni robot, luz pareja
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    antes = []
                    for p in stage.Traverse():                                # todo lo que se ve o alumbra, menos la herramienta y el cielo
                        s_ = str(p.GetPath())
                        if (p.IsA(UsdGeom.Gprim) or p.HasAPI(UsdLux.LightAPI) or p.IsA(UsdGeom.PointInstancer)) and not s_.startswith((ruta, "/World/Luces/ambiente", "/World/CamarasFotos")):
                            v = UsdGeom.Imageable(p).GetVisibilityAttr()
                            antes.append((v, v.Get()))
                            v.Set(UsdGeom.Tokens.invisible)
                    G["_set"]("/World/Luces/ambiente", "inputs:texture:file", Sdf.AssetPath(""))
            e = c.ENV.ep
            base = [CENTRO[0] - (Q[:, 0].min() + Q[:, 0].max()) / 2, CENTRO[1] - (Q[:, 1].min() + Q[:, 1].max()) / 2, c.ENV.c["table_z"] + e.raise_m - Q[:, 2].min() + 0.0004]
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R, base
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                pose_cam.Set(Gf.Matrix4d(*(M @ T @ np.diag([1.0, -1, -1, 1])).T.flatten().tolist()))
            meta = c.CAM.objetivo0 * e.target
            for k in range(66):
                G["_move_tool"](ruta, base, 0.0, quat(R))
                c.cuadro()
                if 14 < k < 50 and k % 4 == 0:
                    with Usd.EditContext(stage, stage.GetSessionLayer()):
                        _, y = ajustar(np.asarray(an.get_data()), meta if q else 0.42)
            im = blancos(np.asarray(an.get_data()), 1.0 if amb == "real_table" else (c.ENV.p["camera"]["white_strength"] if q else 0.0))
            cv2.imwrite(str(a.out / f"{tool}_{amb}.png"), im[:, :, ::-1])
            print("LAMINA", tool, amb, f"luz media {y:.3f}, arriba en el modelo {np.round(z, 2).tolist()}", flush=True)
        if a.ambientes and "alone" not in a.ambientes.split(","):
            continue
        with Usd.EditContext(stage, stage.GetSessionLayer()):                   # vuelve a mostrar lo que escondió
            for v, x in antes:
                v.Set(x or UsdGeom.Tokens.inherited)
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    raise
finally:
    c.app.close()
