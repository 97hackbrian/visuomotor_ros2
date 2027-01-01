#!/usr/bin/env python3
"""Suelta sobre la mesa una herramienta que rueda, desde muchos giros, y anota dónde descansa según la física del mundo: las posiciones que sortean las demostraciones.

    ./python.sh asentar_herramienta.py MUNDO.usda fruit_picker rest_poses.json [--cada 15]      # dentro de Isaac, sin ROS
El recolector es casi un cilindro y no se queda en la posición en que se escaneó, con soportes (usuario, 2026-12-31): tiene que aparecer rodado al azar. La hoz y las
tijeras se dejan sobre cualquiera de sus dos caras: tienen que aparecer por las dos. La salida va junto al modelo (``datasets/scans/<…>/rest_poses.json``); ``agregar_herramienta.sh`` la copia al
mundo y ``environment_node.py`` la usa. ``weight``: parte de los giros iniciales que terminan ahí. En el marco de la herramienta sin rodar: ``center`` (punto de sujeción sobre
la mesa), ``axis`` y ``close_deg``; pegado a ella: ``quat`` (cierre horizontal).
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
ap.add_argument("herramienta")
ap.add_argument("out")
ap.add_argument("--cada", type=float, default=15.0, help="grados entre giros iniciales")
ap.add_argument("--juntar-deg", type=float, default=6.0)
ap.add_argument("--params", default=str(HERE / "grabacion_params.yaml"))
ap.add_argument("--puente", nargs="+", default=[str(HERE / "xarm5_real_params.yaml"), str(HERE / "xarm5_wrist_v2_params.yaml")])
a = ap.parse_args()
sys.path.insert(0, str(HERE))
from celda_sesion import abrir  # noqa: E402

c = abrir(a.world, a.params, a.puente, instancia=1)
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])


def mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat(R):
    w = math.sqrt(max(1 + np.trace(R), 0)) / 2
    if w > 0.1:
        return [w, (R[2, 1] - R[1, 2]) / 4 / w, (R[0, 2] - R[2, 0]) / 4 / w, (R[1, 0] - R[0, 1]) / 4 / w]
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(1 + R[i, i] - R[j, j] - R[k, k], 1e-12)) * 2
    q = [(R[k, j] - R[j, k]) / s, 0, 0, 0]
    q[1 + i], q[1 + j], q[1 + k] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return q


def turn(axis, t):
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k


try:
    path = next(p for p in c.ENV.c["tools"] if p.split("/")[-1] == a.herramienta)
    info, stage = c.ENV.c["tools"][path], omni.usd.get_context().get_stage()
    grip, axis = np.array(info["grasp"]), np.array(info["axis"])
    side = np.cross(axis, UP)
    V = np.concatenate([np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float) for p in Usd.PrimRange(stage.GetPrimAtPath(path)) if p.IsA(UsdGeom.Mesh) and p.GetName() == "visual"])
    near = V[(np.abs((V - grip) @ axis) < 0.010) & (np.linalg.norm(np.cross(V - grip, axis), axis=1) < max(0.030, info["width_m"] / 2 + 0.010))]
    c.colocar_brazo(c.bridge.home)
    c.pedir_ambiente({"seed": 700001, "scene": "real_table", "tool": a.herramienta, "xy": [0.60, 0.0], "yaw": 0.0, "rest_pose": 0})
    e, body, found, n = c.ENV.ep, c.G["_bodies"]()[path], [], round(360 / a.cada)
    top, xy = info["pos"][2], c.G["_carry"](e)([0.60, 0.0])
    pose = lambda: [np.asarray(v.numpy() if hasattr(v, "numpy") else v, float)[0] for v in body.get_world_poses()]
    for i in range(n):
        R = turn(axis, math.radians(i * a.cada))
        c.G["_move_tool"](path, [xy[0], xy[1], top + 0.003 - float((V @ R.T)[:, 2].min())], 0.0, quat(R))
        last, calm = None, 0
        for k in range(240):
            c.cuadro()
            p, q = pose()
            now = np.r_[p, q * np.sign(q[0] or 1)]
            calm = calm + 1 if last is not None and np.abs(now - last).max() < 2e-5 else 0
            last = now
            if calm >= 10:
                break
        R = mat(q / np.linalg.norm(q))
        t = R @ axis
        R = turn(UP, math.atan2(axis[1], axis[0]) - math.atan2(t[1], t[0])) @ R
        t, g, up = R @ axis, R @ grip, R.T @ UP
        roll, tilt = math.degrees(math.atan2(up @ side, up @ np.cross(side, axis))), math.degrees(math.asin(np.clip(t[2], -1, 1)))
        same = next((f for f in found if abs((roll - f["roll_deg"] + 180) % 360 - 180) < a.juntar_deg and abs(tilt - f["tilt_deg"]) < 3), None)
        print(f"SOLTADA a {i * a.cada:.0f}°: {'quieta' if calm >= 10 else 'SIN PARAR'} en {(k + 1) / c.FPS:.1f} s, rodado {roll:.1f}°, eje {tilt:.1f}°", flush=True)
        if same:
            same["times"] += 1
        elif calm >= 10 and abs(tilt) < 25:
            xh = np.cross(t, UP) / np.linalg.norm(np.cross(t, UP))
            dz = float(p[2]) - top
            found.append({"roll_deg": round(roll, 1), "tilt_deg": round(tilt, 1), "times": 1, "center": [float(grip[0]), float(grip[1]), float(g[2]) + dz],
                          "shift": [float(grip[0] - g[0]), float(grip[1] - g[1]), dz], "rest_quat": [float(v) for v in quat(R)], "axis": [float(v) for v in t],
                          "quat": [float(v) for v in quat(R.T @ np.stack([xh, t, np.cross(xh, t)], 1))], "close_deg": math.degrees(math.atan2(xh[1], xh[0])),
                          "width_m": float(np.ptp((near @ R.T) @ xh))})
    # puesta otra vez en cada una, tiene que quedarse: un equilibrio de canto se cae con nada, y esa posición no sirve ni para demostraciones ni para evaluar
    stay = []
    for f in found:
        R0, p0 = mat(f["rest_quat"]), np.array([xy[0], xy[1], top + f["shift"][2]])
        c.G["_move_tool"](path, p0.tolist(), 0.0, f["rest_quat"])
        for _ in range(100):
            c.cuadro()
        p, q = pose()
        moved, turned = 1000 * float(np.linalg.norm(p - p0)), math.degrees(math.acos(np.clip((np.trace(mat(q / np.linalg.norm(q)).T @ R0) - 1) / 2, -1, 1)))
        if moved < 4 and turned < 4:
            stay.append(f)
        else:
            print(f"DESCARTADA la de rodado {f['roll_deg']:.1f}°: al ponerla de nuevo se corrió {moved:.0f} mm y giró {turned:.0f}°", flush=True)
    found = stay
    found.sort(key=lambda f: f["roll_deg"])
    total = sum(f["times"] for f in found)
    for k, f in enumerate(found):
        f["weight"] = round(f["times"] / total, 4)
        print(f"APOYO {k}: rodado {f['roll_deg']:6.1f}°, eje inclinado {f['tilt_deg']:4.1f}°, sujeción a {1000 * f['center'][2]:.0f} mm de la mesa, ancho {1000 * f['width_m']:.0f} mm, peso {f['weight']:.2f}", flush=True)
    Path(a.out).write_text(json.dumps({"tool": a.herramienta, "every_deg": a.cada, "rest_poses": found}, indent=1))
except BaseException:
    traceback.print_exc()                                                     # app.close() termina el proceso: sin esto, el error no se ve
    sys.stderr.flush()
    raise
finally:
    c.app.close()
