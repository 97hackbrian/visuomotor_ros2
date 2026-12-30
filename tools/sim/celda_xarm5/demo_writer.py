"""Guarda las demostraciones que le pasa record_demos.py, en otro proceso: comprimir dentro del simulador le hacía perder imágenes.

    bash usd_python.sh demo_writer.py SALIDA < rutas         (una carpeta temporal por línea; la borra al terminar)
Escribe ``episode_NNNNN.npz`` + ``.json`` + ``.sha256`` con renombre atómico y contesta ``ok <nombre> <MB>`` por cada una.
"""
import hashlib
import io
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from virtual_control_box import forward  # noqa: E402


def write(out, tmp):
    meta, raw = json.loads((tmp / "meta.json").read_text()), {f.stem: np.load(f) for f in tmp.glob("*.npy")}
    stem, side, quality, closed = meta["episode"], meta["camera"]["image_size"], meta["parametros"]["imagen"]["jpeg_calidad"], meta.pop("garra_cerrada_rad")
    robot, orders, grasps, t = raw["robot"], raw["orders"], raw["grasps"], raw["t"]
    pose = np.array([forward(q) for q in robot[:, 1:6]])
    pose[:, :3] *= 1000.0
    jpeg = [cv2.imencode(".jpg", x[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].ravel() for x in raw["color"]]
    arrays = {
        "image": np.stack([cv2.resize(x, (side, side), interpolation=cv2.INTER_AREA) for x in raw["color"]]), "image_stamp": t,
        "depth": np.stack([cv2.resize(x, (side, side), interpolation=cv2.INTER_NEAREST) for x in raw["depth"]]), "depth_stamp": t,
        "robot_stamp": robot[:, 0], "robot_pose": pose, "robot_joints": robot[:, 1:6], "gripper": -0.01 * robot[:, 6] / closed,
        "robot_mode": np.ones(len(robot), np.int16), "robot_err": np.zeros(len(robot), np.int16),
        "command_stamp": orders[:, 0], "command_pose_xyzquat": orders[:, 1:8], "command_gripper": orders[:, 8],
        "grasp_stamp": grasps[:, 0], "grasp_pose_xyzquat": grasps[:, 1:8],
        "color_jpeg": np.concatenate(jpeg), "color_jpeg_offset": np.cumsum([0] + [len(j) for j in jpeg]),
    }
    npz = out / f"{stem}.npz"
    part = out / f"{stem}.npz.tmp"
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for k, v in arrays.items():
            b = io.BytesIO()
            np.lib.format.write_array(b, np.ascontiguousarray(v), allow_pickle=False)
            z.writestr(k + ".npy", b.getbuffer(), compress_type=zipfile.ZIP_STORED if k == "color_jpeg" else None)
    digest = hashlib.sha256(part.read_bytes()).hexdigest()
    os.replace(part, npz)
    meta.update(npz=npz.name, npz_sha256=digest, npz_bytes=npz.stat().st_size)
    (out / f"{stem}.sha256").write_text(f"{digest}  {npz.name}\n")
    (out / f"{stem}.json.tmp").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    os.replace(out / f"{stem}.json.tmp", out / f"{stem}.json")                 # el .json va al final: si existe, el episodio está completo
    shutil.rmtree(tmp)
    return stem, npz.stat().st_size / 1e6


for line in sys.stdin:
    if line.strip():
        try:
            print("ok %s %.1f" % write(Path(sys.argv[1]), Path(line.strip())), flush=True)
        except Exception as x:  # noqa: BLE001 - quien graba tiene que enterarse
            print(f"error {line.strip()} {x!r}", flush=True)
