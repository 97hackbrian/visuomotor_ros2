#!/usr/bin/env python3
"""Primer cuadro (mediana de unos pocos, para quitar el ruido) de cada demostración real, a 640 x 480: la entrada de los otros programas.

    python3 first_frames.py SALIDA.npz datasets/vio_frames/demonstrations_real_v8      # carpetas episode_N/rgb/*.jpg
    python3 first_frames.py SALIDA.npz datasets/raw_bags/demonstrations_real_v9 --cada 2      # bags MCAP (con ROS 2 cargado)
Solo lee. Guarda ``im`` (N, 480, 640, 3, BGR) y ``k`` (nombre de cada demostración).
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np


def from_folder(d):
    f = sorted((Path(d) / "rgb").glob("*.jpg"))[3:15]
    return Path(d).name, np.median(np.stack([cv2.imread(str(x)) for x in f]), 0).astype(np.uint8) if len(f) == 12 else None


def from_bag(b):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CompressedImage
    r, ims = rosbag2_py.SequentialReader(), []
    try:
        r.open(rosbag2_py.StorageOptions(uri=str(b), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
        r.set_filter(rosbag2_py.StorageFilter(topics=["/camera/camera/color/image_raw/compressed"]))
        while r.has_next() and len(ims) < 12:
            ims.append(cv2.imdecode(np.frombuffer(deserialize_message(r.read_next()[1], CompressedImage).data, np.uint8), 1))
    except RuntimeError as e:
        print(b, e)
    return Path(b).name, np.median(np.stack(ims[2:]), 0).astype(np.uint8) if len(ims) == 12 else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("src")
    ap.add_argument("--cada", type=int, default=1)
    a = ap.parse_args()
    folders = [p.parent for p in Path(a.src).glob("episode_*/rgb")]
    fn, items = (from_folder, sorted(folders, key=lambda p: int(p.name.split("_")[1]))) if folders else (from_bag, sorted(Path(a.src).glob("ep_*")))
    with Pool(8) as p:
        got = [x for x in p.map(fn, items[::a.cada]) if x[1] is not None]
    np.savez(a.out, k=[x[0] for x in got], im=np.array([x[1] for x in got]))
    print(a.out, "demostraciones", len(got), "de", len(items[::a.cada]))
