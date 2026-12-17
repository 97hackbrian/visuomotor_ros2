"""Captura de profundidad alineada, camera_info y pose del TCP para medir despues la punteria y la altura.

Auxiliar de grab_home3.py y monitor.py (se copia junto a ellos). Python 3.8, sin cv_bridge: el Image se
convierte a numpy a mano (16UC1 en mm; 32FC1 en m se pasa a mm). Si no hay profundidad se avisa y se sigue.
Topicos sobreescribibles: DEPTH_TOPIC, DEPTH_INFO_TOPIC.
"""
import collections
import json
import os

import cv2
import numpy as np
from sensor_msgs.msg import CameraInfo, Image

DEPTH_TOPIC = os.environ.get("DEPTH_TOPIC", "/camera/camera/aligned_depth_to_color/image_raw")
INFO_TOPIC = os.environ.get("DEPTH_INFO_TOPIC", "/camera/camera/aligned_depth_to_color/camera_info")


def stamp_s(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


class DepthCache:
    """Anillo corto de cuadros de profundidad + ultimo camera_info (suscripciones al nodo dado)."""

    def __init__(self, node, ring=6):
        self.frames = collections.deque(maxlen=ring)
        self.info = None
        self.subs = [node.create_subscription(Image, DEPTH_TOPIC, lambda m: self.frames.append(m), 2),
                     node.create_subscription(CameraInfo, INFO_TOPIC, self._info_cb, 2)]

    def close(self, node):
        """Destruye las suscripciones (para que no carguen el lazo del vigilante)."""
        for s in self.subs:
            node.destroy_subscription(s)
        self.subs = []

    def _info_cb(self, m):
        self.info = m

    def nearest(self, color_msg):
        """Cuadro de profundidad de sello mas cercano al del color (None si no hay)."""
        if not self.frames:
            return None
        if color_msg is None:
            return self.frames[-1]
        t = stamp_s(color_msg.header)
        return min(self.frames, key=lambda m: abs(stamp_s(m.header) - t))


def depth_to_mm(m):
    """Image de profundidad -> uint16 en mm."""
    if m.encoding in ("16UC1", "mono16"):
        a = np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width)
    elif m.encoding == "32FC1":
        a = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)
        a = np.nan_to_num(a * 1000.0, nan=0.0, posinf=0.0, neginf=0.0).clip(0, 65535).astype(np.uint16)
    else:
        raise ValueError("encoding de profundidad no soportado: " + m.encoding)
    return a


def save_depth(cache, color_msg, path):
    """Escribe path (PNG uint16 mm). Devuelve dict con el sello usado o None (con aviso) si no hay."""
    m = cache.nearest(color_msg)
    if m is None:
        print("AVISO: sin profundidad en %s; no se guarda %s (el intento sigue)" % (DEPTH_TOPIC, os.path.basename(path)),
              flush=True)
        return None
    try:
        cv2.imwrite(path, depth_to_mm(m))
    except Exception as e:  # noqa: BLE001
        print("AVISO: no se pudo guardar %s: %s" % (os.path.basename(path), e), flush=True)
        return None
    return {"depth_stamp": stamp_s(m.header), "color_stamp": None if color_msg is None else stamp_s(color_msg.header)}


def save_camera_info(cache, path):
    i = cache.info
    if i is None:
        print("AVISO: sin camera_info en %s; no se guarda (el intento sigue)" % INFO_TOPIC, flush=True)
        return
    json.dump({"topic": INFO_TOPIC, "depth_topic": DEPTH_TOPIC, "frame_id": i.header.frame_id,
               "width": int(i.width), "height": int(i.height), "distortion_model": i.distortion_model,
               "K": [float(v) for v in i.k], "D": [float(v) for v in i.d],
               "R": [float(v) for v in i.r], "P": [float(v) for v in i.p]}, open(path, "w"), indent=1)


def tcp_pose(buf, rclpy_time, now_s, parent="link_base", child="xarm_tcp"):
    """TF parent->child como dict con posicion, cuaternion y sellos (None si no hay TF)."""
    try:
        tr = buf.lookup_transform(parent, child, rclpy_time)
    except Exception as e:  # noqa: BLE001
        print("AVISO: sin TF %s->%s para la pose (%s)" % (parent, child, str(e)[:80]), flush=True)
        return None
    p, q = tr.transform.translation, tr.transform.rotation
    return {"parent": parent, "child": child, "position_xyz_m": [p.x, p.y, p.z],
            "quat_xyzw": [q.x, q.y, q.z, q.w], "tf_stamp": stamp_s(tr.header), "wall_time": now_s}


def save_pose_json(pose, path):
    if pose is not None:
        json.dump(pose, open(path, "w"), indent=1)
