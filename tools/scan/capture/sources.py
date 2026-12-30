"""Fuentes de cuadros para el escaneo: la D435i por ROS 2 (realsense-ros) o una captura guardada (--replay).

Cada cuadro: color BGR a resolución completa, profundidad alineada al color en metros (reducida a la resolución de la
profundidad), la profundidad tal como llega en uint16 (para guardarla sin tocar), la nativa sin alinear si existe, y sus
sellos de tiempo.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from scan_core import scale_intrinsics


@dataclass
class Frame:
    t: float                     # segundos (sello del color)
    color: np.ndarray            # BGR, resolución de color
    depth_m: np.ndarray          # float32, alineada al color, resolución de profundidad (0 = hueco)
    depth_u16: np.ndarray        # la misma, en unidades de la cámara (lo que se guarda)
    stamp_offset_s: float = 0.0  # sello de la profundidad - sello del color
    depth_native_u16: np.ndarray | None = None


class ReplaySource:
    """Captura guardada (la sintética de Isaac o una pasada anterior) servida como si fuera en vivo.

    Cada vista se entrega ``hold`` veces seguidas a ``fps``: el operador se detiene en cada toma, como pide el programa.
    ``depth_step_m`` cuantiza la profundidad (la D435i por realsense-ros entrega pasos de 1 mm); ``inject_scale`` multiplica
    la profundidad para probar la corrección de escala."""

    def __init__(self, folder: str, fps: float = 15.0, hold: int = 2, depth_step_m: float = 0.001, inject_scale: float = 1.0,
                 inject_offset_m: float = 0.0, limit: int = 0, realtime: bool = False):
        self.d = Path(folder)
        K = json.loads((self.d / "intrinsics.json").read_text())
        self.Kc, self.Kd = K["color"], K["depth"]
        self.colors = sorted((self.d / "color_d435i").glob("*.jpg")) or sorted((self.d / "color").glob("*.png"))
        self.depth_dir = self.d / ("depth_d435i" if (self.d / "depth_d435i").exists() else "depth")
        self.units = float(K.get("depth_units_m", 1e-4 if self.depth_dir.name == "depth_d435i" else 1e-3))
        if limit:
            self.colors = self.colors[:limit]
        self.fps, self.hold, self.step, self.scale, self.offset, self.realtime = fps, hold, depth_step_m, inject_scale, inject_offset_m, realtime
        self.depth_units_m = depth_step_m if depth_step_m > 0 else self.units

    def intrinsics(self):
        return self.Kc, self.Kd

    def __iter__(self):
        t = 0.0
        for f in self.colors:
            color = cv2.imread(str(f))
            raw = cv2.imread(str(self.depth_dir / (f.stem + ".png")), cv2.IMREAD_UNCHANGED).astype(np.float64) * self.units
            z = np.where(raw > 0, raw * self.scale + self.offset, 0.0)
            if self.step > 0:
                z = np.round(z / self.step) * self.step
            u16 = np.clip(np.round(z / self.depth_units_m), 0, 65535).astype(np.uint16)
            dm = (u16.astype(np.float32) * self.depth_units_m).astype(np.float32)
            for _ in range(self.hold):
                if self.realtime:
                    time.sleep(1.0 / self.fps)
                yield Frame(t, color, dm, u16)
                t += 1.0 / self.fps


class RosSource:
    """D435i por realsense-ros: color, profundidad alineada al color, profundidad nativa y sus camera_info.

    El color y la profundidad alineada se emparejan por sello (la alineada lleva el sello de la profundidad)."""

    def __init__(self, ns: str = "/camera/camera", depth_size=(1280, 720), max_pair_dt: float = 0.05, reliable: bool = False):
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        rclpy.init()
        self.rclpy, self.node = rclpy, rclpy.create_node("scan_capture")
        self.depth_size, self.max_pair_dt = depth_size, max_pair_dt
        self.lock, self.color, self.aligned, self.native = threading.Lock(), [], [], None
        self.info = {}
        self.depth_units_m = 0.001                                               # realsense-ros: 16UC1 en mm
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        q = QoSProfile(depth=3, reliability=ReliabilityPolicy.RELIABLE) if reliable else qos_profile_sensor_data
        n = self.node
        n.create_subscription(Image, f"{ns}/color/image_raw", lambda m: self._push(self.color, m), q)
        n.create_subscription(Image, f"{ns}/aligned_depth_to_color/image_raw", lambda m: self._push(self.aligned, m), q)
        n.create_subscription(Image, f"{ns}/depth/image_rect_raw", self._native, q)
        for k, topic in (("color", "color/camera_info"), ("depth_native", "depth/camera_info")):
            n.create_subscription(CameraInfo, f"{ns}/{topic}", lambda m, k=k: self.info.setdefault(k, m), 10)
        self.extr = None
        try:
            from realsense2_camera_msgs.msg import Extrinsics
            n.create_subscription(Extrinsics, f"{ns}/extrinsics/depth_to_color", lambda m: setattr(self, "extr", m), 10)
        except ImportError:
            pass
        self.thread = threading.Thread(target=rclpy.spin, args=(n,), daemon=True)
        self.thread.start()

    @staticmethod
    def _stamp(m):
        return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec

    def _push(self, buf, m):
        with self.lock:
            buf.append(m)
            del buf[:-6]

    def _native(self, m):
        with self.lock:
            self.native = m

    def wait_info(self, timeout=10.0):
        t0 = time.time()
        while "color" not in self.info and time.time() - t0 < timeout:
            time.sleep(0.05)
        if "color" not in self.info:
            raise RuntimeError("sin camera_info del color: ¿cámara lanzada con el perfil de escaneo?")

    def intrinsics(self):
        self.wait_info()
        m = self.info["color"]
        Kc = dict(w=m.width, h=m.height, fx=m.k[0], fy=m.k[4], cx=m.k[2], cy=m.k[5], distorsion=list(m.d), modelo=m.distortion_model)
        Kd = scale_intrinsics(Kc, *self.depth_size)
        return Kc, Kd

    def native_calibration(self) -> dict:
        out = {}
        m = self.info.get("depth_native")
        if m is not None:
            out["depth_native"] = dict(w=m.width, h=m.height, fx=m.k[0], fy=m.k[4], cx=m.k[2], cy=m.k[5], distorsion=list(m.d))
        if self.extr is not None:
            out["extrinseca_depth_a_color"] = {"rotacion": list(self.extr.rotation), "traslacion_m": list(self.extr.translation)}
        return out

    @staticmethod
    def _img(m):
        if m.encoding in ("rgb8", "bgr8"):
            a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
            return a[..., ::-1].copy() if m.encoding == "rgb8" else a.copy()
        if m.encoding in ("16UC1", "mono16"):
            return np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).copy()
        raise ValueError(f"codificación no soportada: {m.encoding}")

    def __iter__(self):
        last = None
        while self.rclpy.ok():
            with self.lock:
                cs, ds, nat = list(self.color), list(self.aligned), self.native
            if not cs or not ds:
                time.sleep(0.005)
                continue
            c = cs[-1]
            tc = self._stamp(c)
            if last is not None and tc <= last:
                time.sleep(0.003)
                continue
            d = min(ds, key=lambda m: abs(self._stamp(m) - tc))
            off = self._stamp(d) - tc
            if abs(off) > self.max_pair_dt:
                time.sleep(0.003)
                continue
            last = tc
            color = self._img(c)
            al = self._img(d)
            u16 = cv2.resize(al, self.depth_size, interpolation=cv2.INTER_NEAREST)
            yield Frame(tc, color, (u16.astype(np.float32) * self.depth_units_m), u16, off,
                        None if nat is None else self._img(nat))

    def node_handle(self):
        return self.node
