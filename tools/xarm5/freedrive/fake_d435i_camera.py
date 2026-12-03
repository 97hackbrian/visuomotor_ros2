#!/usr/bin/env python3
"""Cámara D435i FALSA para probar el recolector Free-Drive sin hardware (ROS 2 Jazzy o Humble).

Publica color ``rgb8`` 640x480, profundidad alineada ``16UC1`` (mm) y ``CameraInfo`` en los tópicos de la D435i de la
Jetson. Cada imagen lleva en sus filas 0-47 el índice de frame (16 bloques de 40 px, MSB primero, 1 = blanco): así una
prueba puede comprobar qué frame se emparejó con cada pose. El resto es una textura fija (semilla ``seed``) que se
desplaza y gira con la pose del TCP (se suscribe a ``/xarm/robot_states``, usa la pose de hace ``pose_delay_s`` con un
historial de 2 s) y se escala con z, de modo que mover el robot mueve la imagen. La profundidad es el plano de la mesa
a ``table_z_m`` visto desde la altura del TCP, con una mancha elevada.

Parámetros: ``rate_hz`` (30), ``width``, ``height``, ``pose_delay_s`` (0.0), ``drop_prob`` (0.0, probabilidad de
omitir un frame), ``stamp_offset_s`` (0.0, se suma al sello), ``table_z_m`` (0.05), ``seed``, ``publish_depth``
(true) y los nombres de los tópicos.

Uso:  python3 tools/xarm5/freedrive/fake_d435i_camera.py --ros-args -p rate_hz:=30.0 -p pose_delay_s:=0.05
"""

from __future__ import annotations

import collections
import math
import random
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

try:
    from xarm_msgs.msg import RobotMsg
except ImportError:  # pragma: no cover
    RobotMsg = None

BLOCKS = 16
BLOCK_W = 40
CODE_ROWS = 48
TEXTURE_SIZE = 1600


def encode_timecode(img: np.ndarray, frame_index: int) -> np.ndarray:
    """Pinta el índice de frame (16 bits, MSB primero) en las filas superiores de una imagen HxWx3.

    A 640x480: filas 0-47 y bloques de 40 px. Con otro tamaño la geometría escala (bloques de W/16, filas H*48/480)."""
    h, w = img.shape[:2]
    rows, bw = int(round(CODE_ROWS * h / 480.0)), w // BLOCKS
    v = int(frame_index) & 0xFFFF
    for i in range(BLOCKS):
        bit = (v >> (15 - i)) & 1
        img[:rows, bw * i:bw * (i + 1)] = 255 if bit else 0
    return img


def decode_timecode(img256: np.ndarray, src_w: int = 640, src_h: int = 480) -> int:
    """Índice de frame de una imagen ya reducida a 256x256 (INTER_AREA) desde una fuente ``src_w`` x ``src_h``: parche
    5x5 de luminancia en el centro de cada bloque."""
    h, w = img256.shape[:2]
    gray = img256.mean(axis=2) if img256.ndim == 3 else img256.astype(np.float64)
    bw = src_w // BLOCKS
    y = int(round(CODE_ROWS / 2.0 * src_h / 480.0 * h / src_h))
    v = 0
    for i in range(BLOCKS):
        x = int(round((bw * i + bw / 2.0) * w / src_w))
        patch = gray[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        v = (v << 1) | (1 if float(patch.mean()) > 127.0 else 0)
    return v


def make_texture(seed: int) -> np.ndarray:
    """Textura RGB fija con detalle a varias escalas (para que el movimiento sea visible)."""
    rng = np.random.RandomState(int(seed))
    img = np.zeros((TEXTURE_SIZE, TEXTURE_SIZE, 3), np.float32)
    for sigma, amp in ((40, 90.0), (12, 70.0), (4, 40.0)):
        noise = rng.rand(TEXTURE_SIZE, TEXTURE_SIZE, 3).astype(np.float32) - 0.5
        img += cv2.GaussianBlur(noise, (0, 0), sigma) * amp * (sigma ** 0.9)
    img -= img.min()
    img = img / max(1e-6, float(img.max())) * 200.0 + 25.0
    return np.clip(img, 0, 255).astype(np.uint8)


class FakeD435i(Node):
    def __init__(self):
        super().__init__("fake_d435i_camera")
        d = self.declare_parameter
        d("rate_hz", 30.0)
        d("width", 640)
        d("height", 480)
        d("pose_delay_s", 0.0)
        d("drop_prob", 0.0)
        d("stamp_offset_s", 0.0)
        d("table_z_m", 0.05)
        d("seed", 0)
        d("publish_depth", True)
        d("color_topic", "/camera/camera/color/image_raw")
        d("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw")
        d("camera_info_topic", "/camera/camera/color/camera_info")
        d("robot_states_topic", "/xarm/robot_states")
        g = lambda n: self.get_parameter(n).value
        self.w, self.h = int(g("width")), int(g("height"))
        self.delay = float(g("pose_delay_s"))
        self.drop_prob = float(g("drop_prob"))
        self.stamp_offset = float(g("stamp_offset_s"))
        self.table_z = float(g("table_z_m"))
        self.publish_depth = bool(g("publish_depth"))
        self.rng = random.Random(int(g("seed")))
        self.texture = make_texture(int(g("seed")))
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self.depth_shape = ((xx - self.w / 2.0) * 0.02
                            - 80.0 * np.exp(-(((xx - 0.6 * self.w) ** 2 + (yy - 0.5 * self.h) ** 2) / (2 * 40.0 ** 2))))
        self.history = collections.deque()          # (t, pose_mm_rad)
        self.frame = 0
        self.pub_c = self.create_publisher(Image, g("color_topic"), qos_profile_sensor_data)
        self.pub_d = self.create_publisher(Image, g("depth_topic"), qos_profile_sensor_data)
        self.pub_i = self.create_publisher(CameraInfo, g("camera_info_topic"), qos_profile_sensor_data)
        if RobotMsg is not None:
            self.create_subscription(RobotMsg, g("robot_states_topic"), self._robot_cb, 10)
        self.create_timer(1.0 / float(g("rate_hz")), self._tick)
        self.get_logger().info("Cámara D435i falsa: %dx%d a %.1f Hz, retraso de pose %.3f s" % (
            self.w, self.h, float(g("rate_hz")), self.delay))

    def _robot_cb(self, msg):
        # Sello del driver (el mismo reloj que robot_stamp en el recolector); la hora de llegada sumaría la latencia DDS
        # al atraso simulado y sesgaría la prueba del desfase (+0,01-0,016 s medidos con la hora de llegada).
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t <= 0.0:
            t = time.time()
        if self.history and t <= self.history[-1][0]:
            return
        self.history.append((t, [float(v) for v in msg.pose]))
        while self.history and t - self.history[0][0] > 2.0:
            self.history.popleft()

    def _pose_at(self, t):
        """Pose interpolada linealmente en t (sin retención de orden cero, que atrasa medio periodo)."""
        if not self.history:
            return [150.0, 0.0, 750.0, math.pi, 0.0, 0.0]
        prev = self.history[0]
        if t <= prev[0]:
            return prev[1]
        for ts, pose in self.history:
            if ts >= t:
                w = (t - prev[0]) / max(ts - prev[0], 1e-9)
                # ángulos (roll, pitch, yaw: índices 3-5) por el camino corto, sin saltar en ±π
                return [a + w * (math.remainder(b - a, 2.0 * math.pi) if i >= 3 else (b - a))
                        for i, (a, b) in enumerate(zip(prev[1], pose))]
            prev = (ts, pose)
        return prev[1]

    def _color(self, pose):
        x, y, z, yaw = pose[0], pose[1], pose[2], pose[5]
        scale = max(0.3, 1.0 + (750.0 - z) / 750.0)
        cx, cy = TEXTURE_SIZE / 2.0 + x * 0.8, TEXTURE_SIZE / 2.0 + y * 0.8
        m = cv2.getRotationMatrix2D((cx, cy), math.degrees(yaw), scale)
        m[0, 2] += self.w / 2.0 - cx
        m[1, 2] += self.h / 2.0 - cy
        img = cv2.warpAffine(self.texture, m, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return encode_timecode(img, self.frame)

    def _depth(self, pose):
        z_m = pose[2] / 1000.0
        base = (z_m - self.table_z) * 1000.0 + 60.0
        return np.clip(base + self.depth_shape, 0, 65535).astype(np.uint16)

    def _image_msg(self, arr, encoding, stamp, step):
        m = Image()
        m.header.stamp = stamp
        m.header.frame_id = "camera_color_optical_frame"
        m.height, m.width, m.encoding, m.is_bigendian, m.step = self.h, self.w, encoding, 0, step
        m.data = arr.tobytes()
        return m

    def _tick(self):
        now = time.time()
        self.frame += 1
        if self.drop_prob > 0.0 and self.rng.random() < self.drop_prob:
            return
        pose = self._pose_at(now - self.delay)
        stamp = self.get_clock().now().to_msg()
        if self.stamp_offset != 0.0:
            ns = self.get_clock().now().nanoseconds + int(self.stamp_offset * 1e9)
            stamp.sec, stamp.nanosec = int(ns // 10 ** 9), int(ns % 10 ** 9)
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = "camera_color_optical_frame"
        info.width, info.height = self.w, self.h
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [615.0, 0.0, self.w / 2.0, 0.0, 615.0, self.h / 2.0, 0.0, 0.0, 1.0]
        info.p = [615.0, 0.0, self.w / 2.0, 0.0, 0.0, 615.0, self.h / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self.pub_i.publish(info)
        self.pub_c.publish(self._image_msg(self._color(pose), "rgb8", stamp, self.w * 3))
        if self.publish_depth:
            self.pub_d.publish(self._image_msg(self._depth(pose), "16UC1", stamp, self.w * 2))


def main(args=None):
    rclpy.init(args=args)
    node = FakeD435i()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
