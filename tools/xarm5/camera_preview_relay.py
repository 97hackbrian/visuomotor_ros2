#!/usr/bin/env python3
"""Vista previa LIVIANA de la cámara de la Jetson para mirarla desde el PC por Wi-Fi.

Por defecto se suscribe al ``/compressed`` (JPEG) que ya publica realsense, NO a la imagen cruda: recibir la cruda
(~900 KB por cuadro a 30 Hz) en un segundo proceso Python hizo que el recolector perdiera 0,3 s de cámara el
2026-12-05. Solo decodifica a media resolución (``IMREAD_REDUCED_COLOR_2``, barato) los cuadros que va a publicar,
a una frecuencia acotada, y los vuelve a comprimir con calidad baja en ``<out>/compressed`` (~5-10 KB por cuadro).
Con ``--in`` a un tópico crudo (sin ``/compressed``) usa la imagen cruda como antes. No toca lo que graba el recolector.

Uso (en el contenedor de la Jetson; lo lanza tools/xarm5/view_camera_remote.sh --light):
    python3 /tmp/camera_preview_relay.py [--in /camera/camera/color/image_raw] [--out /camera_preview/image]
                                         [--width 320] [--quality 40] [--hz 15]
En el PC: rqt_image_view con el tópico base ``/camera_preview/image`` y transporte ``compressed``.
"""
import argparse
import time

import cv2

cv2.setNumThreads(1)  # sin esto, el pool de hilos de OpenCV/OpenMP giraba en espera: ~450 % de CPU en la Orin
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image


class Relay(Node):
    def __init__(self, a):
        super().__init__("camera_preview_relay")
        self.a = a
        self.period = 1.0 / a.hz if a.hz > 0 else 0.0
        self.last = 0.0
        qos_in = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)
        qos_out = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(CompressedImage, a.out.rstrip("/") + "/compressed", qos_out)
        if a.inp.rstrip("/").endswith("/compressed"):
            self.create_subscription(CompressedImage, a.inp, self._cb_compressed, qos_in)
        else:
            self.create_subscription(Image, a.inp, self._cb, qos_in)
        self.get_logger().info(f"vista previa {a.inp} -> {a.out}/compressed ({a.width} px, JPEG {a.quality}, {a.hz} Hz)")

    def _due(self):
        now = time.monotonic()
        if self.period and now - self.last < self.period:
            return False
        self.last = now
        return True

    def _publish(self, header, img):
        if self.a.width and img.shape[1] > self.a.width:
            h = int(round(img.shape[0] * self.a.width / img.shape[1]))
            img = cv2.resize(img, (self.a.width, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.a.quality)])
        if not ok:
            return
        out = CompressedImage()
        out.header = header
        out.format = "jpeg"
        out.data = buf.tobytes()
        self.pub.publish(out)

    def _cb_compressed(self, msg):
        if not self._due():
            return
        img = cv2.imdecode(np.frombuffer(bytes(msg.data), dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        if img is not None:
            self._publish(msg.header, img)

    def _cb(self, msg):
        now = time.monotonic()
        if self.period and now - self.last < self.period:
            return
        self.last = now
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        img = img.reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if self.a.width and msg.width > self.a.width:
            h = int(round(msg.height * self.a.width / msg.width))
            img = cv2.resize(img, (self.a.width, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.a.quality)])
        if not ok:
            return
        out = CompressedImage()
        out.header = msg.header
        out.format = "jpeg"
        out.data = buf.tobytes()
        self.pub.publish(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default="/camera/camera/color/image_raw/compressed")
    ap.add_argument("--out", default="/camera_preview/image")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--quality", type=int, default=40)
    ap.add_argument("--hz", type=float, default=5.0)
    a = ap.parse_args()
    rclpy.init()
    node = Relay(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown() if hasattr(rclpy, "try_shutdown") else rclpy.shutdown()


if __name__ == "__main__":
    main()
