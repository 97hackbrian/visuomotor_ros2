#!/usr/bin/env python3
"""Mide el RTF de una instancia de Isaac Sim desde ROS 2 (solo lectura).

RTF = segundos de /clock avanzados por segundo de pared, durante una ventana fija.
Reporta además los Hz de pared de la imagen y su resolución. Se corre una vez por
dominio (ROS_DOMAIN_ID del entorno). Imprime una línea JSON al final.

Uso: ROS_DOMAIN_ID=42 python3 tools/sim/measure_sim_rtf.py --duration 60
"""
import argparse
import json
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image


class RtfProbe(Node):
    def __init__(self, clock_topic, image_topic):
        super().__init__('sim_rtf_probe')
        self.clock = []  # (wall, sim)
        self.images = []  # wall
        self.shape = None
        self.create_subscription(Clock, clock_topic, self._on_clock, qos_profile_sensor_data)
        self.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data)

    def _on_clock(self, msg):
        self.clock.append((time.time(), msg.clock.sec + msg.clock.nanosec * 1e-9))

    def _on_image(self, msg):
        self.images.append(time.time())
        self.shape = (msg.width, msg.height, msg.encoding)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--duration', type=float, default=60.0)
    ap.add_argument('--warmup', type=float, default=5.0)
    ap.add_argument('--clock-topic', default='/clock')
    ap.add_argument('--image-topic', default='/rgb')
    args = ap.parse_args()
    rclpy.init()
    node = RtfProbe(args.clock_topic, args.image_topic)
    t_end_warm = time.time() + args.warmup
    while time.time() < t_end_warm:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.clock.clear()
    node.images.clear()
    t0 = time.time()
    while time.time() - t0 < args.duration:
        rclpy.spin_once(node, timeout_sec=0.1)
    out = {'domain': os.environ.get('ROS_DOMAIN_ID'), 'duration_s': args.duration,
           'clock_msgs': len(node.clock), 'image_msgs': len(node.images)}
    if len(node.clock) >= 2:
        (w0, s0), (w1, s1) = node.clock[0], node.clock[-1]
        out['rtf'] = round((s1 - s0) / (w1 - w0), 4) if w1 > w0 else None
        out['clock_hz'] = round((len(node.clock) - 1) / (w1 - w0), 2)
    if len(node.images) >= 2:
        out['image_hz'] = round((len(node.images) - 1) / (node.images[-1] - node.images[0]), 2)
        out['image_shape'] = node.shape
    print(json.dumps(out))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
