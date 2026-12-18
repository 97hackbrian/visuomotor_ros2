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
from sensor_msgs.msg import Image, JointState


class RtfProbe(Node):
    def __init__(self, clock_topic, image_topic, joint_topic=None):
        super().__init__('sim_rtf_probe')
        self.clock = []  # (wall, sim)
        self.images = []  # wall
        self.shape = None
        self.image_stamps = []  # sello de sim de cada imagen
        self.joint_stamps = []  # sello de sim de cada /joint_states
        self.create_subscription(Clock, clock_topic, self._on_clock, qos_profile_sensor_data)
        self.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data)
        if joint_topic:
            self.create_subscription(JointState, joint_topic, self._on_joint, qos_profile_sensor_data)

    def _on_clock(self, msg):
        self.clock.append((time.time(), msg.clock.sec + msg.clock.nanosec * 1e-9))

    def _on_joint(self, msg):
        self.joint_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)

    def _on_image(self, msg):
        self.images.append(time.time())
        self.image_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        self.shape = (msg.width, msg.height, msg.encoding)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--duration', type=float, default=60.0)
    ap.add_argument('--warmup', type=float, default=5.0)
    ap.add_argument('--clock-topic', default='/clock')
    ap.add_argument('--image-topic', default='/rgb')
    ap.add_argument('--sim-rates', action='store_true',
                    help='ademas: msgs de /clock, /joint_states e imagen por SEGUNDO DE SIM y paso de /clock (mediana, p95)')
    ap.add_argument('--joint-topic', default='/isaac/joint_states')
    args = ap.parse_args()
    rclpy.init()
    node = RtfProbe(args.clock_topic, args.image_topic, args.joint_topic if args.sim_rates else None)
    t_end_warm = time.time() + args.warmup
    while time.time() < t_end_warm:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.clock.clear()
    node.images.clear()
    node.image_stamps.clear()
    node.joint_stamps.clear()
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
    if args.sim_rates and len(node.clock) >= 2:
        sims = [c[1] for c in node.clock]
        span = sims[-1] - sims[0]
        dts = sorted(b - a for a, b in zip(sims, sims[1:]))
        out['sim_span_s'] = round(span, 3)
        out['clock_per_sim_s'] = round((len(sims) - 1) / span, 2) if span > 0 else None
        out['clock_dt_sim_median_s'] = round(dts[len(dts) // 2], 5)
        out['clock_dt_sim_p95_s'] = round(dts[int(0.95 * (len(dts) - 1))], 5)
        for key, st in (('image', node.image_stamps), ('joint_states', node.joint_stamps)):
            if len(st) >= 2 and st[-1] > st[0]:
                out[key + '_per_sim_s'] = round((len(st) - 1) / (st[-1] - st[0]), 2)
                d = sorted(b - a for a, b in zip(st, st[1:]))
                out[key + '_dt_sim_median_s'] = round(d[len(d) // 2], 5)
    print(json.dumps(out))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
