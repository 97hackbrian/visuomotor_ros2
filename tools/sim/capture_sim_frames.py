#!/usr/bin/env python3
"""Guarda N cuadros consecutivos de la cámara de la simulación en un npz (solo lectura).

Para comparar la imagen que ve la política entre configuraciones de render. Guarda
las imágenes (uint8, N x H x W x 3), los sellos de sim y de pared, y la última
/joint_states para documentar la pose del brazo.

Uso: ROS_DOMAIN_ID=42 python3 tools/sim/capture_sim_frames.py --out <dir>/frames.npz --count 20
"""
import argparse
import json
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState


class Grabber(Node):
    def __init__(self, image_topic, joint_topic):
        super().__init__('sim_frame_grabber')
        self.frames, self.sim_t, self.wall_t = [], [], []
        self.joints = None
        self.encoding = None
        self.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(JointState, joint_topic, self._on_joints, qos_profile_sensor_data)

    def _on_image(self, msg):
        ch = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}.get(msg.encoding)
        if ch is None:
            return
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
        img = img.reshape(msg.height, msg.width, ch)[:, :, :3]
        if msg.encoding.startswith('bgr'):
            img = img[:, :, ::-1]
        self.frames.append(img.copy())
        self.sim_t.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        self.wall_t.append(time.time())
        self.encoding = msg.encoding

    def _on_joints(self, msg):
        self.joints = {'name': list(msg.name), 'position': [float(p) for p in msg.position]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--count', type=int, default=20)
    ap.add_argument('--warmup', type=float, default=3.0)
    ap.add_argument('--timeout', type=float, default=60.0)
    ap.add_argument('--image-topic', default='/rgb')
    ap.add_argument('--joint-topic', default='/joint_states')
    ap.add_argument('--config', default='')
    args = ap.parse_args()
    rclpy.init()
    node = Grabber(args.image_topic, args.joint_topic)
    t = time.time()
    while time.time() - t < args.warmup:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.frames.clear(); node.sim_t.clear(); node.wall_t.clear()
    t = time.time()
    while len(node.frames) < args.count and time.time() - t < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not node.frames:
        raise SystemExit('sin cuadros en ' + args.image_topic)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = {'config': args.config, 'domain': os.environ.get('ROS_DOMAIN_ID'),
            'image_topic': args.image_topic, 'encoding': node.encoding,
            'count': len(node.frames), 'joint_states': node.joints}
    np.savez_compressed(args.out, images=np.stack(node.frames), sim_stamp=np.array(node.sim_t),
                        wall_time=np.array(node.wall_t), meta=json.dumps(meta))
    print(json.dumps({'out': args.out, 'shape': list(np.stack(node.frames).shape), **meta}))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
