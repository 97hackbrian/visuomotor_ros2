#!/usr/bin/env python3
"""How long one cycle of the collision-aware kinematics takes ON THIS COMPUTER. Run it in the container of the Jetson before the first use (it talks to no robot and starts no node):

    ros2 run visuomotor_bringup self_collision_benchmark.py [--busy 2] [--library none]
``--busy``: other Python threads working at the same time, as the callbacks of the bridge do. It prints FITS if 99 of 100 cycles take less than a third of the 33 ms that the bridge has.
"""
import argparse
import math
import os
import sys
import threading
import time

import numpy as np
from ament_index_python.packages import get_package_prefix, get_package_share_directory

from visuomotor_bringup import self_collision as S

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--params", default=os.path.join(get_package_share_directory("visuomotor_bringup"), "config", "xarm5", "self_collision", "xarm5_wrist_v2.yaml"))
ap.add_argument("--library", default=os.path.join(get_package_prefix("visuomotor_bringup"), "lib", "visuomotor_bringup", "libself_collision.so"))
ap.add_argument("--cycles", type=int, default=1500)
ap.add_argument("--busy", type=int, default=2)
a = ap.parse_args()
fast, ik = S.use_library(a.library), S.load(a.params)
sys.setswitchinterval(0.002)
stop = False


def other():
    while not stop:
        sum(i * i for i in range(2000))
        time.sleep(0.004)


for _ in range(a.busy):
    threading.Thread(target=other, daemon=True).start()
rng, q, ms, made = np.random.default_rng(0), [0.0, -1.0, -1.05, 1.3, 0.0], [], 0
pose, goal = ik.arm.forward(q), None
for k in range(a.cycles):
    if k % 30 == 0:                                                        # random orders, many of them toward where the wrist touches the arm
        goal = np.array([rng.uniform(.3, .6), rng.uniform(-.25, .25), rng.uniform(.22, .5), rng.uniform(-.8, .3), rng.uniform(-math.pi, math.pi)])
    d = goal - pose
    want = pose + np.r_[d[:3] * min(1, .005 / max(np.linalg.norm(d[:3]), 1e-9)), np.clip(d[3:], -.033, .033)]
    t = time.perf_counter()
    ik.model.distance(q, 0.02)
    pose, q, note = ik.step(q, pose, want, 1 / 30, 1.0, goal[3])
    ms.append(1000 * (time.perf_counter() - t))
    made += bool(note)
    time.sleep(0.002)
stop = True
p = np.percentile(ms, [50, 99, 100])
print(f"{'C library' if fast else 'numpy, WITHOUT the C library (build the package with colcon)'} | {a.cycles} cycles, {made} looking for another posture | {p[0]:.1f} ms usually, {p[1]:.1f} in 99 of 100, {p[2]:.1f} at most | "
      f"{'FITS' if p[1] < 11.0 else 'TOO SLOW'} in the 33 ms of the bridge")
sys.exit(int(p[1] >= 11.0))
