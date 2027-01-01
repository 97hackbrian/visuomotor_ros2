#!/usr/bin/env python3
"""The real bridge and the official driver, in real time, against the virtual control box: does the arm ever get too close to itself? No robot and no Isaac. Run it with check_bridge.sh.

Distances are measured on the joints that the driver reports, with the same shapes as the bridge. Besides orders that lead the mount into the forearm, it sends random ones, like those of a model that has lost its way;
and it moves the joints behind the bridge's back, as another program would, to see that the control box stops by itself.
"""
import argparse
import math
import socket
import struct
import sys
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from xarm_msgs.msg import RobotMsg
from xarm_msgs.srv import Call, MoveJoint, SetInt16

from visuomotor_bringup import self_collision
from visuomotor_bringup.xarm5_interface import arm_azimuth, arm_plane_quat

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--wild", type=float, default=40.0, help="seconds of random orders")
ap.add_argument("--box", default="127.0.0.9")
a = ap.parse_args()
IK = self_collision.load(f"{get_package_share_directory('visuomotor_bringup')}/config/xarm5/self_collision/xarm5_wrist_v2.yaml")
HOME3 = [0.0, -1.09808, -1.0042, 1.32313, 0.0]
R = []


def check(name, ok, detail=""):
    R.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""), flush=True)


class Robot(Node):
    def __init__(self):
        super().__init__("self_collision_checker")
        self.q, self.err, self.mode, self.status, self.least, self.watch, self.clients_ = None, 0, 0, "", (9.0, "", ""), False, {}
        self.create_subscription(RobotMsg, "/xarm/robot_states", self._state, 10)
        self.create_subscription(String, "/xarm5_bridge/status", lambda m: setattr(self, "status", m.data), 10)
        self.target = self.create_publisher(PoseStamped, "/target_frame", 1)

    def _state(self, m):
        self.q, self.err, self.mode = list(m.angle[:5]), m.err, m.mode
        if self.watch:
            self.least = min(self.least, IK.model.distance(self.q), key=lambda d: d[0])

    def call(self, kind, name, timeout=40.0, **fields):
        c = self.clients_.setdefault(name, self.create_client(kind, name))
        assert c.wait_for_service(timeout_sec=20.0), f"{name} is not there"
        f = c.call_async(kind.Request(**fields))
        end = time.time() + timeout
        while not f.done() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.01)
        return f.result()

    def bridge(self, what):
        return self.call(Trigger, f"/xarm5_bridge/{what}")

    def go(self, pose, seconds, until=None):
        """Sends a pose [x, y, z, pitch, yaw] of the flange at 20 Hz; if it is far, a point of the way, 15 cm ahead (the bridge rejects what is farther than 25)."""
        m = PoseStamped()
        m.header.frame_id = "link_base"
        end, t = time.time() + seconds, 0.0
        while time.time() < end and not (until and until()):
            if time.time() > t:
                here = self.at()[:3]
                way = np.asarray(pose[:3], float) - here
                p = here + way * min(1.0, 0.15 / max(float(np.linalg.norm(way)), 1e-9))
                m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, p)
                q = arm_plane_quat(arm_azimuth(p), pose[3], pose[4])
                m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, q)
                m.header.stamp = self.get_clock().now().to_msg()
                self.target.publish(m)
                t = time.time() + 0.05
            rclpy.spin_once(self, timeout_sec=0.005)

    def at(self):
        return IK.arm.forward(self.q)

    def value(self, key):
        return next((w.split("=", 1)[1] for w in self.status.split() if w.startswith(key + "=")), "")

    def wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.01)


def box_limits():
    """What the control box has stored, asked to the box itself (register 53): (reduced mode on, [(minimum, maximum) of each joint])."""
    with socket.create_connection((a.box, 502), timeout=3) as s:
        s.sendall(struct.pack(">HHHB", 1, 2, 1, 53))
        d = s.recv(256)
    r = struct.unpack("<14f", d[8 + 21:8 + 77])
    return d[8], list(zip(r[:10:2], r[1:10:2]))


def main():
    rclpy.init()
    n = Robot()
    while n.q is None or not n.status:
        rclpy.spin_once(n, timeout_sec=0.1)
    r = n.bridge("go_home3")
    check("HOME3 is reached", r.success and np.allclose(n.q, HOME3, atol=0.01), r.message)
    r = n.bridge("go_home2")
    check("HOME2, which would take the mount to 4 mm from the forearm, is rejected", not r.success, r.message)
    r = n.bridge("arm")
    check("it arms", r.success, r.message)
    on, limits = box_limits()
    check("the control box holds the range of the joints", on == 1 and np.allclose(np.ravel(limits), IK.controller_range(), atol=1e-3), "J4 %.0f..%.0f, J5 %.0f..%.0f deg" % tuple(np.degrees(np.ravel(limits[3:]))))

    # Orders that lead the camera mount into the forearm: near the robot, with the gripper down and the wrist turned to the back, where the old bridge went up to 48 mm into it
    n.watch = True
    for k, (x, y, z, yaw) in enumerate(((0.42, 0.05, 0.30, -115), (0.45, -0.10, 0.25, -140), (0.50, 0.10, 0.22, 170), (0.40, 0.0, 0.35, -175))):
        n.least = (9.0, "", "")
        n.go([x, y, z, 0.0, math.radians(yaw)], 14.0, lambda: np.linalg.norm(n.at()[:3] - [x, y, z]) < 0.002 and "hold" in n.value("ik_note"))
        gone = 1000 * float(np.linalg.norm(n.at()[:3] - [x, y, z]))
        check(f"order {k + 1} with the blades to the back ({yaw} deg): it goes there without touching itself", n.least[0] >= IK.min_distance - 0.0007 and not n.err and n.value("armed") == "True" and gone < 5,
              f"closest {1000 * n.least[0]:.1f} mm ({n.least[1]} - {n.least[2]}), {gone:.1f} mm from the point, J5 {math.degrees(n.q[4]):.0f} deg, {n.value('ik_note')}")
    # Random orders, changing twice a second
    rng, n.least, end, sent = np.random.default_rng(5), (9.0, "", ""), time.time() + a.wild, 0
    while time.time() < end and not n.err and n.value("armed") == "True":
        p = n.at()
        to = np.r_[np.clip(p[:3] + rng.uniform(-0.2, 0.2, 3), [0.20, -0.3, 0.21], [0.65, 0.3, 0.70]), rng.uniform(-1.2, 0.5), rng.uniform(-math.pi, math.pi)]
        n.go(to, 0.5)
        sent += 1
    check(f"{sent} random orders in {a.wild:.0f} s: never too close, no errors", n.least[0] >= IK.min_distance - 0.0007 and not n.err and n.value("armed") == "True",
          f"closest {1000 * n.least[0]:.1f} mm ({n.least[1]} - {n.least[2]}), C{n.err}, armed={n.value('armed')}")
    n.wait(1.2)
    ms = [float(n.value(k) or "nan") for k in ("ik_ms", "ik_ms_p99", "ik_ms_max")]
    check("the kinematics fits in the cycle of the bridge, 33 ms", ms[1] < 10.0 and ms[2] < 25.0, "%.1f ms usually, %.1f in 99 of 100 cycles, %.1f at most" % tuple(ms))
    n.bridge("disarm")
    r = n.bridge("go_home3")
    check("back to HOME3 from there", r.success and n.least[0] >= IK.min_distance - 0.0007, r.message)

    # Another program moves the arm, with the bridge looking elsewhere: the control box must stop it on its own
    bad = [*HOME3[:4], math.radians(130)]
    n.least = (9.0, "", "")
    n.call(SetInt16, "/xarm/set_mode", data=0)
    n.call(SetInt16, "/xarm/set_state", data=0)
    r = n.call(MoveJoint, "/xarm/set_servo_angle", angles=bad, speed=0.6, acc=10.0, wait=True, timeout=10.0)
    n.wait(0.5)
    check("the box itself refuses to turn J5 to 130 deg when another program asks for it", r.ret != 0 and n.err == 23 and n.least[0] >= IK.min_distance, f"ret={r.ret}, C{n.err}, closest {1000 * n.least[0]:.1f} mm")
    # And if somebody takes that protection away, the bridge sees the joints and lets go
    n.call(Call, "/xarm/clean_error")
    n.call(SetInt16, "/xarm/set_reduced_mode", data=0)
    n.call(SetInt16, "/xarm/set_mode", data=0)
    n.call(SetInt16, "/xarm/set_state", data=0)
    n.wait(1.0)                                                            # until the driver has heard that the error is gone
    m = n.call(MoveJoint, "/xarm/set_servo_angle", angles=[*HOME3[:3], 1.6, math.radians(118)], speed=0.8, acc=10.0, wait=True, timeout=12.0)
    n.wait(0.5)
    print("      (moved by hand, without the range of the box: ret", m.ret, m.message, "joints", np.degrees(n.q).round().tolist(), ")")
    d = IK.model.distance(n.q)
    r = n.bridge("arm")
    check("with the arm already too close to itself, it does not arm", not r.success, f"at {1000 * d[0]:.0f} mm: {r.message}")
    r = n.bridge("go_home3")
    check("and HOME3 finds the way out", r.success and np.allclose(n.q, HOME3, atol=0.01), r.message)
    print(f"RESULT {sum(R)} of {len(R)}", flush=True)
    sys.exit(not all(R))


main()
