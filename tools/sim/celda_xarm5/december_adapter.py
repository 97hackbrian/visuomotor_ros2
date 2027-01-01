#!/usr/bin/env python3
"""Lets policy_node run a model trained with the wrist of December 2026 on the one of today (december_wrist.py): nothing else in the chain changes.

Each episode starts where the arm of today starts, its HOME3: the one of December, on the new wrist, would leave the camera looking 11 degrees aside. It gives the frame ``xarm_tcp_december``, the flange that would hold the camera where it is now, for policy_node to use as its ``ee_frame``; and turns what the model asks for (/december/target_frame_raw) into the
same order for the real flange (/target_frame_raw). Started by ros_policy_trials.sh with DECEMBER=1.
"""
import math
import sys
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import StaticTransformBroadcaster

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "visuomotor_bringup/visuomotor_bringup")]
import december_wrist as D  # noqa: E402
import experts as E  # noqa: E402
import virtual_control_box as B  # noqa: E402
import xarm5_interface as I  # noqa: E402

s, c = math.sin(E.A), math.cos(E.A)
P = yaml.safe_load((HERE.parents[2] / "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml").read_text())["xarm5_bridge"]["ros__parameters"]
wrist = D.Wrist(np.array([[0, -c, -s, E.CAM[0]], [1, 0, 0, E.CAM[1]], [0, -s, c, E.CAM[2]], [0, 0, 0, 1]]), (P["arm_plane_pitch_min"], P["arm_plane_pitch_max"]))
J = yaml.safe_load((HERE.parents[2] / "deploy/jetson/config/jetson_policy_params.yaml").read_text())["policy_node"]["ros__parameters"]
NEW = yaml.safe_load((HERE.parents[2] / "visuomotor_bringup/config/xarm5/xarm5_wrist_v2_params.yaml").read_text())["xarm5_bridge"]["ros__parameters"]
THEN, TODAY = np.array([J["home_x"], J["home_y"], J["home_z"]]), B.forward(NEW["home3_joints_rad"])
rclpy.init()
n = rclpy.create_node("december_adapter")
frames, pub = StaticTransformBroadcaster(n), n.create_publisher(PoseStamped, "/target_frame_raw", 10)
t = TransformStamped()
t.header.stamp, t.header.frame_id, t.child_frame_id = n.get_clock().now().to_msg(), "xarm_tcp", "xarm_tcp_december"
xyz, quat = wrist.seen([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = map(float, quat)
frames.sendTransform(t)


def asked(m):
    p, q = m.pose.position, m.pose.orientation
    xyz, quat, _ = wrist.asked([p.x, p.y, p.z], I.normalize_quat([q.x, q.y, q.z, q.w]))
    if np.abs(THEN - [p.x, p.y, p.z]).max() < 1e-6:                            # the RESET of policy_node, which sends its HOME3 as it is
        xyz, quat = TODAY[:3], I.rpy_to_quat(*TODAY[3:])
    out = PoseStamped(header=m.header)
    out.pose.position.x, out.pose.position.y, out.pose.position.z = map(float, xyz)
    out.pose.orientation.x, out.pose.orientation.y, out.pose.orientation.z, out.pose.orientation.w = map(float, quat)
    pub.publish(out)


n.create_subscription(PoseStamped, "/december/target_frame_raw", asked, 10)
rclpy.spin(n)
