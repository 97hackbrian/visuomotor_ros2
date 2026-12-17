"""Escalón de yaw a altura de vuelo: publica un objetivo fijo en /target_frame y mide el yaw del TF y las juntas."""
import sys, time, math
import numpy as np, rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
import tf2_ros

rclpy.init(); n = Node("yaw_step")
pub = n.create_publisher(PoseStamped, "/target_frame", 10)
buf = tf2_ros.Buffer(); tf2_ros.TransformListener(buf, n)
js = {}
n.create_subscription(JointState, "/joint_states", lambda m: js.update(dict(zip(m.name, m.position))), 10)
def q_top(yaw_deg):
    y = math.radians(yaw_deg) / 2
    return (math.cos(y), math.sin(y), 0.0, 0.0)
def state():
    t = buf.lookup_transform("link_base", "gripper_base_link", rclpy.time.Time())
    q = t.transform.rotation; p = t.transform.translation
    return np.array([p.x, p.y, p.z]), math.degrees(2 * math.atan2(q.y, q.x))
def hold(xyz, yaw, secs):
    t_end = time.time() + secs
    while time.time() < t_end:
        m = PoseStamped(); m.header.frame_id = "link_base"; m.header.stamp = n.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y, m.pose.position.z = xyz
        (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w) = q_top(yaw)
        pub.publish(m); rclpy.spin_once(n, timeout_sec=0.05)
for _ in range(40): rclpy.spin_once(n, timeout_sec=0.05)
xyz = (0.22, -0.015, 0.197)
for yaw in [float(v) for v in sys.argv[1:]]:
    hold(xyz, yaw, 12.0)
    p, y = state()
    print(f"cmd yaw {yaw:7.1f} -> TF yaw {((y+180)%360)-180:7.1f}  pos err {np.linalg.norm(p-np.array(xyz))*1000:5.1f} mm  joints "
          + " ".join(f"{k[-1]}:{math.degrees(v):7.1f}" for k, v in sorted(js.items()) if 'joint' in k), flush=True)
