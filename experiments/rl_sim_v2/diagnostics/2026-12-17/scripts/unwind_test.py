"""Prueba manual: desenrolla las juntas (cada una a (-pi, pi]) con el joint_trajectory_controller y vuelve al cartesiano."""
import math, time, sys
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from controller_manager_msgs.srv import SwitchController

rclpy.init(); n = Node("unwind_test")
J = [f"joint{i}" for i in range(1, 7)]
js = {}
n.create_subscription(JointState, "/joint_states", lambda m: js.update(dict(zip(m.name, m.position))), 10)
pub = n.create_publisher(JointTrajectory, "/joint_trajectory_controller/joint_trajectory", 10)
cli = n.create_client(SwitchController, "/controller_manager/switch_controller")
cli.wait_for_service(timeout_sec=10)
def spin(s):
    t = time.time() + s
    while time.time() < t: rclpy.spin_once(n, timeout_sec=0.05)
def switch(act, deact):
    r = SwitchController.Request(activate_controllers=act, deactivate_controllers=deact, strictness=2)
    f = cli.call_async(r); rclpy.spin_until_future_complete(n, f, timeout_sec=10); print("switch", act, f.result().ok, flush=True)
from geometry_msgs.msg import PoseStamped
hp = n.create_publisher(PoseStamped, "/target_frame", 10)
t_end = time.time() + 8.0                       # primero a HOME (cartesiano), lejos de la mesa
while time.time() < t_end:
    h = PoseStamped(); h.header.frame_id = "link_base"; h.header.stamp = n.get_clock().now().to_msg()
    h.pose.position.x, h.pose.position.y, h.pose.position.z = 0.25, 0.0, 0.40
    h.pose.orientation.x, h.pose.orientation.w = 1.0, 0.0
    hp.publish(h); rclpy.spin_once(n, timeout_sec=0.05)
q0 = [js[j] for j in J]
tgt = [math.atan2(math.sin(q), math.cos(q)) for q in q0]
print("antes  (deg):", [round(math.degrees(q), 1) for q in q0]); print("destino(deg):", [round(math.degrees(q), 1) for q in tgt], flush=True)
switch(["joint_trajectory_controller"], ["cartesian_motion_controller"])
m = JointTrajectory(joint_names=J); p = JointTrajectoryPoint(positions=tgt); p.time_from_start.sec = int(sys.argv[1]) if len(sys.argv) > 1 else 6
m.points = [p]; spin(0.5); pub.publish(m)
for _ in range(60):
    spin(1.0)
    err = max(abs(js[j] - t) for j, t in zip(J, tgt))
    if err < 0.02: break
print("después(deg):", [round(math.degrees(js[j]), 1) for j in J], "err max", round(math.degrees(err), 2), flush=True)
switch(["cartesian_motion_controller"], ["joint_trajectory_controller"])
spin(2.0)
print("tras volver al cartesiano (deg):", [round(math.degrees(js[j]), 1) for j in J], flush=True)
