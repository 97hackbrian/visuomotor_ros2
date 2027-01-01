#!/usr/bin/env python3
"""A trained model through the whole chain of the real robot, against the simulated one: policy_node, pose_smoother, xarm5_bridge and the official driver (ros_policy_trials.sh starts them).

    python3 tools/sim/celda_xarm5/ros_policy_trials.py experiments/celda_xarm5/evaluacion_sim_v10/posiciones.json OUT_DIR [--ids 0,1,2] [--max-s 45]
It is the last check before the real robot (user, 2027-01-01): the program of the Jetson, with its own clock and messages, in a few of the positions of the simulated evaluation and with the same criterion of
success: the tool comes up with the gripper and the policy stops by itself. It only accepts the simulated control box: without the clock of the simulator nothing moves.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger
from xarm_msgs.msg import RobotMsg

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[3] / "visuomotor_bringup/visuomotor_bringup"))
import december_wrist  # noqa: E402
import experts  # noqa: E402
from visuomotor_bringup.xarm5_interface import rpy_to_quat  # noqa: E402

P = yaml.safe_load((Path(__file__).resolve().parent / "grabacion_params.yaml").read_text())
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("positions")
ap.add_argument("out")
ap.add_argument("--ids", default="0,1,2,3,4,5,6,7,8,9")
ap.add_argument("--max-s", type=float, default=45.0, help="simulated seconds that the policy has (evaluacion_params.yaml)")
ap.add_argument("--december", action="store_true", help="a model trained with the wrist of December 2026: it only approaches, and a trial is good if it ends with the tool under the centre of the picture (each "
                "position brings tool_xyz_m, the middle of the tool)")
a = ap.parse_args()
rclpy.init()
n = rclpy.create_node("ros_policy_trials", parameter_overrides=[Parameter("use_sim_time", value=True)])
S = {"robot": None, "grip": None, "tool": None, "env": None, "episode": "", "raw": [], "status": []}
now = lambda: n.get_clock().now().nanoseconds * 1e-9  # noqa: E731
keep = lambda key, f=lambda m: m: lambda m: S.__setitem__(key, f(m))  # noqa: E731
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
n.create_subscription(RobotMsg, "/xarm/robot_states", keep("robot"), 50)
n.create_subscription(JointState, "/visuomotor/gripper_joint_states", keep("grip", lambda m: m.position[0]), 10)
n.create_subscription(PoseStamped, "/sim/tool/grasp", keep("tool"), 10)
n.create_subscription(String, "/sim/environment/state", keep("env", lambda m: json.loads(m.data)), latched)
n.create_subscription(String, "/policy_node/episode_state", keep("episode", lambda m: m.data), latched)
n.create_subscription(PoseStamped, "/target_frame_raw", lambda m: S["raw"].append((now(), time.monotonic())), 50)
n.create_subscription(String, "/xarm5_bridge/status", lambda m: S["status"].append(dict(w.split("=", 1) for w in m.data.split() if "=" in w)), 10)
pub_env = n.create_publisher(String, "/sim/environment/command", 5)
pub_target = n.create_publisher(PoseStamped, "/target_frame", 10)
pub_grip = n.create_publisher(Float64MultiArray, "/position_controller/commands", 10)


def spin(seconds, action=None, until=lambda: False):
    """Lets ``seconds`` of simulation go by, calling ``action`` 20 times per second."""
    end, wall, nxt = now() + seconds, time.monotonic() + 4 * seconds + 20, 0.0
    while now() < end and time.monotonic() < wall and not until():
        if action and now() >= nxt:
            action()
            nxt = now() + 0.05
        rclpy.spin_once(n, timeout_sec=0.005)


def call(service, timeout=60):
    c = n.create_client(Trigger, service)
    if not c.wait_for_service(timeout_sec=15):
        return False, f"{service} is not there"
    f, end = c.call_async(Trigger.Request()), time.monotonic() + timeout
    while not f.done() and time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=0.02)
    return (f.result().success, f.result().message) if f.done() else (False, f"{service} does not answer")


def must(service, timeout=60):
    good, text = call(service, timeout)
    if not good:
        raise RuntimeError(f"{service}: {text}")


def lift():
    """The same test as in the recorder: straight up, with the gripper as the policy left it. -> how much the tool rose (mm)"""
    t, closed = P["prueba_de_agarre"], S["grip"] < -0.001
    xyz, rpy, z0, t0 = np.array(S["robot"].pose[:3]) / 1000, S["robot"].pose[3:6], S["tool"].pose.position.z, now()

    def up():
        m, q = PoseStamped(), rpy_to_quat(*rpy)
        m.header.frame_id, m.header.stamp = "link_base", n.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, xyz + [0, 0, t["sube_m"] * min(1.0, 1.25 * (now() - t0) / t["segundos"])])
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, q)
        pub_target.publish(m)
        pub_grip.publish(Float64MultiArray(data=[-0.01 if closed else 0.0] * 2))
    spin(t["segundos"] + 0.3, up)
    return 1000 * (S["tool"].pose.position.z - z0)


def over_the_tool(tool):
    """Where the arm is: time, flange (m, quaternion), how far from the middle of the tool the centre of the picture falls on the table (mm), and the camera from it (m)."""
    xyz, quat = np.array(S["robot"].pose[:3]) / 1000, rpy_to_quat(*S["robot"].pose[3:6])
    s, c = math.sin(experts.A), math.cos(experts.A)
    C = december_wrist.matrix(xyz, quat) @ np.array([[0, -c, -s, experts.CAM[0]], [1, 0, 0, experts.CAM[1]], [0, -s, c, experts.CAM[2]], [0, 0, 0, 1]])
    ray = C[:3, :3] @ [(320 - experts.CX) / experts.FX, (240 - experts.CY) / experts.FY, 1.0]
    hit = C[:3, 3] + ray * (tool[2] - C[2, 3]) / ray[2]
    return [now(), *xyz, *quat, 1000 * float(np.linalg.norm(hit[:2] - tool[:2])), float(np.linalg.norm(tool - C[:3, 3]))]


def approach(item, r):
    """The model goes until it says that it is done, it has been still for four seconds, or its time is over."""
    spin(10.0, until=lambda: S["episode"].startswith("INFERENCE"))              # policy_node first takes the arm to its own HOME3
    t0, tool, rows, why = now(), np.array(item["tool_xyz_m"]), [], "time"
    S["status"].clear()
    while now() - t0 < a.max_s:
        spin(0.05)
        rows.append(over_the_tool(tool))
        back = next((x for x in reversed(rows) if x[0] < rows[-1][0] - 4.0), None)
        if S["robot"].err or S["episode"].startswith("DONE") or (back and np.linalg.norm(np.subtract(rows[-1][1:4], back[1:4])) < 0.004):
            why = f"robot error {S['robot'].err}" if S["robot"].err else "done" if S["episode"].startswith("DONE") else "still"
            break
    notes, near = [x["ik_note"] for x in S["status"] if "ik_note" in x], [float(x["self_distance_mm"]) for x in S["status"] if "self_distance_mm" in x]
    gaps = 1000 * np.diff([x for x, _ in S["raw"]])
    call("/policy_node/stop_episode", 10)
    np.savez_compressed(out / f"trace_{item['id']}.npz", rows=np.array(rows), columns=["t", "x", "y", "z", "qx", "qy", "qz", "qw", "centre_to_tool_mm", "camera_to_tool_m"])
    r.update(ended=why, seconds=round(now() - t0, 2), robot_error=int(S["robot"].err), flange_end_m=[round(float(v), 4) for v in rows[-1][1:4]], centre_to_tool_end_mm=round(rows[-1][8], 1), camera_to_tool_end_m=round(rows[-1][9], 3),
             commands=len(S["raw"]), command_gap_ms=[round(float(x)) for x in np.percentile(gaps, [50, 95])] if len(gaps) > 20 else None, status_read=len(notes), status_with_a_changed_order=sum(x not in ("none", "") for x in notes),
             self_distance_mm=min(near, default=None), success=bool(rows[-1][8] < 60 and rows[-1][9] < 0.35 and not S["robot"].err))
    r["reason"] = "" if r["success"] else why
    return r


def trial(item):
    q = item["request"]
    call("/policy_node/stop_episode", 10)
    call("/xarm5_bridge/disarm", 20)
    must("/xarm5_bridge/go_home3", 90)
    pub_env.publish(String(data=json.dumps(q)))                                # with the arm up: the tool would fall on the gripper
    spin(6.0, until=lambda: S["env"] and S["env"]["seed"] == q["seed"] and S["env"]["ready"])
    e = S["env"]
    if not (e and e["seed"] == q["seed"] and e["ready"]) or e["misses"]:
        raise RuntimeError(f"the environment did not answer, or not with what was asked for: {e and e['misses']}")
    r = {"id": item["id"], "cell": item["cell"], "scene_sha": e["scene_sha"]}
    must("/xarm5_bridge/arm")
    spin(0.5)
    S["raw"].clear()
    must("/policy_node/start_episode")
    if a.december:
        return approach(item, r)
    t0, closes, goal = now(), None, experts.meta(e["grasp"])
    while now() - t0 < a.max_s and not S["episode"].startswith("DONE") and not S["robot"].err:
        spin(0.05)
        if closes is None and S["grip"] < -0.001:
            closes = now() - t0
            d = np.array(S["robot"].pose[:3]) / 1000 - goal[:3]
            r.update(closes_s=round(closes, 2), xy_error_mm=round(1000 * math.hypot(*d[:2]), 2), z_error_mm=round(1000 * d[2], 2))
    stopped, gaps = S["episode"].startswith("DONE"), 1000 * np.diff([x for x, _ in S["raw"]])
    r.update(stops_itself=stopped, ends_s=round(now() - t0, 2), robot_error=int(S["robot"].err), commands=len(S["raw"]),
             command_gap_ms=[round(float(x)) for x in np.percentile(gaps, [50, 95])] if len(gaps) > 20 else None)
    call("/policy_node/stop_episode", 10)
    r["lift_mm"] = round(lift(), 1) if not r["robot_error"] else 0.0
    held = r["lift_mm"] >= 1000 * P["prueba_de_agarre"]["minimo_m"]
    r["success"] = bool(held and stopped and not r["robot_error"])
    r["reason"] = "" if r["success"] else f"robot error {r['robot_error']}" if r["robot_error"] else "it did not close" if closes is None else "the tool is not held" if not held else "it did not stop by itself"
    return r


w = time.monotonic()
while (now() == 0 or S["robot"] is None or S["tool"] is None or S["grip"] is None) and time.monotonic() - w < 40:
    rclpy.spin_once(n, timeout_sec=0.05)
if now() == 0 or S["robot"] is None or S["tool"] is None or S["grip"] is None:
    sys.exit("no clock of the simulator, no state of the robot or no tool: nothing moves")
out, rows = Path(a.out), []
out.mkdir(parents=True, exist_ok=True)
items = {x["id"]: x for x in json.load(open(a.positions))["trials"]}
for i in map(int, a.ids.split(",")):
    try:
        r = trial(items[i])
    except RuntimeError as x:                                                  # not a failure of the policy: the trial is not valid
        r = {"id": i, "cell": items[i]["cell"], "success": None, "reason": str(x)}
    rows.append(r)
    print("TRIAL", json.dumps(r), flush=True)
call("/policy_node/stop_episode", 10)
call("/xarm5_bridge/disarm", 20)
fields = list(dict.fromkeys(k for r in rows for k in r))
with open(out / "trials.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fields)
    w.writeheader()
    w.writerows(rows)
valid = [r for r in rows if r["success"] is not None]
print(f"SUMMARY {sum(r['success'] for r in valid)} of {len(valid)} valid trials; {len(rows) - len(valid)} not valid", flush=True)
rclpy.shutdown()
sys.exit(0 if valid and len(valid) == len(rows) else 1)
