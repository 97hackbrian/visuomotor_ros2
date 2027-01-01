#!/usr/bin/env python3
"""How fast should the demonstrations move? The field expert as a perfect policy, through the control loop of the Jetson (jetson_loop.py), at several speeds and over the evaluation grasps. No Isaac.

    docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/sim/celda_xarm5/speed_study.py GRASPS.json OUT.json [--speeds 0.05 0.08 ...] [--jobs 12] [--nudge 0.04]
A perfect policy is the best case: what fails here fails for any model. ``--nudge``: the tool moves that much (m) when the gripper is 12 cm away, to see how long the robot takes to follow it.
GRASPS.json: [{"id", "tool", "grasp"}] with the ``grasp`` of the environment node. There is no contact here: whether the tool is held is for evaluar_politica.py. This only served to
choose the speed: the demonstrations do not carry the delays of the Jetson (user, 2027-01-01).
"""
import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experts as E  # noqa: E402
import jetson_loop as J  # noqa: E402
from ensayo_numerico import FISICA, PUENTE, B, Bridge, Caja, I, P, flange, quat_of  # noqa: E402

CEILING = {"lineal_m_s": 0.20, "angular_rad_s": 1.5, "brida_z_min_m": P["limites"]["brida_z_min_m"]}                # what the real bridge never exceeds


def angular(speed):
    return min(speed / 0.15, 1.5)                                              # 1 rad/s goes with 0.15 m/s


def start(speed, limits):
    E.V, E.W = speed, angular(speed)
    box = Caja()
    bridge = Bridge(PUENTE, limits, box)
    box.reset(list(bridge.home), 0.0)
    bridge.arm()
    return box, bridge


def goal_of(s, q):
    return E.meta({**s, "close_deg": s["close_deg"]}, q[4])


def demonstration(speed, s):
    """The expert alone, as it is recorded: how long it takes, and how fast the grasp point moves in the image (px/s, at 640 px)."""
    box, bridge = start(speed, {**CEILING, "lineal_m_s": speed, "angular_rad_s": angular(speed)})
    cmd, ex, k, path, joint, p = flange(box.meas_q), E.Campo(), 0, [], 0.0, np.array(s["xyz_m"])
    for n in range(int(60 / E.DT)):
        cmd, ready = ex.step(cmd, goal_of(s, cmd), p)
        bridge.target = cmd[:3].copy(), quat_of(cmd)
        for _ in range(FISICA // 20):
            if k % round(FISICA / bridge.hz) == 0:
                bridge.tick()
            box.step(1 / FISICA)
            joint, k = max(joint, *map(abs, box.meas_dq)), k + 1
        path.append(flange(box.meas_q))
        if ready or box.err:
            break
    Q = np.array(path)
    v = np.linalg.norm(np.diff(Q[:, :3], axis=0), axis=1) / E.DT
    u, w, _ = E.view(Q, p)
    pixels = np.hypot(np.diff(u), np.diff(w)) / E.DT
    return {"error": int(box.err), "seconds": len(Q) * E.DT, "median_m_s": float(np.median(v[v > 0.01])), "max_m_s": float(v.max()), "pixels_s": [float(x) for x in np.percentile(pixels, [50, 95])],
            "joint_rad_s": joint}


def trial(job):
    speed, item, nudge, keep, changes, sees_speed = job
    s, out = dict(item["grasp"]), {"speed": speed, "id": item["id"], "tool": item["tool"]}
    out["demo"] = demonstration(speed, s)
    box, bridge = start(speed, {**CEILING, "lineal_m_s": min(speed, CEILING["lineal_m_s"]), "angular_rad_s": angular(speed)})      # the robot, with the limits of the demonstrations
    policy, rng = J.FieldPolicy(sees_speed), np.random.default_rng(item["id"])
    times = J.timing(**changes)
    loop, closer = J.JetsonLoop(J.Chunks(policy, times), times), I.GripperBinarizer(-0.005, 0.004)
    t, k, path, closing, moved_at, far, joint, chunks = 0.0, 0, [], None, None, nudge > 0, 0.0, []
    a = rng.uniform(0, 2 * math.pi)
    while t < 90 and not box.err:
        q = flange(box.meas_q)
        goal = goal_of(s, q)
        if far and np.linalg.norm(q[:3] - goal[:3]) < 0.12:                    # the tool is pushed: a jump, the worst case
            s["xyz_m"] = [s["xyz_m"][0] + nudge * math.cos(a), s["xyz_m"][1] + nudge * math.sin(a), s["xyz_m"][2]]
            far, moved_at, goal = False, t, goal_of(s, q)
        loop.see(t, (q, goal, np.array(s["xyz_m"])), q)
        c = loop.step(t)
        if c is not None:
            bridge.target = c[:3].copy(), quat_of(c[:5])
            if closer.update(float(c[5])) and closing is None:
                closing = t
                policy.closed = True
        if k % round(FISICA / bridge.hz) == 0:
            bridge.tick()
        box.step(1 / FISICA)
        joint = max(joint, *map(abs, box.meas_dq))
        chunks.append(np.linalg.norm(q[:3] - goal[:3]) < 0.10)
        path.append((t, *q))
        t, k = t + 1 / FISICA, k + 1
        if closing is not None and t > closing + 1.0:
            break
    Q = np.array(path)
    v = np.linalg.norm(Q[12:, 1:4] - Q[:-12, 1:4], axis=1) / (Q[12:, 0] - Q[:-12, 0])
    out.update(error=int(box.err), closed=closing is not None, seconds=closing if closing is not None else t, median_m_s=float(np.median(v[v > 0.01])), p95_m_s=float(np.percentile(v, 95)), nudged=moved_at, joint_rad_s=joint,
               chunks_last_10_cm=sum(chunks) / FISICA / (J.TIMING.tick_s * J.TIMING.replan))
    if closing is not None:
        i = int(np.searchsorted(Q[:, 0], closing))
        d = Q[i, 1:] - goal_of(s, Q[i, 1:])
        out.update(xy_mm=1000 * float(np.hypot(*d[:2])), z_mm=1000 * float(d[2]), yaw_deg=math.degrees(abs(d[4])), tilt_deg=math.degrees(abs(d[3])),
                   arm_while_closing_mm=1000 * float(np.linalg.norm(Q[i:, 1:4] - Q[i, 1:4], axis=1).max()), lowest_mm=1000 * float((Q[:, 3] - goal_of(s, Q[i, 1:])[2]).min()))
    if keep:
        out["log"] = {"raw": [[w, *x[:3].tolist()] for w, x in loop.log], "tcp": Q[::8, :4].tolist()}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grasps")
    ap.add_argument("out")
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25])
    ap.add_argument("--every", type=int, default=1, help="one of every so many grasps")
    ap.add_argument("--nudge", type=float, default=0.0)
    ap.add_argument("--blind-to-speed", action="store_true", help="the policy answers only from where things are, not from how fast the arm is moving")
    ap.add_argument("--loop", type=json.loads, default={}, help='what changes in the loop, for instance {"skip": 6, "skip_gripper": 3, "min_cutoff": 4.0}')
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    items = json.load(open(a.grasps))[:: a.every]
    jobs = [(v, x, a.nudge, n == 0, a.loop, not a.blind_to_speed) for v in a.speeds for n, x in enumerate(items)]
    with ProcessPoolExecutor(a.jobs) as pool:
        R = list(pool.map(trial, jobs, chunksize=2))
    json.dump(R, open(a.out, "w"))
    print("speed | demonstration: s, median m/s, px/s p95 | robot: s, median m/s, ratio | closing error xy p50 p95 max (mm), z min..max, yaw p95 (deg) | arm while closing p95 max (mm) | joints p95 max (rad/s, limit 3.14): demonstration, robot | inferences in the last 10 cm | not closed, errors")
    for v in a.speeds:
        r = [x for x in R if x["speed"] == v]
        c, q = [x for x in r if x["closed"]], lambda L, *k: " ".join(f"{x:.1f}" for x in np.percentile(L, k))
        d = [x["demo"] for x in r]
        print(f"{v:.2f} | {np.median([x['seconds'] for x in d]):.1f} s {np.median([x['median_m_s'] for x in d]):.3f} {np.median([x['pixels_s'][1] for x in d]):.0f} | {np.median([x['seconds'] for x in c]):.1f} s "
              f"{np.median([x['median_m_s'] for x in c]):.3f} {np.median([x['median_m_s'] / x['demo']['median_m_s'] for x in c]):.2f} | {q([x['xy_mm'] for x in c], 50, 95, 100)}, "
              f"{min(x['z_mm'] for x in c):.1f}..{max(x['z_mm'] for x in c):.1f}, {q([x['yaw_deg'] for x in c], 95)} | {q([x['arm_while_closing_mm'] for x in c], 95, 100)} | {q([x['joint_rad_s'] for x in d], 95, 100)}, {q([x['joint_rad_s'] for x in r], 95, 100)} | "
              f"{np.median([x['chunks_last_10_cm'] for x in c]):.0f} | {len(r) - len(c)}, {sum(x['error'] > 0 for x in r)}+{sum(x['error'] > 0 for x in d)}")
