#!/usr/bin/env python3
"""Does the robot go through the branch or through the leaf that flies past? The expert's whole way, in numbers, against where the world puts them. The leaves that lie on things: check_leaves.py.

    docker run --rm -u 1000:1000 -v "$PWD":/ros:ro -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/sim/celda_xarm5/check_clearance.py isaac_worlds/celda_xarm5.usda \\
        experiments/celda_xarm5/evaluacion_sim_v10/posiciones.json [--seeds 3] [--jobs 12]
Each position is tried with a branch, with its own seed and with others. The arm, the gripper and the camera are capsules; the leaf that flies past is tried against every pose of the arm, not only at its time.
"""
import argparse
import json
import math
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experts as E  # noqa: E402
from ensayo_numerico import FISICA, PUENTE, B, Bridge, Caja, I, P, flange, quat_of  # noqa: E402

NODE = {}


def node(world):
    """The script that the world carries inside, without opening Isaac."""
    if not NODE:
        from pxr import Usd
        st = Usd.Stage.Open(world)
        p = next(p for p in st.Traverse() if p.GetAttribute("inputs:script") and "def _plan_covers(" in (p.GetAttribute("inputs:script").Get() or ""))
        for m in ("carb", "omni", "omni.usd"):
            sys.modules[m] = types.ModuleType(m)
        sys.modules["omni"].usd = sys.modules["omni.usd"]
        NODE["__name__"] = "node"
        exec(compile(p.GetAttribute("inputs:script").Get(), "node", "exec"), NODE)  # noqa: S102
        NODE["_ENV"].p, NODE["_ENV"].c = json.loads(p.GetAttribute("inputs:params").Get()), json.loads(p.GetAttribute("inputs:cell").Get())
    return NODE


def robot(q):
    """Capsules (from, to, radius) of the column, the two arms, the wrist, the open gripper and the camera, in link_base."""
    p2, p3, p4 = q[1], q[1] + q[2], q[1] + q[2] + q[3]
    u = np.array([math.cos(q[0]), math.sin(q[0]), 0.0])
    J = [r * u + [0, 0, z] for r, z in np.cumsum([(0, B.SHOULDER_Z), B._rot(p2, B.UPPER), B._rot(p3, B.FORE), B._rot(p4, B.WRIST)], 0)]
    m = B.forward(list(q))
    R, f = np.array(I.quat_to_matrix(I.rpy_to_quat(*m[3:]))), np.array(m[:3])
    return [(np.zeros(3), J[0], 0.065), (J[0], J[1], 0.065), (J[1], J[2], 0.06), (J[2], J[3], 0.05), (f, f + R @ [0, 0, 0.165], 0.07), (f + R @ (E.CAM * [1, 1, 0]), f + R @ E.CAM, 0.05)]


def gap(X, bodies, radius):
    """The smallest distance between the leaves centred at ``X`` and the robot in any of its poses (m)."""
    best = np.inf
    for parts in bodies:
        for a, b, r in parts:
            d = b - a
            t = np.clip(((X - a) @ d) / max(d @ d, 1e-12), 0, 1)
            best = min(best, float(np.linalg.norm(X - (a + t[:, None] * d), axis=1).min()) - r - radius)
    return best


def way(s):
    """Poses of the joints along the expert's way to the grasp ``s``, five per second."""
    box = Caja()
    bridge, n, Q, ex = Bridge(PUENTE, P["limites"], box), 0, [], E.Campo()
    box.reset(list(bridge.home), 0.0)
    bridge.arm()
    cmd = flange(box.meas_q)
    for k in range(int(P["aproximacion_max_s"] / E.DT)):
        cmd, ready = ex.step(cmd, E.meta(s, cmd[4]), np.array(s["xyz_m"]))
        bridge.target = cmd[:3].copy(), quat_of(cmd)
        for _ in range(FISICA // 20):
            if n % round(FISICA / bridge.hz) == 0:
                bridge.tick()
            box.step(1 / FISICA)
            n += 1
        if k % 4 == 0 or ready:
            Q.append(list(box.meas_q))
        if ready:
            break
    return Q


def requests(path):
    """The requests of a file of positions or of a plan of catalogues (there, only the scenes with all the tools: from both sides, because the way of the robot is not the same)."""
    P = json.load(open(path))
    return P["trials"] if "trials" in P else [{"id": f"{t} {d['demo']}", "request": d["request"]} for t, C in P["catalogs"].items() for d in C if d["tools_on_table"] == "all"]


def check(job):
    world, item, seeds = job
    G, out, bodies, last = node(world), [], None, None
    own = item["request"].get("others")                                       # with all the tools, the places were drawn for the conditions of the scene: only those
    if own and item["request"]["scene"] != "outdoor":
        return out
    for k in range(1 if own else seeds):
        q = item["request"] if own else {**item["request"], "seed": item["request"]["seed"] + 100000 * k, "scene": "outdoor", "conditions": {"branch": "present", "wind": ("light", "strong")[k % 2]}}
        e = G["_episode"](**q)
        G["_plan_covers"](e)
        g, down = e.grasp, np.array([0, 0, G["_ENV"].c["base_z"]])
        if g["xyz_m"] != last:
            Q = way(g)
            bodies, last, F = [robot(x) for x in Q], g["xyz_m"], [flange(x) for x in Q]
        if e.branch and e.branch_pos is None:
            out.append((item["id"], "no place for the branch", 0.0, 0.0, 0.0))
            continue
        L = G["place"](np.array(G["_ENV"].c["branch_leaves"]), e.branch_pos[:2], e.branch_turn) + [0, 0, e.branch_pos[2]] - down if e.branch else None
        s = np.linspace(-0.7, 1.4, 60)[:, None]
        z = G["_ENV"].c["table_z"] + e.raise_m + max(0.215, e.highest + 0.09) - down[2]
        fly = np.concatenate([np.c_[e.flight + s * [math.cos(e.wind_az), math.sin(e.wind_az)], np.full(len(s), z + dz)] for dz in (-0.05, 0.0, 0.05)])
        seen = float(np.mean([any(E.visible(f, x)[0] for x in L) for f in F])) if e.branch else np.nan
        out.append((item["id"], "", gap(L, bodies, G["_ENV"].p["branch"]["leaf_m"]) if e.branch else np.nan, gap(fly, bodies, 0.03), seen))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("world")
    ap.add_argument("positions")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        R = [x for r in pool.map(check, [(a.world, it, a.seeds) for it in requests(a.positions)], chunksize=4) for x in r]
    bad = [x for x in R if x[1]] + [(i, "the robot goes through the branch", round(100 * b, 1)) for i, w, b, *_ in R if not w and b < 0] + [(i, "through the leaf that flies", round(100 * f, 1)) for i, w, _, f, _ in R if not w and f < 0]
    b, f, s = (np.array([x[k] for x in R if not x[1]], float) for k in (2, 3, 4))
    b, s = b[np.isfinite(b)], s[np.isfinite(s)]
    print(f"{len(R)} scenes, {len(b)} with a branch | gap to the robot, cm (min, 1 %, median): branch {100 * b.min():.1f} {100 * np.percentile(b, 1):.1f} {100 * np.median(b):.1f}; flying leaf {100 * f.min():.1f} {100 * np.percentile(f, 1):.1f} "
          f"{100 * np.median(f):.1f}")
    print(f"the wrist camera sees the branch at some moment in {100 * np.mean(s > 0):.0f} % and during {100 * np.median(s):.0f} % of the way (median)")
    print("RIGHT" if not bad else "WRONG", len(bad), "problems", bad[:12])
    sys.exit(bool(bad))
