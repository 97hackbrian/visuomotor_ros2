#!/usr/bin/env python3
"""The expert's whole trajectory to each position of an evaluation, in numbers: does it arrive, and how close does the arm get to itself? No Isaac: the joints follow the control box exactly.

    python3 tools/xarm5/collision/way_check.py grasps.json [more.json] [--save ways.npz] [--force]
``grasps.json``: [{"id", "tool", "grasp"}], what export_grasps.py takes out of the positions of an evaluation. ``--force``: also those that the bridge rejects, to see that it holds the distance all the same.
"""
import argparse
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "tools/sim/celda_xarm5"), str(REPO / "visuomotor_bringup/visuomotor_bringup")]


def run(job):
    import experts as E
    from ensayo_numerico import FISICA, PUENTE, Bridge, Caja, P, flange, quat_of
    name, tool, s, force = job
    box, goal = Caja(), E.meta(s)
    bridge = Bridge(PUENTE, P["limites"], box)
    can = bridge.reachable(goal)
    if not can and not force:
        return dict(name=name, tool=tool, can=False)
    box.reset(list(bridge.home), 0.0)
    bridge.arm()
    expert, cmd, n, Q, ready, fast = E.Campo(), flange(box.meas_q), 0, [], False, 0.0
    for _ in range(int(P["aproximacion_max_s"] / E.DT)):
        cmd, ready = expert.step(cmd, E.meta(s, cmd[4]), np.array(s["xyz_m"]))
        bridge.target = cmd[:3].copy(), quat_of(cmd)
        for _ in range(FISICA // 20):
            if n % round(FISICA / bridge.hz) == 0:
                bridge.tick()
            box.step(1 / FISICA)
            n += 1
            fast = max(fast, *map(abs, box.meas_dq))
        Q.append(list(box.meas_q))
        if ready or box.err:
            break
    near = min((bridge.self_distance(q) for q in Q[::2] + Q[-1:]), key=lambda d: d[0])
    f = flange(box.meas_q)
    return dict(name=name, tool=tool, can=can, arrives=bool(ready and not box.err), time=len(Q) * E.DT, near=near, made_room=bridge.made_room, slowed=bridge.slowed, fast=fast, Q=np.array(Q),
                off_mm=1000 * float(np.linalg.norm(f[:3] - goal[:3])), off_deg=abs(math.degrees(f[4] - goal[4])), error=int(box.err))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("grasps", nargs="+")
    ap.add_argument("--save", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    J = [(f"{Path(f).stem}:{x['id']}", x["tool"], x["grasp"], a.force) for f in a.grasps for x in json.load(open(f))]
    with ProcessPoolExecutor(a.jobs) as pool:
        R = list(pool.map(run, J, chunksize=4))
    can, no = [r for r in R if r["can"]], [r for r in R if not r["can"]]
    least = min(can, key=lambda r: r["near"][0])
    print(f"{len(R)} positions, {len(can)} can be done {dict(Counter(r['tool'] for r in can))}" + (f", {len(no)} cannot {dict(Counter(r['tool'] for r in no))}" if no else ""))
    print(f"  arrive {sum(r['arrives'] for r in can)} of {len(can)}, in {np.median([r['time'] for r in can]):.1f} s (median; at most {max(r['time'] for r in can):.1f}); at the end off by {max(r['off_mm'] for r in can):.1f} mm and {max(r['off_deg'] for r in can):.1f} deg at most")
    print(f"  the closest that the arm gets to itself: {1000 * least['near'][0]:.1f} mm ({least['near'][1]} - {least['near'][2]}, {least['name']} {least['tool']}); median {1000 * np.median([r['near'][0] for r in can]):.1f}")
    print(f"  the bridge had to make room in {sum(r['made_room'] > 0 for r in can)}, and joint speed slowed it in {sum(r['slowed'] > 0 for r in can)} (at most {max(r['slowed'] for r in can)} orders of 30 per second); joints up to {max(r['fast'] for r in can):.2f} rad/s")
    bad = [(r["name"], r["tool"], r["error"]) for r in can if not r["arrives"]]
    if a.force and no:
        print(f"  sent anyway to those that cannot be done: the closest, {1000 * min(r['near'][0] for r in no):.1f} mm; errors of the controller {sum(r['error'] > 0 for r in no)}")
    if a.save:
        np.savez_compressed(a.save, **{f"{r['name']}|{r['tool']}|Q": r["Q"] for r in R if "Q" in r})
    print("RIGHT" if not bad else f"WRONG {bad[:10]}")
    sys.exit(bool(bad))
