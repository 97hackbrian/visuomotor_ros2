#!/usr/bin/env python3
"""Reads again from disk a training dataset made by build_sim_dataset.py (or its frozen copy) and says whether it is ready to train with. It only reads.

    python3 tools/sim/celda_xarm5/check_dataset.py datasets/demonstrations_sim_v1_xarm5_2027-01-01.zarr [--digests experiments/celda_xarm5/2027-01-01_catalogs/digests/*.json] [--per-tool 400] [--jobs 8]

For each episode: the images, the depth, the state and the action are the ones that were computed (digest), finite, with the same length; the selector names the tool asked for; the gripper starts open and ends
closed; the last 40 images or more are marked as done. As a whole: as many of each tool as planned, none repeated, and the validation list next to it exists and never splits the two recordings of a scene.
"""
import argparse
import hashlib
import json
import multiprocessing
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zarr


def digest(v):
    v = np.ascontiguousarray(v)
    return hashlib.sha256(f"{v.dtype.str}{v.shape}".encode() + v.tobytes()).hexdigest()[:16]


def episode(job):
    path, name, tools = job
    g = zarr.open_group(f"{path}/{name}", mode="r")
    a, bad = dict(g.attrs), []
    got = {k: g[k][:] for k in ("image", "depth", "state", "action")}
    wrong = [k for k, v in got.items() if digest(v) != a["digests"][k]]
    if wrong:
        bad.append(f"what is on disk is not what was computed: {wrong}")
    n, s, x = len(got["image"]), got["state"], got["action"]
    if {len(v) for v in got.values()} != {n} or got["image"].shape[1:] != (256, 256, 3) or s.shape[1:] != (8,) or x.shape[1:] != (9,):
        bad.append(f"sizes {[v.shape for v in got.values()]}")
    if not (np.isfinite(s).all() and np.isfinite(x).all()):
        bad.append("numbers that are not finite")
    if a["selector"] != [float(t == a["tool"]) for t in tools]:
        bad.append(f"selector {a['selector']} for {a['tool']}")
    if abs(s[0, 7]) > 3e-4 or s[-1, 7] > -0.0012 or x[0, 7] != 0 or x[-1, 7] > -0.005:
        bad.append("the gripper does not start open and end closed")
    done = x[:, 8] > 0.5
    if done.sum() < 40 or not done[int(np.argmax(done)):].all():
        bad.append(f"{int(done.sum())} images marked as done")
    if got["image"].reshape(n, -1)[:, ::97].std(1).min() < 3:
        bad.append("an image without content")
    return {"name": name, "raw": f"{a['source_raw']}/{a['raw_episode']}", "tool": a["tool"], "tools_on_table": a["tools_on_table"], "scene": a["scene"], "seed": a["seed"], "frames": n, "digests": a["digests"], "bad": bad}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--digests", type=Path, nargs="*", default=[], help="digests computed on another computer (build_sim_dataset.py --digests)")
    ap.add_argument("--per-tool", type=int, help="how many there have to be of each tool")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    root = zarr.open_group(str(a.dataset), mode="r")
    tools, names = root.attrs["tools"], sorted(root.group_keys(), key=lambda s: int(s.split("_")[1]))
    with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("fork")) as pool:
        R = list(pool.map(episode, [(str(a.dataset), n, tools) for n in names], chunksize=8))
    whole = []
    if names != [f"episode_{i}" for i in range(len(names))]:
        whole.append("the episodes are not numbered one after another")
    if len({r["raw"] for r in R}) != len(R) or len({r["digests"]["image"] for r in R}) != len(R):
        whole.append("a demonstration is repeated")
    per = Counter(r["tool"] for r in R)
    if a.per_tool and dict(per) != {t: a.per_tool for t in tools}:
        whole.append(f"of each tool: {dict(per)}")
    other = {n: d for f in a.digests for n, d in json.loads(f.read_text()).items()}
    mine = {r["raw"]: r["digests"] for r in R}
    differ = [n for n, d in other.items() if mine.get(n) != d]
    if differ:
        whole.append(f"{len(differ)} are not the ones the other computer has: {differ[:5]}")
    val = set(json.loads(a.dataset.with_name(a.dataset.stem + "_val_episodes.json").read_text())["val_episodes"])
    if not val or val - set(names):
        whole.append(f"the validation list has {len(val)}, and {len(val - set(names))} that do not exist")
    sides = defaultdict(set)
    for r in R:
        sides[r["seed"]].add(r["name"] in val)
    if any(len(s) > 1 for s in sides.values()):
        whole.append(f"{sum(len(s) > 1 for s in sides.values())} scenes are on both sides, training and validation")
    for r in R:
        if r["bad"]:
            print("WRONG", r["name"], r["raw"], "; ".join(r["bad"]))
    for x in whole:
        print("WRONG", x)
    print(f"{len(R)} demonstrations, {sum(r['frames'] for r in R)} images | {dict(per)} | {dict(Counter((r['tools_on_table'], r['scene']) for r in R))}")
    print(f"{len(names) - len(val)} to train, {len(val)} to validate {dict(Counter(r['tool'] for r in R if r['name'] in val))} | {len(other)} compared with another computer, {len(differ)} different")
    ok = not whole and not any(r["bad"] for r in R)
    print("READY TO TRAIN" if ok else "NOT READY")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
