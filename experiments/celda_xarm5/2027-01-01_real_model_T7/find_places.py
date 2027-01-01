#!/usr/bin/env python3
"""Where the red shears were in the real trials with T7, in the robot's frame: the red of their handles in the first picture of each trial, on the plane of the table, fitted to that of the same shears in the
simulation, which was photographed from the same camera at a known place (_reference). Writes real_places.json.

    python3 experiments/celda_xarm5/2027-01-01_real_model_T7/find_places.py            (the ROS 2 container: the repository is /ros)
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "tools/sim/celda_xarm5"), str(REPO / "visuomotor_bringup/visuomotor_bringup")]
import december_wrist as D  # noqa: E402

K = np.array([[606.7596, 0, 321.98941], [0, 606.4768, 254.71593], [0, 0, 1]])
Z = 0.032                                                                     # top of the handles over the base of the robot: table at 20 mm
REAL = REPO / "experiments/xarm5_real_trials/2026-12-14"
# trial: which side is up (0 = the one with the nut and the ratchet) and the part of the picture where the red shears are, without the other ones
TRIALS = {39: (0, (230, 100, 390, 240)), 38: (0, (230, 100, 380, 250)), 40: (0, (250, 100, 380, 250)), 41: (0, (250, 90, 390, 230)), 34: (0, (240, 130, 365, 260)), 16: (1, (150, 230, 290, 385))}


def red(im, box=None):
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(int)
    m = ((h[..., 0] < 8) | (h[..., 0] > 168)) & (h[..., 1] > 130) & (h[..., 2] > 70)
    if box:
        keep = np.zeros_like(m)
        keep[box[1]:box[3], box[0]:box[2]] = True
        m &= keep
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return np.isin(lab, [k for k in range(1, n) if st[k, 4] > 60])


def on_table(mask, T):
    v, u = np.nonzero(mask)
    C = T @ D.CAMERA
    r = (C[:3, :3] @ np.linalg.inv(K) @ np.c_[u, v, np.ones(len(u))].T).T
    return C[:2, 3] + r[:, :2] * ((Z - C[2, 3]) / r[:, 2])[:, None]


def fit(S, R):
    """Turn and shift that take the points S over R (least mean distance both ways), from every turn."""
    from scipy.spatial import cKDTree
    S, R = S[:: max(1, len(S) // 700)], R[:: max(1, len(R) // 700)]
    tR, best = cKDTree(R), None
    for a0 in np.radians(np.arange(0, 360, 20)):
        a, c = a0, R.mean(0)
        M = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])  # noqa: E731
        d, S0 = c, S - S.mean(0)
        for _ in range(60):
            P = S0 @ M(a).T + d
            _, i = tR.query(P)
            _, j = cKDTree(P).query(R)
            A, B = np.r_[S0, S0[j]], np.r_[R[i], R]
            am, bm = A.mean(0), B.mean(0)
            H = (A - am).T @ (B - bm)
            a = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            d = bm - M(a) @ am
        P = S0 @ M(a).T + d
        e = float(np.mean(tR.query(P)[0]) + np.mean(cKDTree(P).query(R)[0])) / 2
        if best is None or e < best[0]:
            best = e, a, d, S.mean(0)
    return best


if __name__ == "__main__":
    ref = {}
    for line in (HERE / "_reference/trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        ref[r["request"]["rest_pose"]] = on_table(red(cv2.imread(str(HERE / f"_reference/images/{r['id']}_start.png"))), D.matrix(r["flange"][:3], r["flange"][3:])), np.array(r["tool_xyz_m"][:2])
    out = {}
    for t, (side, box) in TRIALS.items():
        p = json.loads((REAL / f"trial_{t:03d}/pre_tcp_pose.json").read_text())
        R = on_table(red(cv2.imread(str(REAL / f"trial_{t:03d}/pre.png")), box), D.matrix(p["position_xyz_m"], p["quat_xyzw"]))
        S, middle = ref[side]
        e, a, d, m = fit(S, R)
        M = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        out[t] = {"side": side, "turn_deg": round(math.degrees(a), 1), "middle_xy_m": [round(float(v), 4) for v in M @ (middle - m) + d], "error_mm": round(1000 * e, 1)}
        print(t, out[t])
    (HERE / "real_places.json").write_text(json.dumps(out, indent=1))
