#!/usr/bin/env python3
"""A second opinion on self_collision.py, with another method and another library: FCL, the one MoveIt uses, triangle against triangle on the meshes. Run it with judge.sh.

    judge.py prepare FOLDER [--ways ways.npz] [--random 2500]       meshes and postures for judge.cpp, and what our model says about them
    judge.py compare FOLDER                                          both opinions, side by side
``--ways``: joints of whole trajectories (keys ending in ``|Q``: n x 5, rad), as way_check.py saves them. It fails if the model misses a contact or sees 1 mm more room than there is.
"""
import argparse
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(REPO / "visuomotor_bringup/visuomotor_bringup"), str(REPO / "tools/xarm5/collision")]
import self_collision as S  # noqa: E402

PARAMS = REPO / "visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.yaml"


def near(q):
    global IK
    if "IK" not in globals():
        IK = S.load(str(PARAMS))
    return [(a, b, d) for d, a, b, _ in IK.model.near(list(q), 0.05)]


def prepare(a):
    import build_collision_model as BM
    import yaml
    M, shapes = S.load(str(PARAMS)).model, BM.read_shapes(yaml.safe_load(PARAMS.read_text()))
    names, out = list(shapes), Path(a.folder)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "meshes.bin", "wb") as f:
        f.write(struct.pack("<i", len(names)))
        for n in names:
            k = np.cumsum([0] + [len(v) for _, v, _ in shapes[n]])
            V, T = np.concatenate([v for _, v, _ in shapes[n]]), np.concatenate([t + o for (_, _, t), o in zip(shapes[n], k)])
            f.write(struct.pack("<ii", len(V), len(T)) + V.astype("<f8").tobytes() + T.astype("<i4").tobytes())
    ways = []
    if a.ways:
        W = np.load(a.ways)
        ways = [W[k][::a.every] for k in W.files if k.endswith("|Q")]
    Q = np.concatenate([*ways, BM.postures(77, a.random, M.arm)])
    with ProcessPoolExecutor(a.jobs) as pool:
        R = list(pool.map(near, Q, chunksize=50))
    at, D, X = {p: i for i, p in enumerate(M.pairs)}, np.full((len(Q), len(M.pairs)), np.nan), np.zeros((len(Q), len(M.pairs), 12))
    for i, r in enumerate(R):
        for x, y, d in r:
            D[i, at[x, y]] = d
        T = M.arm.between(Q[i])
        for k, (x, y) in enumerate(M.pairs):
            X[i, k] = T[M.link[x], M.link[y]][:3].ravel()
    with open(out / "postures.bin", "wb") as f:
        f.write(struct.pack("<i", len(M.pairs)) + np.array([[names.index(x), names.index(y)] for x, y in M.pairs], "<i4").tobytes() + struct.pack("<i", len(Q)) + X.astype("<f8").tobytes())
    np.savez(out / "model.npz", D=D, pairs=np.array(M.pairs), ways=sum(map(len, ways)), error=np.array([M.error[p] for p in M.pairs]))
    print(f"{len(Q)} postures ({sum(map(len, ways))} of {len(ways)} trajectories), {len(M.pairs)} pairs")


def compare(a):
    Z = np.load(Path(a.folder) / "model.npz")
    D, w = 1000 * Z["D"], int(Z["ways"])
    F = np.fromfile(Path(a.folder) / "distances.bin").reshape(D.shape)
    F = np.where(F < 0, -1.0, 1000 * F)                                    # -1: their triangles cross
    good = True
    for name, d, f in (("trajectories", D[:w], F[:w]), ("random postures", D[w:], F[w:])):
        if not len(d):
            continue
        near = ~np.isnan(d) & (f >= 0)
        e, missed = (d - f)[near], int(((f == -1) & ~(d <= 1.0)).sum())
        good &= missed == 0 and e.max() < 1.0
        print(f"{name}: {len(d)} postures | contacts for FCL {int((f == -1).sum())}, missed by the model {missed} | model minus FCL: at most {e.max():.2f} mm on the unsafe side, {-e.min():.2f} on the safe one"
              + (f" | the closest that two parts get, for FCL: {f.min():.1f} mm" if name == "trajectories" else ""))
    print("AGREE" if good else "DISAGREE")
    sys.exit(not good)


ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("what", choices=["prepare", "compare"])
ap.add_argument("folder")
ap.add_argument("--ways", default="")
ap.add_argument("--every", type=int, default=5, help="one posture out of this many of each trajectory")
ap.add_argument("--random", type=int, default=2000)
ap.add_argument("--jobs", type=int, default=8)
if __name__ == "__main__":
    args = ap.parse_args()
    {"prepare": prepare, "compare": compare}[args.what](args)
