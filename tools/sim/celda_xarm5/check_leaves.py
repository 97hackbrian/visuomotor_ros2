#!/usr/bin/env python3
"""Does any leaf or cover go through the tool, another leaf, the table or the place of the gripper? Is each ArUco hidden as much as it was asked for? Measured on the real meshes of the world, not on the
height map they rest on (leaves.py).

    docker run --rm -u 1000:1000 -v "$PWD":/ros:ro -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/sim/celda_xarm5/check_leaves.py isaac_worlds/celda_xarm5.usda \\
        experiments/celda_xarm5/evaluacion_sim_v10/posiciones.json [--seeds 3] [--jobs 8]
It runs the script that the world carries inside (the environment node), without opening Isaac, at the given positions: first with their own conditions and then with others drawn from the recipe. It also
takes the plan of the catalogues (plan.json): with all the tools on the table, each scene once and with its own conditions, and every tool is looked at. Half a second per scene and process.
"""
import argparse
import collections
import json
import math
import multiprocessing
import sys
import types

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("world")
ap.add_argument("positions")
ap.add_argument("--seeds", type=int, default=3, help="environments per position: the first one is its own; the others are drawn with the recipe")
ap.add_argument("--every", type=int, default=1, help="one of every so many positions")
ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--tolerance-mm", type=float, default=0.3)
a = ap.parse_args()


def trials(path):
    """The requests of a file of positions or of a plan of catalogues. In a plan, the scenes that two catalogues share come once."""
    P = json.load(open(path))
    if "trials" in P:
        return P["trials"]
    return list({(d["shared"] if d["shared"] is not None else (t, d["demo"])): {"id": f"{t} {d['demo']}", "request": d["request"]} for t, C in P["catalogs"].items() for d in C}.values())


def rotation(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def share(job):
    import open3d as o3d
    from pxr import Usd, UsdGeom

    st = Usd.Stage.Open(a.world)
    node = next(p for p in st.Traverse() if p.GetAttribute("inputs:script") and "def _plan_covers(" in (p.GetAttribute("inputs:script").Get() or ""))
    for m in ("carb", "omni", "omni.usd"):
        sys.modules[m] = types.ModuleType(m)
    sys.modules["omni"].usd = sys.modules["omni.usd"]
    G = {"__name__": "node"}
    exec(compile(node.GetAttribute("inputs:script").Get(), "node", "exec"), G)     # noqa: S102
    ENV = G["_ENV"]
    ENV.p, ENV.c = json.loads(node.GetAttribute("inputs:params").Get()), json.loads(node.GetAttribute("inputs:cell").Get())
    limits, scenes = ENV.p["aruco"]["partial_covers"], {}

    def solid(key, root, skip=(), R=np.eye(3), d=np.zeros(3), down=False):
        """The meshes under a prim, in its frame, ready to cast rays."""
        if key not in scenes:
            s, L = o3d.t.geometry.RaycastingScene(), []
            for p in Usd.PrimRange(root):
                if p.IsA(UsdGeom.Mesh) and p.GetName() not in skip and UsdGeom.Imageable(p).ComputePurpose() != UsdGeom.Tokens.guide:
                    M, m = np.array(UsdGeom.XformCache().ComputeRelativeTransform(p, root)[0]), UsdGeom.Mesh(p)
                    F, n = np.array(m.GetFaceVertexIndicesAttr().Get()), m.GetFaceVertexCountsAttr().Get()[0]
                    F = F.reshape(-1, n)
                    L.append(((np.array(m.GetPointsAttr().Get(), float) @ M[:3, :3] + M[3, :3]) @ R.T + d, np.concatenate([F[:, [0, k, k + 1]] for k in range(1, n - 1)])))
            low = min(V[:, 2].min() for V, _ in L) if down else 0.0
            for V, F in L:
                s.add_triangles(o3d.core.Tensor((V - [0, 0, low]).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
            scenes[key] = s
        return scenes[key]

    def height(s, X, spot, yaw):
        """The height of a solid placed at ``spot`` with ``yaw``, under each point of ``X``; 0 where there is nothing."""
        c, q = math.cos(yaw), math.sin(yaw)
        Y = (X[:, :2] - spot) @ np.array([[c, -q], [q, c]])
        t = s.cast_rays(o3d.core.Tensor(np.c_[Y, np.full(len(Y), 1.0), np.zeros((len(Y), 2)), np.full(len(Y), -1.0)].astype(np.float32)))["t_hit"].numpy()
        return np.where(np.isfinite(t), 1.0 - t, 0.0)

    tol, bad, C, visible, hidden = a.tolerance_mm / 1000, [], collections.Counter(), [], []
    for it in trials(a.positions)[:: a.every][job :: a.jobs]:
        for n in range(1 if it["request"].get("others") else a.seeds):
            q = dict(it["request"]) if n == 0 else {**it["request"], "seed": it["request"]["seed"] + 100000 * n, "scene": "real_table" if n % 3 == 2 else "outdoor", "conditions": None}
            e = G["_episode"](**q)
            G["_plan_covers"](e)
            C["scenes"] += 1
            if e.misses:                                                       # the recorder draws another pose for the tool
                C["scenes whose covers or leaves do not fit with the tool there"] += 1
                if n == 0:
                    bad.append((it["id"], q["seed"], "scene", "its conditions do not fit", e.misses))
                continue
            T = []                                                             # every tool on the table: its meshes, where it is, its yaw
            for t in G["_on_table"](e):
                R = rotation(*t.b["rest_quat"])
                T.append((solid((t.tool, t.rest_pose), st.GetPrimAtPath(t.tool), ("correa_abajo" if R[2, 2] > 0 else "correa_arriba",), R, np.array(t.b["shift"], float), t.rest_pose is None),
                          G["_carry"](e)(t.pose_xy), math.radians(t.pose_yaw + t.table_yaw), t))
            C["tools"] += len(T)
            pos, rot, scale, kinds = e.loose
            things = [("leaf", (G["leaf_shape"](97, 41, **ENV.c["leaf_shapes"][kinds[i]])[0] * scale[i]) @ rotation(rot[i][3], *rot[i][:3]).T + pos[i]) for i in np.flatnonzero(scale > 1e-3)]
            for i, (corners, state, cover) in enumerate(zip(ENV.c["aruco_corners"], e.conditions["aruco"], e.covers)):
                S = np.array([G["_carry"](e)(v) for v in corners])
                M, whole = G["marker_points"](S, 0.0, 40), G["marker_points"](S, ENV.c["aruco_border_m"], 40)
                if cover:
                    X = G["cover_shape"](cover[0], i, 97) if cover[0] != "leaves" else G["roof_points"](ENV.c["leaf_pile"])
                    things.insert(0, (cover[0], G["place"](X, *cover[1:])))
                    mesh = solid((i, cover[0]), st.GetPrimAtPath(f"/World/Environment/cover_{i}/{cover[0]}"))
                    part = float((height(mesh, M, *cover[1:]) > 0).mean())
                    hidden.append((state, cover[0], part))
                    C[f"ArUco {state} with {cover[0]}"] += 1
                    if state == "covered" and (height(mesh, whole, *cover[1:]) > 0).mean() < 0.985 or state == "partial" and not limits[0] - 0.02 < part < limits[1] + 0.02 or abs(part - e.hidden[i]) > 0.03:
                        bad.append((it["id"], q["seed"], cover[0], f"ArUco that should be {state}", round(part, 3)))
                elif state != "uncovered":
                    bad.append((it["id"], q["seed"], "nothing", f"ArUco that should be {state}", 0))
                C["ArUco uncovered"] += state == "uncovered"
                square = S.mean(0) + (S - S.mean(0)) * (1 + 2 * ENV.c["aruco_border_m"] / np.linalg.norm(S[1] - S[0]))
                if state != "covered" and any(G["inside_hull"](X, square).any() for t, X in things if t == "leaf"):
                    bad.append((it["id"], q["seed"], "leaf", f"on an ArUco that should be {state}", i))
            on_tool = 0
            for t, X in things:
                H = [height(tool, X, spot, yaw) for tool, spot, yaw, _ in T]
                on_tool += t == "leaf" and any((h > 0).any() for h in H)
                if X[:, 2].min() < -tol:
                    bad.append((it["id"], q["seed"], t, "below the table", round(1000 * float(X[:, 2].min()), 2)))
                for h, (_, _, _, o) in zip(H, T):
                    if (X[:, 2] < h - tol)[h > 0].any():
                        bad.append((it["id"], q["seed"], t, "goes through the tool", round(1000 * float((h - X[:, 2])[h > 0].max()), 2)))
                    ang = math.radians(o.grasp["close_deg"])
                    u = (X[:, :2] - np.array(o.grasp["xyz_m"][:2])) @ np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
                    if (np.abs(u) < [0.070, 0.025]).all(1).any():
                        bad.append((it["id"], q["seed"], t, "where the gripper closes", 0))
            for i in range(len(things)):                                       # two things that overlap in plan: one entirely above the other
                for j in range(i):
                    A, B = things[i][1], things[j][1]
                    if (A[:, :2].min(0) > B[:, :2].max(0)).any() or (B[:, :2].min(0) > A[:, :2].max(0)).any():
                        continue
                    za, zb = {}, {}
                    for Z, P in ((za, A), (zb, B)):
                        for c, z in zip(map(tuple, np.floor(P[:, :2] / 0.0015).astype(int)), P[:, 2]):
                            Z[c] = (min(z, Z.get(c, (9, -9))[0]), max(z, Z.get(c, (9, -9))[1]))
                    both = za.keys() & zb.keys()
                    if any(za[c][1] < zb[c][0] - tol for c in both) and any(za[c][0] > zb[c][1] + tol for c in both):
                        bad.append((it["id"], q["seed"], things[i][0] + "-" + things[j][0], "cross", len(both)))
            want = {"none": (0, 0), "one": (1, 1), "several": tuple(ENV.p["leaves"]["several"])}[e.conditions.get("leaves_on_tool", "none")]
            if not want[0] <= on_tool <= want[1]:
                bad.append((it["id"], q["seed"], "leaf", f"{on_tool} on the tool instead of {want}", 0))
            taken = set().union(*(map(tuple, np.floor(X[:, :2] / 0.0025).astype(int)) for t, X in things if t == "leaf"))
            for _, spot, yaw, o in T:                                          # how much of each tool is seen from above
                P = G["place"](G["roof_points"](o.b["roof"]), spot, yaw)
                visible.append(1 - float(np.mean([v in taken for v in map(tuple, np.floor(P[:, :2] / 0.0025).astype(int))])))
            C["leaves"] += sum(t == "leaf" for t, _ in things)
            C["leaves on the tool"] += on_tool
    return C, bad, visible, hidden


if __name__ == "__main__":
    with multiprocessing.get_context("spawn").Pool(a.jobs) as pool:
        R = pool.map(share, range(a.jobs))
    C, bad, visible, hidden = sum((r[0] for r in R), collections.Counter()), *([x for r in R for x in r[k]] for k in (1, 2, 3))
    print(json.dumps(C, indent=1, sort_keys=True))
    v = 100 * np.array(visible)
    print(f"tool in view from above: minimum {v.min():.0f} %, 5th percentile {np.percentile(v, 5):.0f} %, median {np.median(v):.0f} %")
    for s in ("partial", "covered"):
        for k in ("paper", "cloth", "leaves"):
            h = [100 * x for t, c, x in hidden if (t, c) == (s, k)]
            if h:
                print(f"ArUco {s} with {k}: {min(h):.0f} to {max(h):.0f} % hidden, mean {np.mean(h):.0f} % ({len(h)})")
    print("WRONG" if bad else "RIGHT", len(bad), "problems", collections.Counter((q[2], q[3]) for q in bad).most_common(8), bad[:6])
    sys.exit(bool(bad))
