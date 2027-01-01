#!/usr/bin/env python3
"""Turns the meshes of the robot into the file that self_collision.py reads (.npz). Run it with build_collision_model.sh, which has open3d and pxr.

    python3 build_collision_model.py visuomotor_bringup/config/xarm5/self_collision/xarm5_wrist_v2.yaml [--out other.npz]
The links, the gripper and what the wrist carries come from the world of the cell, so that what is protected is what is simulated; a part can also come from a file of its own (STL, OBJ, PLY).
For each link, a grid with the distance to its surface; for each part that can touch it, points over its surface. Then, as MoveIt's assistant does, thousands of random postures tell which pairs of parts can get close;
and the distances are compared with those of the meshes themselves: the largest error on the unsafe side is subtracted from every distance from then on.
"""
import argparse
import hashlib
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "visuomotor_bringup/visuomotor_bringup"))
import self_collision as S  # noqa: E402

LINKS, UNIT, PAD = ["link_base", "link1", "link2", "link3", "link4", "link5"], 1e-5, 0.10


def rotation(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def transform(xyz, rpy):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation(*rpy), xyz
    return T


def read_urdf(path):
    """{joint: (parent, child, 4 x 4 origin, axis)}"""
    out = {}
    for j in ET.parse(path).getroot().findall("joint"):
        o, a = j.find("origin"), j.find("axis")
        v = lambda k: [float(x) for x in (o.get(k) if o is not None and o.get(k) else "0 0 0").split()]
        out[j.get("name")] = (j.find("parent").get("link"), j.find("child").get("link"), transform(v("xyz"), v("rpy")), np.array([float(x) for x in a.get("xyz").split()]) if a is not None else None)
    return out


def read_world(path, root):
    """What can be seen of every body of the robot, in its own frame: {body: [(path of the mesh, points, triangles)]}"""
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.Open(str(path))
    X, out = UsdGeom.XformCache(), {}
    for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        b = p
        while not b.HasAPI(UsdPhysics.RigidBodyAPI):
            b = b.GetParent()
        M = np.array(X.GetLocalToWorldTransform(p)) @ np.linalg.inv(np.array(X.GetLocalToWorldTransform(b)))
        V, F, k = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float) @ M[:3, :3] + M[3, :3], [], 0
        I = np.array(UsdGeom.Mesh(p).GetFaceVertexIndicesAttr().Get())
        for n in UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get():
            F += [[I[k], I[k + i], I[k + i + 1]] for i in range(1, n - 1)]
            k += n
        out.setdefault(b.GetName(), []).append((str(p.GetPath()), V, np.array(F, np.int32)))
    return out


def read_file(file, scale=1.0, xyz_m=(0, 0, 0), rpy_deg=(0, 0, 0)):
    """A part from a mesh of its own (STL, OBJ, PLY), in the frame of the flange once it is scaled, turned and moved."""
    m = o3d.io.read_triangle_mesh(str(file if Path(file).is_absolute() else REPO / file))
    assert len(m.triangles), f"{file}: no triangles in it"
    return [(str(file), np.asarray(m.vertices) * scale @ rotation(*np.radians(rpy_deg)).T + xyz_m, np.asarray(m.triangles, np.int32))]


def tube(t):
    a, b = np.array(t["from_m"], float), np.array(t["to_m"], float)
    m = o3d.geometry.TriangleMesh.create_cylinder(float(t["radius_m"]), float(np.linalg.norm(b - a)), 16, 8)
    z = (b - a) / np.linalg.norm(b - a)
    x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [1, 0, 0], z)
    x /= np.linalg.norm(x)
    return [(t["name"], np.asarray(m.vertices) @ np.stack([x, np.cross(z, x), z]) + (a + b) / 2, np.asarray(m.triangles, np.int32))]


def scene(meshes):
    s = o3d.t.geometry.RaycastingScene()
    for _, V, F in meshes:
        s.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    return s


def surface(meshes, n):
    """Points over the surface, and points along its sharp edges: a flat sheet shows its rim to the other parts, not its faces."""
    m = o3d.geometry.TriangleMesh()
    for _, V, F in meshes:
        m += o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    m.compute_triangle_normals()
    F, N, V = np.asarray(m.triangles), np.asarray(m.triangle_normals), np.asarray(m.vertices)
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    face, order = np.tile(np.arange(len(F)), 3), np.lexsort((E[:, 1], E[:, 0]))
    E, face = E[order], face[order]
    first = np.r_[True, (E[1:] != E[:-1]).any(1)]
    start, many = np.nonzero(first)[0], np.diff(np.r_[np.nonzero(first)[0], len(E)])
    twin = face[np.minimum(start + 1, len(E) - 1)]
    sharp = (many != 2) | ((N[face[start]] * N[twin]).sum(1) < math.cos(math.radians(25)))
    a, b = V[E[start[sharp], 0]], V[E[start[sharp], 1]]
    k = np.maximum(1, np.ceil(np.linalg.norm(b - a, axis=1) / 0.0015)).astype(int)
    along = [a[i] + (b[i] - a[i]) * np.linspace(0, 1, k[i] + 1)[:, None] for i in range(len(a))]
    return np.asarray(m.sample_points_uniformly(n).points), np.concatenate(along) if along else np.zeros((0, 3))


def signed_grid(s, G, step):
    """Distance to the surface at the nodes of a grid, negative inside. Counting how many times a ray crosses the mesh fails at some nodes (shells that are not closed, rays along an edge), and one wrong sign is a wall in
    the middle of nowhere: inside is what cannot be reached from the border of the grid; the rays only decide next to the surface."""
    from scipy.ndimage import binary_dilation, label
    X = o3d.core.Tensor(G.reshape(-1, 3))
    d, rays = s.compute_distance(X).numpy().reshape(G.shape[:3]), s.compute_signed_distance(X, nsamples=9).numpy().reshape(G.shape[:3]) < 0
    away = d > 0.87 * step
    zone = label(away)[0]
    outside = away & (zone == zone[0, 0, 0])
    inside = np.where(away, ~outside, rays) | ~binary_dilation(outside, iterations=3)         # next to a wall that is inside, both sides are inside
    for _ in range(3):                                                     # between neighbours it cannot change more than what separates them
        wrong = np.zeros(d.shape)
        v = np.where(inside, -d, d)
        for k in range(3):
            jump = np.abs(np.diff(v, axis=k)) > 1.02 * step
            wrong += np.pad(jump, [(0, 1) if j == k else (0, 0) for j in range(3)]) + np.pad(jump, [(1, 0) if j == k else (0, 0) for j in range(3)])
        flip = (wrong >= 2) & ~away
        if not flip.any():
            break
        inside ^= flip
    return np.where(inside, -d, d)


def thin(P, cell):
    """One point per cube of that size: the one closest to its centre."""
    c = np.floor(P / cell)
    order = np.argsort(((P / cell - c - 0.5) ** 2).sum(1))
    return P[order[np.unique(c[order], axis=0, return_index=True)[1]]]


def read_shapes(p):
    """{part: [(name, points, triangles)]}, each one in the frame of the link that carries it: the links, what the wrist carries and the gripper, open, halfway and closed."""
    b = p["build"]
    J, world = read_urdf(REPO / b["urdf"]), read_world(REPO / b["world"], b["robot"])
    shapes = {k: world[k] for k in LINKS}
    for name, part in b["parts"].items():
        shapes[name] = read_file(**part) if "file" in part else [m for m in world[part["prim"].split("/")[0]] if f"/{part['prim']}/" in m[0]]
        assert shapes[name], f"{name}: nothing found at {part}"
    for t in b["tubes"]:
        shapes[t["name"]] = tube(t)
    grip, base = [], J["gripper_fix"][2]
    for angle in np.linspace(0.0, b["gripper_closed_rad"], 3):
        where = {"xarm_gripper_base_link": base}
        for parent, child, o, axis in (v for k, v in J.items() if k.endswith("knuckle_joint") or k.endswith("finger_joint") or k == "drive_joint"):
            R = np.eye(4)
            R[:3, :3] = rotation(angle * axis[0], 0, 0)
            where[child] = where[parent] @ o @ R if parent in where else None
        assert all(v is not None for v in where.values()), "the URDF lists a finger before the knuckle that carries it"
        grip += [(n, V @ T[:3, :3].T + T[:3, 3], F) for body, T in where.items() for n, V, F in world[body]]
    shapes["gripper"] = grip
    return shapes


def postures(seed, n, arm):
    lo, hi = np.maximum(arm.lower, -math.pi), np.minimum(arm.upper, math.pi)
    return np.random.default_rng(seed).uniform(lo, hi, (n, 5))


def _pairs_job(job):
    """Smallest distance of every pair over some random postures (m, up to ``reach``)."""
    path, seed, n, reach = job
    M = S.CollisionModel(path)
    best = {tuple(p): reach for p in M.pairs}
    often = dict.fromkeys(best, 0)
    for q in postures(seed, n, M.arm):
        for d, a, b, _ in M.near(q, reach):
            best[a, b] = min(best[a, b], d)
            often[a, b] += d < 0.5 * reach
    return best, often


def _turns_job(job):
    """Distance of the wrist to the last two links for one J4 and every J5."""
    path, j4, j5 = job
    M = S.CollisionModel(path)
    M.batches = [b for b in M.batches if b["i"] >= 3]
    return [M.distance([0, 0, 0, j4, t], 0.06)[0] for t in j5]


def _error_job(job):
    """Model minus mesh, in random postures where something is near: positive = the model believes there is more room than there is."""
    path, seed, n, dense, meshes = job
    M, out = S.CollisionModel(path), []
    scenes = {k: scene(v) for k, v in meshes.items()}
    for q in postures(seed, n, M.arm):
        T = M.arm.between(q)
        for d, a, b, _ in M.near(q, 0.05):
            if d > 0.002:
                X = T[M.link[a], M.link[b]]
                P = dense[b] @ X[:3, :3].T + X[:3, 3]
                v = M._value(M.fields[a], P)
                near = P[v < v.min() + 0.004]                              # one of these is the closest one; to the mesh itself, one by one
                out.append((a, b, d, d - float(scenes[a].compute_distance(o3d.core.Tensor(near.astype(np.float32)), nthreads=1).numpy().min())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("params")
    ap.add_argument("--out", default="")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--verbose", action="store_true", help="error against the meshes, pair by pair")
    a = ap.parse_args()
    t0, p = time.time(), yaml.safe_load(open(a.params))
    b, out = p["build"], Path(a.out or str(Path(a.params).with_suffix(".npz")))
    o3d.utility.random.seed(1)
    shapes, origins = read_shapes(p), np.array([read_urdf(REPO / b["urdf"])[f"joint{k}"][2] for k in range(1, 6)])
    link_of = {k: i for i, k in enumerate(LINKS)}
    link_of.update({k: 5 for k in shapes if k not in link_of})
    step, save, dense = float(b["grid_step_m"]), {"origins": origins}, {}
    fields, parts = LINKS[:5], LINKS[2:] + [k for k in shapes if k not in LINKS]
    for k in fields:
        V = np.concatenate([m[1] for m in shapes[k]])
        lo, hi = V.min(0) - PAD, V.max(0) + PAD
        n = np.ceil((hi - lo) / step).astype(int) + 1
        G = np.stack(np.meshgrid(*[lo[i] + step * np.arange(n[i]) for i in range(3)], indexing="ij"), -1).astype(np.float32)
        d = signed_grid(scene(shapes[k]), G, step)
        save["field/" + k], save["lo/" + k], save["box/" + k] = np.round(np.clip(d, -0.3, 0.3) / UNIT).astype(np.int16), lo, np.stack([V.min(0), V.max(0)])
    for k in parts:
        flat, sharp = surface(shapes[k], 60000)
        dense[k] = np.concatenate([flat, sharp])
        fine, edges = (0.009, 0.006) if k in LINKS or k == "gripper" else (0.005, 0.0025)            # what is mounted on the wrist is what gets close
        save["points/" + k] = np.concatenate([thin(flat, fine), thin(sharp, edges) if len(sharp) else sharp]).astype(np.float32)
    limits = p["distance"]["uncertainty_m"] * p["distance"]["safety_factor"] + p["distance"]["planning_extra_m"]
    meta = {"format": "xarm5_self_collision", "version": 1, "name": Path(a.params).stem, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "joint_lower_rad": b["joint_lower_rad"],
            "joint_upper_rad": b["joint_upper_rad"], "grid_step_m": step, "field_unit_m": UNIT, "fields": fields, "parts": parts, "link_of": link_of,
            "shapes_sha256": {k: hashlib.sha256(b"".join(V.astype(np.float32).tobytes() + F.tobytes() for _, V, F in v)).hexdigest()[:16] for k, v in shapes.items()},
            "pairs": [[f, k] for k in parts for f in fields if link_of[k] - link_of[f] >= 2 or (k not in LINKS and link_of[k] - link_of[f] == 1)]}
    meta["error_m"] = {}
    write = lambda: np.savez_compressed(out, meta=json.dumps(meta), **save)
    write()
    arm = S.CollisionModel(out).arm                                        # the closed-form kinematics must be that of the URDF
    for q in postures(0, 200, arm):
        T, f = arm.between(q)[0, 5], arm.forward(q)
        tool = [-math.sin(f[3]) * math.cos(q[0]), -math.sin(f[3]) * math.sin(q[0]), -math.cos(f[3])]                  # the URDF rounds its right angles to 1.5708
        assert np.allclose(T[:3, 3], f[:3], atol=2e-5) and np.allclose(T[:3, 2], tool, atol=2e-5), f"the kinematics is not that of this URDF: {T[:3, 2:]} against {f} {tool}"
    with ProcessPoolExecutor(a.jobs) as pool:
        R = list(pool.map(_pairs_job, [(str(out), 100 + k, 700, 0.06) for k in range(4 * a.jobs)]))
        least = {k: min(r[0][k] for r in R) for k in R[0][0]}
        worry = 1.4 * (p["distance"]["uncertainty_m"] * p["distance"]["safety_factor"] + p["distance"]["planning_extra_m"])
        meta["pairs"] = [list(k) for k in least if least[k] < worry]        # those that never get near the minimum only take time
        write()
        E = [x for r in pool.map(_error_job, [(str(out), 900 + k, 110, dense, {f: shapes[f] for f in fields}) for k in range(a.jobs)]) for x in r]
    over = np.array([e for *_, e in E])
    if a.verbose:
        for k in sorted({x[:2] for x in E}):
            e = 1000 * np.array([x[3] for x in E if x[:2] == k])
            print(f"  {k[0]:10s} {k[1]:13s} {len(e):5d} times near, model minus mesh (mm): {e.min():7.2f} {np.median(e):6.2f} {np.percentile(e, 99):6.2f} {e.max():6.2f}")
    meta["error_m"] = {f"{k[0]} - {k[1]}": round(max([0.0005] + [x[3] for x in E if x[:2] == k]), 5) for k in sorted({x[:2] for x in E})}
    meta["pairs_report_mm"] = {f"{k[0]} - {k[1]}": round(1000 * v, 1) for k, v in least.items()}
    write()
    cell = 2 * math.pi / 288
    meta["turns"] = {"j4_from_rad": b["joint_lower_rad"][3], "step_rad": cell}
    with ProcessPoolExecutor(a.jobs) as pool:
        j4 = np.arange(b["joint_lower_rad"][3], b["joint_upper_rad"][3] + cell, cell)
        save["turns"] = np.array(list(pool.map(_turns_job, [(str(out), v, np.arange(289) * cell - math.pi) for v in j4], chunksize=4))) * 1e3
    save["turns"] = save["turns"].astype(np.float32)
    write()
    M, minimum = S.CollisionModel(out), p["distance"]["uncertainty_m"] * p["distance"]["safety_factor"]
    turns = {}
    for name, room in (("minimum", minimum), ("demonstrations", limits)):
        ok = [M.distance([0, 0, -1.9, math.radians(50), math.radians(t)])[0] >= room for t in range(-180, 181)]
        lo, hi = 180, 180
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        while hi < 360 and ok[hi + 1]:
            hi += 1
        turns[name] = [lo - 180, hi - 180]
    # A box of J4 and J5 where no posture of the wrist is too close: the turns of J5 that are free for every J4 that the task needs. That is what the controller can be told
    need, free = np.radians(p["controller"]["j4_work_deg"]), save["turns"] * 1e-3 >= minimum
    ok, lo, hi = free[max(0, int(np.searchsorted(j4, need[0])) - 1):int(np.searchsorted(j4, need[1])) + 1].all(0), 144, 144
    assert ok[144], f"with this wrist, no turn of J5 keeps {1000 * minimum:.0f} mm for every J4 in {p['controller']['j4_work_deg']}: narrow it, or set_joint_range: false"
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < 288 and ok[hi + 1]:
        hi += 1
    low, high = list(b["joint_lower_rad"]), list(b["joint_upper_rad"])
    low[3], high[3], low[4], high[4] = float(need[0]), float(need[1]), lo * cell - math.pi, hi * cell - math.pi
    meta["safe_range_rad"] = [round(v, 5) for k in range(5) for v in (low[k], high[k])]
    gap = min((M.distance([0, 0, -1.9, math.radians(50), math.radians(t)]) for t in range(-180, 181)), key=lambda d: d[0])
    meta["last_joint_deg"], meta["design_gap_mm"] = turns, round(1000 * gap[0], 1)
    write()
    print(f"{out} | {out.stat().st_size / 1e6:.1f} MB | {time.time() - t0:.0f} s | {len(meta['pairs'])} pairs of {len(least)}; points: " + ", ".join(f"{k} {len(save['points/' + k])}" for k in parts))
    print(f"error against the meshes (mm): at most {1000 * over.max():.2f} on the unsafe side (the largest of each pair is subtracted from its distances), {-1000 * over.min():.2f} on the safe one; {len(E)} comparisons")
    print("pairs that never get close, left out (the least in random postures): " + (", ".join(f"{k[0]} - {k[1]} ({1000 * v:.0f} mm)" for k, v in least.items() if v >= worry) or "none"))
    print(f"the arm with its gripper down: the closest that two parts get just by turning the wrist is {meta['design_gap_mm']} mm ({gap[1]} - {gap[2]}); with {1000 * minimum:.0f} mm the last joint can turn from "
          f"{turns['minimum'][0]} to {turns['minimum'][1]} degrees, and in the demonstrations ({1000 * limits:.0f} mm), from {turns['demonstrations'][0]} to {turns['demonstrations'][1]}")
    print("for the control box: " + ", ".join(f"J{k + 1} {math.degrees(low[k]):.0f} to {math.degrees(high[k]):.0f}" for k in range(5)) + " degrees")


if __name__ == "__main__":
    main()
