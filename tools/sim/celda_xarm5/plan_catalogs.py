#!/usr/bin/env python3
"""The plan of the catalogues and the positions of the evaluations: where every tool goes in every demonstration. It records nothing and does not open Isaac (plan_catalogs.sh runs it).

    plan_catalogs.py WORLD demos      OUT.json [--per-tool 400] [--recipe demo_recipe.yaml]
    plan_catalogs.py WORLD evaluation OUT_DIR  [--per-cell 10] [--seed 730000]                       all_tools.json and one_tool.json

What each demonstration gets is decided by demo_recipe.py, and ``scene_sha`` sums up how its scene has to come out, to the last leaf: the recorder checks it on every computer. Here, with the rules of the recorder and the script that the world carries, each one gets its place: the recorder and the evaluator, on any
computer, only follow the file. With all the tools on the table (``grabacion_params.yaml``, ``several_tools``):
  - two of them are where the arm can take them, seen whole from HOME3, and the gripper and the camera come down to each one without touching any other;
  - the rest lie anywhere on the table and in view (with the table raised, half of each at least: the camera is closer);
  - papers, cloths, leaves and the branch fit without going through anything.
If a scene does not meet this, all its places are drawn again: the percentages never change. The two evaluations are paired: the same scenes, with the five tools and with only the one to be taken.
"""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "visuomotor_bringup/visuomotor_bringup")]
import demo_recipe  # noqa: E402

A72 = np.radians(np.arange(0, 360, 5))
AROUND = np.stack([np.cos(A72), np.sin(A72)], 1)
C = {}


def cell(world):
    """What the places depend on, once per process: the environment node of the world, which works without the simulator, the limits of the bridge and the expert."""
    if not C:
        import check_clearance
        import experts as E
        import pose_draw
        from ensayo_numerico import PUENTE, Bridge, P
        from simulated_bridge import flange
        G = check_clearance.node(world)
        bridge = Bridge(PUENTE, P["limites"], None)
        C.update(G=G, E=E, P=P, M=P["several_tools"], draw=pose_draw.pose, robot=check_clearance, bridge=bridge, home=flange(bridge.home), tools={k.split("/")[-1]: v for k, v in G["_ENV"].c["tools"].items()})
    return C


def faces(c):
    return {t: len(v.get("rest_poses") or []) for t, v in c["tools"].items()}


def where(c, tool, u):
    """Place and yaw of a tool that the robot goes to, from three numbers in [0, 1)."""
    z, info = c["P"]["zona"], c["tools"][tool]
    x0, only = max(z["x_m"][0], info.get("x_min_m") or 0.0), info.get("robot_yaw_deg")
    xy, yaw = [x0 + (z["x_m"][1] - x0) * u[0], z["y_m"][0] + (z["y_m"][1] - z["y_m"][0]) * u[1]], z["giro_deg"] * (2 * u[2] - 1)
    if only:                                                                   # it can only be held from one side: yaw with respect to the line from the robot to the tool
        yaw = (math.degrees(math.atan2(xy[1], xy[0])) + only[0] + only[1] * (2 * u[2] - 1) + 180) % 360 - 180
    return {"xy": [round(float(v), 4) for v in xy], "yaw": round(float(yaw), 2)}


def taken(c, e):
    """The pose in which the gripper closes on the tool of ``e``, if the arm can take it there; otherwise None."""
    g, facing = c["E"].meta(e.grasp), e.grasp["facing"]
    ok = c["G"]["_table_margin"](e) >= c["P"]["margen_mesa_m"] and not (facing and c["E"].desvio(g, facing) > c["P"]["mira_desvio_max_deg"]) and c["bridge"].reachable(g)
    return g if ok else None


def last_joint(g):
    """Degrees of the last joint when the gripper closes: which way the tool points, as the robot sees it."""
    return round((math.degrees(math.atan2(g[1], g[0]) - g[4]) + 180) % 360 - 180, 1)


def asked(c, d):
    return {"seed": d["seed"], "scene": d["scene"], "conditions": demo_recipe.conditions(d), "raise_m": c["G"]["_ENV"].c["raise_m"] if d["table"] == "raised" else 0.0}


# ------------------------------------------------------------------------------------------------------------------- one tool on the table
def place_one(job):
    """record_demos.pick, first attempt: the place of pose_draw.py, and random ones if it does not do."""
    world, seed, k, d = job
    c, rng = cell(world), np.random.default_rng([seed, k, d["demo"], 0])
    u = c["draw"](seed, k, d["turn"])
    for n in range(300):
        q = {**asked(c, d), "tool": d["tool"], **where(c, d["tool"], u), "rest_pose": d["rest_pose"]}
        e = c["G"]["_episode"](**q)
        if (g := taken(c, e)) is not None:
            c["G"]["_plan_covers"](e)
            if not e.misses:
                return {**d, "request": q, "redraws": n, "grasp_xyz_m": e.grasp["xyz_m"], "last_joint_deg": last_joint(g), "scene_sha": e.scene_sha}
        u = rng.uniform(size=3)
    raise RuntimeError(f"{d['tool']}, demonstration {d['demo']}: 300 places in a row that do not work")


# ------------------------------------------------------------------------------------------------------------------- all the tools on the table
class Lying:
    """A tool on the table, seen from above: its outline (the 72 support distances of build_cell.footprint) and its height."""

    def __init__(self, c, e):
        self.tool, self.at, self.turn, self.reach = e.tool.split("/")[-1], np.array(c["G"]["_carry"](e)(e.pose_xy)), e.pose_yaw + e.table_yaw, np.asarray(e.b["footprint"])
        self.table, self.point = e.grasp["table_m"], np.array(e.grasp["xyz_m"])
        if (e.tool, e.rest_pose) not in c:
            c[e.tool, e.rest_pose] = float(c["G"]["read_roof"](e.b["roof"]).max())
        self.height = c[e.tool, e.rest_pose]
        self.rim, self.back = self.support(A72), self.support(A72 + math.pi)

    def support(self, a):
        x = (np.degrees(a) - self.turn) / 5 % 72
        k = np.floor(x).astype(int)
        return np.maximum(self.reach[k % 72], self.reach[(k + 1) % 72])

    def gap(self, other):
        """Metres between the outlines of the two (negative: they overlap)."""
        return float((AROUND @ (other.at - self.at) - self.rim - other.back).max())

    def far(self, P):
        """Metres between points in space (n, 3) and the tool, taken as a block as tall as its highest point."""
        return np.hypot(((P[:, :2] - self.at) @ AROUND.T - self.rim).max(1).clip(0), (P[:, 2] - self.table - self.height).clip(0))

    def in_view(self, c):
        """Part of the outline that the network sees from HOME3: the middle 224 of 256 pixels."""
        u, v, _ = np.array([c["E"].view(c["home"], [*p, self.table + self.height / 2]) for p in self.at + 0.85 * self.rim[:, None] * AROUND])[..., 0].T
        return float(((u > 40) & (u < 600) & (v > 30) & (v < 450)).mean())


def shapes(c, q):
    """Points along the open gripper and the camera with the flange at ``q``, and the radius of each (m). Generous: cylinders of 7 and 5 cm."""
    from simulated_bridge import quat_of
    import xarm5_interface as I
    f, R, cam, t = np.array(q[:3]), np.array(I.quat_to_matrix(quat_of(q))), c["E"].CAM, np.linspace(0, 1, 5)[:, None]
    return np.concatenate([f + t * (R @ [0, 0, 0.165]), f + R @ (cam * [1, 1, 0]) + t * (R @ (cam * [0, 0, 1]))]), np.repeat([0.07, 0.05], 5)


def way_clear(c, goal, tool, others):
    """The smallest gap between the open gripper or the camera and the other tools, all the way down to ``goal`` (m)."""
    room = lambda q: min(float((o.far(P) - r).min()) for P, r in [shapes(c, q)] for o in others)  # noqa: E731
    best, cmd, expert = room(goal), c["home"].copy(), c["E"].EXPERTS["campo"]()
    for k in range(400 if best >= c["M"]["way_clearance_m"] else 0):           # where it closes, first: it is the tightest place
        cmd, done = expert.step(cmd, goal, tool.point)
        if k % 5 == 0 or done:
            best = min(best, room(cmd))
        if done or best < c["M"]["way_clearance_m"]:
            break
    return best


def anywhere(c, tool, footprint, u):
    """Any place on the table with the whole tool on it, and any yaw, from three numbers in [0, 1). None if it does not fit with that yaw."""
    G, yaw = c["G"], 360 * float(u[2]) - 180
    (lx, ly, g), mid, m = G["_ENV"].c["table_sides"], np.array(G["_ENV"].c["table_center"]), c["P"]["margen_mesa_m"] + 1e-3
    k = [(deg - yaw + g) / 5 for deg in (0, 90, 180, 270)]
    r = [max(footprint[math.floor(x) % 72], footprint[math.ceil(x) % 72]) + m for x in k]
    x, y = (-s / 2 + r[i + 2] + v * (s - r[i] - r[i + 2]) for i, s, v in ((0, lx, u[0]), (1, ly, u[1])))
    g = math.radians(g)
    return None if r[0] + r[2] > lx or r[1] + r[3] > ly else {"xy": [round(float(v), 4) for v in mid + [x * math.cos(g) - y * math.sin(g), x * math.sin(g) + y * math.cos(g)]], "yaw": round(yaw, 2)}


def first_ones(shared, rng):
    """In each scene, which of the two tools within reach is placed first, and in which of the 8 parts of the reach (near or far, by 4 across), in turns. What fits most easily would otherwise leave some
    parts nearly empty: near the robot and in the middle, 2 sickles out of 140."""
    turn, parts, out = dict.fromkeys(shared[0]["rest_poses"], 0), {}, []
    for d in shared:
        t = min(d["pair"], key=lambda t: (turn[t], rng.random()))
        if turn[t] % 8 == 0:
            parts[t] = rng.permutation(8)
        out.append((t, int(parts[t][turn[t] % 8])))
        turn[t] += 1
    return out


def place_all(job):
    """A scene with all the tools: the two of ``pair`` within reach, and the rest around. The same one for both."""
    world, seed, d, alone_too, (first, part) = job
    c, G = cell(world), cell(world)["G"]
    M, base, branch = c["M"], asked(c, d), d.get("branch") == "present"
    order = [first, *(t for t in d["pair"] if t != first), *sorted((t for t in d["rest_poses"] if t not in d["pair"]), key=lambda t: -max(c["tools"][t]["footprint"]))]      # the largest first: they are the hardest to fit
    table = G["_episode"](**base, tool=order[0], xy=[0.55, 0.0], yaw=0.0, rest_pose=d["rest_poses"][order[0]])                            # where this demonstration has the table
    hidden = [np.mean([G["_carry"](table)(v) for v in S], 0) for S, state in zip(G["_ENV"].c["aruco_corners"], base["conditions"]["aruco"]) if state != "uncovered"]
    for n in range(6000):
        rng, L, ask, goals = np.random.default_rng([seed, 7, d["shared"], n]), [], {}, {}
        for t in order:
            mine = t in d["pair"]
            for _ in range(60):
                u = rng.uniform(size=3)
                if t == first and n < 600:                                     # if that part does not do with these tools, any other
                    u[:2] = (part // 4 + u[0]) / 2, (part % 4 + u[1]) / 4
                at = where(c, t, u) if mine else anywhere(c, t, G["_at_rest"](c["tools"][t], d["rest_poses"][t])["footprint"], u)
                if at is None or mine and branch and L and at["xy"][1] * ask[order[0]]["xy"][1] < 0:              # with a branch, the two on the same side: it hangs on the other
                    continue
                e = G["_other"](table, t, **at, rest_pose=d["rest_poses"][t])
                if G["_table_margin"](e) < c["P"]["margen_mesa_m"]:
                    continue
                o = Lying(c, e)
                if any(o.gap(x) < M["gap_m"] for x in L) or hidden and (o.far(np.c_[hidden, np.full(len(hidden), o.table)]) < 0.07).any():      # room for what goes over the ArUco
                    continue
                if o.in_view(c) < (M["in_view"] if mine else M["others_in_view"][d["table"]]):
                    continue
                if mine:
                    goals[t] = taken(c, e)
                    if goals[t] is None:
                        continue
                L.append(o)
                ask[t] = {"tool": t, **at, "rest_pose": d["rest_poses"][t]}
                break
            else:
                break
        if len(L) < len(order) or min(way_clear(c, goals[o.tool], o, [x for x in L if x is not o]) for o in L[:2]) < M["way_clearance_m"]:
            continue
        both, fits = [], True
        for t, twin in (d["pair"], d["pair"][::-1]):
            q = {**base, **ask[t], "others": [{**ask[x], "reach": x == twin} for x in sorted(ask) if x != t]}
            for w in ({k: v for k, v in q.items() if k != "others"}, q) if alone_too else (q,):
                e = G["_episode"](**w)
                G["_plan_covers"](e)
                fits = fits and not e.misses
            both.append({"request": q, "grasp_xyz_m": e.grasp["xyz_m"], "last_joint_deg": last_joint(goals[t]), "scene_sha": e.scene_sha})
            if not fits:
                break
        if fits:
            return {"shared": d["shared"], "redraws": n, "by_tool": dict(zip(d["pair"], both)), "in_view": {o.tool: round(o.in_view(c), 2) for o in L},
                    "nearest": min(L, key=lambda o: float(np.hypot(*o.at))).tool}
    raise RuntimeError(f"scene {d['shared']} ({d['pair']}, {d['scene']}, {d['table']}): 6000 draws that do not work")


# ------------------------------------------------------------------------------------------------------------------- the two files
def write(path, head, rows_key, rows):
    """One row per line: easy to compare between versions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = lambda x: json.dumps(x, ensure_ascii=False)  # noqa: E731
    body = (",\n".join(f" {text(t)}: [\n" + ",\n".join("  " + text(x) for x in v) + "\n ]" for t, v in rows.items()) if isinstance(rows, dict) else ",\n".join("  " + text(x) for x in rows))
    a, b = "{}" if isinstance(rows, dict) else "[]"
    path.write_text("{\n" + "".join(f"{text(k)}: {text(v)},\n" for k, v in head.items()) + f"{text(rows_key)}: {a}\n{body}\n{b}\n" + "}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("world")
    ap.add_argument("what", choices=["demos", "evaluation"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--recipe", default=str(HERE / "demo_recipe.yaml"))
    ap.add_argument("--per-tool", type=int, default=400)
    ap.add_argument("--per-cell", type=int, default=10, help="evaluation: trials per tool, scene and height of the table")
    ap.add_argument("--seed", type=int, default=730000, help="evaluation: first environment seed")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) * 2 // 3))
    a = ap.parse_args()
    c = cell(a.world)
    r = demo_recipe.load(a.recipe, c["G"]["_ENV"].p)
    head = lambda r: {"recipe": r, "recipe_sha256": demo_recipe.fingerprint(r), "rest_poses": faces(c), "rules": {k: c["P"][k] for k in ("zona", "margen_mesa_m", "mira_desvio_max_deg", "several_tools")}}  # noqa: E731
    with ProcessPoolExecutor(a.jobs) as pool:
        if a.what == "demos":
            rows, shared = demo_recipe.catalogs(r, a.per_tool, faces(c))
            S = list(pool.map(place_all, [(a.world, r["seed"], d, False, f) for d, f in zip(shared, first_ones(shared, np.random.default_rng([r["seed"], 8])))], chunksize=2))
            one = iter(pool.map(place_one, [(a.world, r["seed"], k, d) for k, t in enumerate(r["tools"]) for d in rows[t] if d["tools_on_table"] == "one"], chunksize=8))
            out = {t: [next(one) if d["tools_on_table"] == "one" else {**d, **S[d["shared"]]["by_tool"][t], "redraws": S[d["shared"]]["redraws"]} for d in rows[t]] for t in r["tools"]}
            write(a.out, {"format": "demonstration_catalogs", "version": 1, "per_tool": a.per_tool, **head(r)}, "catalogs", out)
            print(f"{len(out)} catalogues of {a.per_tool} -> {a.out}")
        else:
            r["seed"] = a.seed
            n, half = 4 * a.per_cell, {"low": 50, "raised": 50}
            best = min((demo_recipe._shared(r, n, faces(c), np.random.default_rng([a.seed, k]), {"real_table": 50, "outdoor": 50}, half) for k in range(40)), key=demo_recipe.association)
            for d in best:
                d["seed"] = a.seed + d["shared"]
            S = list(pool.map(place_all, [(a.world, a.seed, d, True, f) for d, f in zip(best, first_ones(best, np.random.default_rng([a.seed, 8])))], chunksize=1))
            T = [{"id": 2 * d["shared"] + k, "cell": f"{t}|{d['scene']}|{d['table']}", "request": s["by_tool"][t]["request"], "plan": {"demo": 2 * d["shared"] + k, **demo_recipe._seen_from(d, t)}}
                 for d, s in zip(best, S) for k, t in enumerate(d["pair"])]
            cells = {x: sum(t["cell"] == x for t in T) for x in {t["cell"] for t in T}}
            assert len(cells) == 4 * len(r["tools"]) and set(cells.values()) == {a.per_cell}, cells
            meta = {"format": "cell_evaluation_positions", "version": 3, "per_cell": a.per_cell, **head(r)}
            alone = [{**t, "request": {k: v for k, v in t["request"].items() if k != "others"}, "plan": {**t["plan"], "tools_on_table": "one"}} for t in T]
            for name, rows, note in (("all_tools", T, "All the tools on the table: the robot has to go to the one it is asked for. Trials 2k and 2k + 1 are the same scene, asking for each of the two within reach."),
                                     ("one_tool", alone, "The same trials of all_tools.json with only the tool it is asked for: paired by id.")):
                assert not (a.out / f"{name}.json").exists(), f"{a.out}/{name}.json exists: the positions of an evaluation are never rewritten"
                write(a.out / f"{name}.json", {**meta, "note": note}, "trials", rows)
            print(f"{len(T)} trials in {len(cells)} cells, with all the tools and with one -> {a.out}")
    near = np.mean([s["nearest"] in d["pair"] for s, d in zip(S, shared if a.what == "demos" else best)])
    again = np.array([s["redraws"] for s in S])
    print(f"{len(S)} scenes with all the tools; draws of the whole scene: median {np.median(again):.0f}, 95 % {np.percentile(again, 95):.0f}, most {again.max()}; the tool closest to the robot is one of the two within reach in {near:.0%}, "
          f"so going to the closest one would be right in {near / 2:.0%}; part of the other tools in view: median {np.median([v for s in S for v in s['in_view'].values()]):.0%}, least {min(v for s in S for v in s['in_view'].values()):.0%}")
    print("Nothing was recorded.")


if __name__ == "__main__":
    main()
