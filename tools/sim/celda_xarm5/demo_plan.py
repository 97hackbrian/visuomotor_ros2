#!/usr/bin/env python3
"""The plan of a batch with its places, without Isaac's window and without recording: for each demonstration, what the recipe gives it, where its tool goes and which way it points, with the rules of the recorder.

    docker run --rm -u 1000:1000 -v "$PWD":/ros:ro -v <folder>:/out -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/sim/celda_xarm5/demo_plan.py \\
      tools/sim/celda_xarm5/demo_recipe.yaml /out/plan.json --demos 500                                                  (demo_catalog.sh does it)
"""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(REPO / "visuomotor_bringup/visuomotor_bringup")]
ap = argparse.ArgumentParser()
ap.add_argument("recipe")
ap.add_argument("out")
ap.add_argument("--demos", type=int, default=500)
ap.add_argument("--world", default=str(REPO / "isaac_worlds/celda_xarm5.usda"))


def setup(world, recipe):
    import check_clearance
    import demo_recipe
    from ensayo_numerico import PUENTE, Bridge, P
    G = check_clearance.node(world)                                           # the environment node of the world, which works without the simulator
    tools = {k.split("/")[-1]: v for k, v in G["_ENV"].c["tools"].items()}
    return G, tools, demo_recipe.load(recipe, G["_ENV"].p), Bridge(PUENTE, P["limites"], None), P


def place(job):
    """record_demos.pick, first attempt."""
    import demo_recipe
    import experts as E
    import numpy as np
    import pose_draw
    global WORLD_NOW
    world, recipe, d = job
    if "WORLD_NOW" not in globals():
        WORLD_NOW = setup(world, recipe)
    G, tools, r, bridge, P = WORLD_NOW
    z, rng, info = P["zona"], np.random.default_rng([r["seed"], d["demo"], 0]), tools[d["tool"]]
    u, x0, only = pose_draw.pose(r["seed"], sorted(r["tool"]).index(d["tool"]), d["turn"]), max(z["x_m"][0], info.get("x_min_m") or 0.0), info.get("robot_yaw_deg")
    for k in range(200):
        xy, yaw = [x0 + (z["x_m"][1] - x0) * u[0], z["y_m"][0] + (z["y_m"][1] - z["y_m"][0]) * u[1]], z["giro_deg"] * (2 * u[2] - 1)
        if only:
            yaw = (math.degrees(math.atan2(xy[1], xy[0])) + only[0] + only[1] * (2 * u[2] - 1) + 180) % 360 - 180
        q = {"seed": d["seed"], "scene": d["scene"], "conditions": demo_recipe.conditions(d), "tool": d["tool"], "xy": [round(v, 4) for v in xy], "yaw": round(yaw, 2),
             "raise_m": G["_ENV"].c["raise_m"] if d["table"] == "raised" else 0.0, "rest_pose": d["rest_pose"]}
        e = G["_episode"](**q)
        g, facing = E.meta(e.grasp), e.grasp["facing"]
        if G["_table_margin"](e) >= P["margen_mesa_m"] and not (facing and E.desvio(g, facing) > P["mira_desvio_max_deg"]) and bridge.reachable(g):
            G["_plan_covers"](e)
            if not e.misses:
                return {**d, "request": q, "redraws": k, "last_joint_deg": round((math.degrees(math.atan2(g[1], g[0]) - g[4]) + 180) % 360 - 180, 1), "grasp_xyz_m": e.grasp["xyz_m"]}
        u = rng.uniform(size=3)
    raise RuntimeError(f"demonstration {d['demo']}: 200 places in a row that do not work")


if __name__ == "__main__":
    a = ap.parse_args()
    import demo_recipe
    G, tools, r, *_ = setup(a.world, a.recipe)
    rows = demo_recipe.batch(r, a.demos, {t: len(v.get("rest_poses") or []) for t, v in tools.items()})
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) // 3)) as pool:
        L = list(pool.map(place, [(a.world, a.recipe, d) for d in rows], chunksize=8))
    Path(a.out).write_text(json.dumps({"recipe": r, "recipe_sha256": demo_recipe.fingerprint(r), "sides": {t: len(v.get("rest_poses") or []) or 1 for t, v in tools.items()}, "demonstrations": L}))
    print(f"{len(L)} demonstrations planned, recipe {demo_recipe.fingerprint(r)[:12]}; {sum(x['redraws'] > 0 for x in L)} needed another place than the first one drawn. Nothing was recorded.")
