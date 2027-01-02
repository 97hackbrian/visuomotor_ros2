#!/usr/bin/env python3
"""Where each tool lies in every demonstration of a plan, seen from above: its outline in the frame of the robot. It opens no simulator and records nothing (tool_places.sh runs it).

    python3 tools/sim/celda_xarm5/tool_places.py WORLD PLAN.json OUT.json

build_geometry_targets.py uses it (--tool-places) to rebuild in 3D only the tool that is asked for when there are several on the table. The outline is convex, as in the plan, which keeps them 3 cm apart:
no tool is inside the outline of another one. OUT comes from the scans, like the world: it does not go to git.
"""
import json
import math
import sys

import plan_catalogs as P


def main(world, plan, out):
    c, plan, sides = P.cell(world), json.load(open(plan)), [round(math.degrees(a)) for a in P.A72]
    res = {}
    for tool, rows in plan["catalogs"].items():
        for d in rows:
            q = {k: v for k, v in d["request"].items() if k != "others"}
            e = c["G"]["_episode"](**q)
            lying = [P.Lying(c, e)] + [P.Lying(c, c["G"]["_other"](e, o["tool"], xy=o["xy"], yaw=o["yaw"], rest_pose=o["rest_pose"])) for o in d["request"].get("others", [])]
            assert lying[0].tool == tool and all(abs(a - b) < 1e-3 for a, b in zip(lying[0].point, d["grasp_xyz_m"])), (tool, d["demo"], lying[0].point, d["grasp_xyz_m"])
            res[f"{tool}/{d['demo']}"] = {"asked": tool, "tools": {o.tool: {"at": [round(float(v), 4) for v in o.at], "rim": [round(float(v), 4) for v in o.rim], "table_m": round(float(o.table), 4),
                                                                             "height_m": round(float(o.height), 4)} for o in lying}}
    json.dump({"format": "tool_places", "sides_deg": sides, "demonstrations": res}, open(out, "w"))
    print(f"{len(res)} demonstrations, {sum(len(r['tools']) for r in res.values())} tools placed, in {out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
