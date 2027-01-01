#!/usr/bin/env python3
"""The places of the red shears for T7: where they were in six real trials (real_places.json), and the nine cells of the table of the real demonstrations (v8_cells.yaml), on both sides, with the blades away
from the robot; in the middle cell, also turned. Writes trials.json."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALM = {"seed": 810000, "scene": "real_table", "conditions": {"lighting": "normal", "aruco": ["uncovered", "uncovered"]}, "tool": "pruning_shears", "raise_m": 0.0}
AHEAD = {0: 0.0, 1: -54.5}                                                     # turn that leaves the blades pointing away from the robot, on each side
X, Y = (0.4525, 0.5515, 0.6505), (0.2247, -0.0055, -0.2359)                    # centres of the cells 1 to 9: like the keys of a telephone seen from the robot, 7 8 9 far away, and 1 4 7 on the left


def item(k, label, xy, turn, side, title=""):
    return {"id": k, "label": label, "title": title or label, "middle_xy_m": xy, "turn_deg": turn, "request": {**CALM, "rest_pose": side}}


real = json.loads((HERE / "real_places.json").read_text())
L = [item(int(t), f"as in real trial {t}", p["middle_xy_m"], p["turn_deg"], p["side"], f"Red shears where they were in the real trial {t}") | {"free": True} for t, p in real.items()]                     # those real trials went on after the model said it was done
L += [item(100 + 10 * side + cell, f"cell {cell}, side {side}", [X[(cell - 1) // 3], Y[(cell - 1) % 3]], AHEAD[side], side) for side in (0, 1) for cell in range(1, 10)]
L += [item(130 + k, f"cell 5, blades turned {t:+.0f}", [X[1], Y[1]], AHEAD[0] + t, 0) for k, t in enumerate((-90.0, -45.0, 45.0, 90.0))]
(HERE / "trials.json").write_text(json.dumps(L, indent=1))
print(len(L), "trials")
