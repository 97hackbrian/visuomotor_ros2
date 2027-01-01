#!/usr/bin/env python3
"""Some of the trials of run_today as positions for ros_policy_trials.sh (DECEMBER=1), with the place that the simulator gave to the tool. Writes ros_positions.json."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
L = [json.loads(x) for x in (HERE / "run_today/today/trials.jsonl").read_text().splitlines()]
trials = [{"id": r["id"], "cell": r["label"], "request": r["request"], "tool_xyz_m": r["tool_xyz_m"]} for r in L]
(HERE / "ros_positions.json").write_text(json.dumps({"note": "T7 with the red shears, from run_today", "trials": trials}, indent=1))
print(len(trials), "positions:", [t["id"] for t in trials])
