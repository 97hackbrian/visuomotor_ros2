"""The launcher of the recordings, without Docker and without recording: how the catalogues are shared between the two computers, and that what the recorder leaves reaches the repository once, checked and
whole (tools/sim/celda_xarm5/record_catalogs.sh). Its own lines, run on made-up files."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CELL = REPO / "tools/sim/celda_xarm5"
SCRIPT = (CELL / "record_catalogs.sh").read_text()
PLAN = REPO / "experiments/celda_xarm5/catalogs_v1/plan.json"


def bash(text):
    return subprocess.run(["bash", "-c", "set -euo pipefail\n" + text], capture_output=True, text=True)


def part(computer, count=400):
    line = re.search(r'^  PART="\$\(python3 .*$', SCRIPT, re.M).group(0)
    r = bash(f'HERE="{CELL}"; COMPUTER={computer}; COUNT={count}\n{line}\necho "$PART"')
    assert r.returncode == 0, r.stderr
    return tuple(map(int, r.stdout.strip().split(":")))


def test_the_two_computers_record_everything_once():
    names = list(yaml.safe_load((CELL / "grabacion_params.yaml").read_text())["computers"])
    for count in (400, 333, 10):
        ranges = [part(c, count) for c in names]
        assert ranges[0][0] == 0 and ranges[-1][1] == count and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])), ranges
    assert [part(c) for c in names] == [(0, 288), (288, 400)]


def leave(src, k, plan):
    """What demo_writer.py leaves for one demonstration, with made-up contents."""
    d = plan["catalogs"]["sickle"][k]
    data = f"demonstration {k}".encode()
    (src / f"episode_{k:05d}.npz").write_bytes(data)
    (src / f"episode_{k:05d}.sha256").write_text(f"{hashlib.sha256(data).hexdigest()}  episode_{k:05d}.npz\n")
    q = d["request"]
    (src / f"episode_{k:05d}.json").write_text(json.dumps({"demo": d["demo"], "plan": d, "environment": {**{x: q[x] for x in ("tool", "scene", "raise_m", "rest_pose", "conditions")}, "others": q.get("others", [])}}))


def test_what_is_recorded_arrives_once_and_checked(tmp_path):
    src, dst, plan = tmp_path / "way_station", tmp_path / "repository", json.loads(PLAN.read_text())
    src.mkdir()
    dst.mkdir()
    (src / "batch.json").write_text(json.dumps({"catalog": "sickle", **{k: plan[k] for k in ("recipe", "recipe_sha256")}, "demonstrations": plan["catalogs"]["sickle"]}))
    for k in range(3):
        leave(src, k, plan)
    functions = SCRIPT[SCRIPT.index("count() {"):SCRIPT.index("finish() {")]
    run = lambda: bash(f'SRC="{src}"; DST="{dst}"\n{functions}\ncollect; count')  # noqa: E731
    r = run()
    assert r.returncode == 0 and r.stdout.strip() == "3", r.stderr
    assert sorted(f.suffix for f in dst.glob("episode_*")) == sorted([".npz", ".json", ".sha256"] * 3) and not list(src.glob("*.npz"))
    assert all(f.stat().st_size == 0 for f in src.glob("episode_*.json"))        # the mark that it is done: nobody records it again
    report = subprocess.run([sys.executable, str(CELL / "demo_recipe.py"), "--report", str(dst)], capture_output=True, text=True)
    assert "sickle: 3 recorded of 400" in report.stdout and "different" not in report.stdout, report.stdout + report.stderr
    leave(src, 3, plan)                                                        # one that got damaged on the way is not taken for good
    (src / "episode_00003.npz").write_bytes(b"cut short")
    assert run().returncode != 0 or not (dst / "episode_00003.json").exists()
    assert not (dst / "episode_00003.json").exists() and (src / "episode_00003.json").stat().st_size
    for f in dst.glob("episode_00000.*"):                                      # moved to the other computer: it does not come back empty
        f.unlink()
    (src / "episode_00003.json").unlink()
    assert run().stdout.strip() == "2"


def test_it_says_what_is_wrong_before_opening_anything(tmp_path):
    r = subprocess.run(["bash", str(CELL / "record_catalogs.sh"), str(tmp_path)], capture_output=True, text=True)
    assert r.returncode and "make it with plan_catalogs.sh" in r.stdout
    r = subprocess.run(["bash", str(CELL / "record_catalogs.sh"), str(PLAN.parent), "saw"], capture_output=True, text=True)
    assert r.returncode and "no catalogue saw" in r.stdout
    r = subprocess.run(["bash", str(CELL / "record_catalogs.sh"), str(PLAN.parent), "sickle"], capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "PART": "10:900"})
    assert r.returncode and "wrong PART" in r.stdout
