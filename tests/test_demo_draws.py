"""What each simulated demonstration gets: the exact percentages of the recipe, spread evenly, and a place on the table that is not tied to anything else."""
import collections
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

CELL = Path(__file__).resolve().parents[1] / "tools/sim/celda_xarm5"


def _module(name):
    spec = importlib.util.spec_from_file_location(name, CELL / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


R, pose_draw = _module("demo_recipe"), _module("pose_draw")
RAW = yaml.safe_load((CELL / "demo_recipe.yaml").read_text())
REST = {"pruning_shears": 2, "fruit_shears": 2, "fruit_picker": 4, "sprayer": 0, "sickle": 2}


def _draw():
    """``_draw`` of the environment node, without importing the whole file (it needs USD)."""
    text = (CELL / "environment_node.py").read_text()
    ns = {"np": np}
    exec(text[text.index("_DIMS = "):text.index('A = "/World/Environment"')] + text[text.index("def _draw"):text.index("def _between")], ns)  # noqa: S102
    return ns["_draw"]


@pytest.fixture(scope="module")
def batch():
    return R.batch(R.load(), 500, REST)


def count(rows, key):
    return dict(collections.Counter(d[key] for d in rows))


def test_the_percentages_are_exact(batch):
    assert count(batch, "tool") == dict.fromkeys(REST, 100)
    assert count(batch, "scene") == {"real_table": 250, "outdoor": 250} and count(batch, "table") == {"low": 350, "raised": 150}
    for m in (1, 2):
        assert count(batch, f"aruco_{m}") == {"uncovered": 300, "partial": 150, "covered": 50}
    out = [d for d in batch if d["scene"] == "outdoor"]
    assert count(out, "lighting") == {"full_sun": 75, "sun_and_clouds": 38, "leaf_shadow": 63, "low_sun": 37, "overcast": 37}
    assert count(out, "leaves_on_tool") == {"none": 100, "one": 75, "several": 75} and count(out, "wind") == {"none": 75, "light": 100, "strong": 75}
    assert count(out, "dust") == {"absent": 125, "present": 125} and count(out, "branch") == {"absent": 175, "present": 75}


@pytest.mark.parametrize("n", [1, 7, 20, 101, 333])
def test_any_number_of_demonstrations_gets_the_closest_counts(n):
    rows, r = R.batch(R.load(), n, REST), R.load()
    assert len(rows) == n and len({d["seed"] for d in rows}) == n
    for k in ("tool", "scene", "table"):
        assert all(abs(count(rows, k).get(o, 0) - p * n / 100) < 1 for o, p in r[k].items())


def test_evenly_spread_among_tools_halves_and_the_rest(batch):
    """Every tool sees the same environments, and a batch cut in half is still balanced."""
    for t in REST:
        q = [d for d in batch if d["tool"] == t]
        assert count(q, "scene") == {"real_table": 50, "outdoor": 50} and count(q, "table") == {"low": 70, "raised": 30}
        assert abs(count(q, "aruco_1")["covered"] - 10) <= 1 and abs(count(q, "aruco_2")["partial"] - 30) <= 2
        assert abs(sum(d["lighting"] == "full_sun" for d in q) - 15) <= 1
        if REST[t]:
            assert max(count(q, "rest_pose").values()) - min(count(q, "rest_pose").values()) <= 2
    for half in (batch[:250], batch[250:]):
        assert count(half, "tool") == dict.fromkeys(REST, 50) and abs(count(half, "scene")["outdoor"] - 125) <= 4 and abs(count(half, "aruco_1")["covered"] - 25) <= 5
    assert R.association(batch) < 0.25


def test_same_recipe_same_batch():
    a, b = R.batch(R.load(), 120, REST), R.batch(R.load(), 120, REST)
    assert a == b
    other = copy.deepcopy(RAW)
    other["seed"] = 20000
    assert R.batch(R.load(other), 120, REST) != a and R.fingerprint(R.load(other)) != R.fingerprint(R.load())
    assert R.fingerprint(R.load({**RAW, "tool": dict(reversed(RAW["tool"].items()))})) == R.fingerprint(R.load())


def test_changing_a_percentage_changes_just_that():
    other = copy.deepcopy(RAW)
    other["aruco"], other["lighting"]["real_table"] = {"uncovered": 20, "partial": 30, "covered": 50}, {"normal": 50, "dim": 25, "bright": 25}
    rows = R.batch(R.load(other), 200, REST)
    assert count(rows, "aruco_1") == {"uncovered": 40, "partial": 60, "covered": 100} and count(rows, "scene") == {"real_table": 100, "outdoor": 100}
    assert count([d for d in rows if d["scene"] == "real_table"], "lighting") == {"normal": 50, "dim": 25, "bright": 25}


@pytest.mark.parametrize("change, says", [({"aruco": {"uncovered": 60, "partial": 30}}, "add up to 90"), ({"aruco": {"libre": 100}}, "unknown libre"), ({"lluvia": {"si": 100}}, "unknown group lluvia"),
                                          ({"rest_pose": {"sickle": [50, 40]}}, "rest_pose.sickle")])
def test_a_wrong_recipe_says_what_is_wrong(change, says):
    with pytest.raises(ValueError, match=says):
        R.load({**RAW, **change})


def test_conditions_only_carry_what_applies(batch):
    for d in batch:
        c = R.conditions(d)
        assert (c["aruco"][0] == "uncovered") == (c["aruco_cover"][0] is None)
        assert ("wind" in c) == (d["scene"] == "outdoor")
        assert d["passerby"] is None or d["lighting"] in ("full_sun", "sun_and_clouds", "leaf_shadow")


def test_the_report_counts_what_was_recorded(batch):
    episode = lambda d: {"demo": d["demo"], "plan": d, "environment": {"tool": d["tool"], "scene": d["scene"], "raise_m": 0.104 if d["table"] == "raised" else 0.0, "rest_pose": d["rest_pose"],  # noqa: E731
                                                                     "conditions": R.conditions(d)}}
    got = [R.from_episode(episode(d)) for d in batch]
    assert got == [{k: d[k] for k in got[0]} for d in batch]
    text = R.table(got, batch)
    assert "different" not in text and "planned 50" in text


def test_the_place_covers_the_table_and_is_not_tied_to_the_environment(batch):
    draw, names = _draw(), sorted(REST)
    for k, t in enumerate(names):
        q = [d for d in batch if d["tool"] == t]
        U, env = np.array([pose_draw.pose(10000, k, d["turn"]) for d in q]), [draw(d["seed"]) for d in q]
        for d, name in enumerate(("x", "y", "yaw")):
            n = np.histogram(U[:, d], bins=10, range=(0, 1))[0]
            assert n.min() >= 7 and n.max() <= 13, f"{t}, {name}: {n}"
            for f in ("yaw", "elevation", "cloudiness", "table_r", "table_a", "tablecloth", "warmth", "wind"):
                assert abs(np.corrcoef(U[:, d], [e[f] for e in env])[0, 1]) < 0.30, f"{t}: {name} tied to {f}"
            for key in ("scene", "table", "aruco_1", "aruco_2"):
                m = [U[[x[key] == o for x in q], d].mean() for o in {x[key] for x in q} if sum(x[key] == o for x in q) >= 20]
                assert np.ptp(m) < 0.20, f"{t}: {name} differs by {key}: {m}"


def test_a_folder_keeps_a_single_batch(tmp_path):
    """The recorder writes the plan next to the data once, whichever simulator gets there first, and refuses to go on with another recipe. Its own lines, run without Isaac."""
    import json
    import os
    import types
    text = (CELL / "record_demos.py").read_text()
    lines = text[text.index("if not a.rehearsal and not a.compare:"):text.index("WORLD_SHA, WORLD_FULL = ")]
    plan = lambda n, raw=RAW: {"recipe": R.load(raw), "rest_poses": REST, "demonstrations": R.batch(R.load(raw), n, REST)}  # noqa: E731
    run = lambda p, **k: exec(lines, {"json": json, "os": os, "sys": sys, "out": tmp_path, "PLAN": p, "a": types.SimpleNamespace(**{"rehearsal": False, "compare": False, **k})})  # noqa: S102, E731
    run(plan(20), rehearsal=True)
    assert not list(tmp_path.iterdir())                                         # a rehearsal leaves nothing
    run(plan(20))
    run(plan(20))                                                              # the second simulator, or the same command again
    assert [f.name for f in tmp_path.iterdir()] == ["batch.json"]
    for other in (plan(21), plan(20, {**RAW, "table": {"low": 50, "raised": 50}})):
        with pytest.raises(SystemExit, match="another batch"):
            run(other)
    assert len(json.loads((tmp_path / "batch.json").read_text())["demonstrations"]) == 20 and len(list(tmp_path.iterdir())) == 1
