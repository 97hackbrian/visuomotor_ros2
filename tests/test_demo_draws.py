"""What each simulated demonstration gets: one catalogue per tool with the exact percentages of the recipe, scenes with all the tools shared by two of them, and a place that is not tied to anything else."""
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
def made():
    return R.catalogs(R.load(), 400, REST)


@pytest.fixture(scope="module")
def rows(made):
    return [d for t in made[0].values() for d in t]


def count(rows, key):
    return dict(collections.Counter(d[key] for d in rows))


@pytest.mark.parametrize("tool", list(REST))
def test_every_catalogue_meets_the_percentages_exactly(made, tool):
    q = made[0][tool]
    assert len(q) == 400 and count(q, "tool") == {tool: 400} and [d["demo"] for d in q] == list(range(400))
    assert count(q, "tools_on_table") == {"one": 260, "all": 140} and count(q, "table") == {"low": 280, "raised": 120}
    real, out = ([d for d in q if d["scene"] == s] for s in ("real_table", "outdoor"))
    for half in (real, out):                                                   # all the tools on the table as often on the real one as outdoors
        assert len(half) == 200 and count(half, "tools_on_table") == {"one": 130, "all": 70}
    assert count(real, "lighting") == {"normal": 200} and all(count(real, f"aruco_{m}") == {"uncovered": 200} for m in (1, 2))      # the real table, clean
    for m in (1, 2):
        assert count(out, f"aruco_{m}") == {"uncovered": 120, "partial": 60, "covered": 20}
        assert count(out, f"aruco_{m}_cover") == {None: 120, "cloth": 36, "paper": 24, "leaves": 20}
    assert count(out, "lighting") == {"full_sun": 60, "sun_and_clouds": 30, "leaf_shadow": 50, "low_sun": 30, "overcast": 30}
    assert count(out, "leaves_on_tool") == {"none": 80, "one": 60, "several": 60} and count(out, "wind") == {"none": 60, "light": 80, "strong": 60}
    assert count(out, "dust") == {"absent": 100, "present": 100} and count(out, "branch") == {"absent": 140, "present": 60} and count(out, "passerby")["present"] == 35
    if REST[tool]:
        assert set(count(q, "rest_pose").values()) == {400 // REST[tool]}


def test_the_shared_scenes_are_recorded_for_two_tools(made):
    """The same scene, twice: only the tool that is asked for changes. Every pair of tools as often as any other, so nothing tells which one it is but the selector."""
    C, shared = made
    assert len(shared) == 350 and set(count(shared, "pair").values()) == {35} and len(count(shared, "pair")) == 10
    seen = collections.defaultdict(list)
    for t, q in C.items():
        for d in q:
            if d["tools_on_table"] == "all":
                seen[d["shared"]].append(d)
                assert d["twin"] != t and {t, d["twin"]} == set(shared[d["shared"]]["pair"]) and d["rest_pose"] == shared[d["shared"]]["rest_poses"][t]
        assert count([d for d in q if d["shared"] is not None], "twin") == {x: 35 for x in REST if x != t}
    same = [k for k in shared[0] if k not in ("pair", "rest_poses")]
    assert all(len(v) == 2 and all(v[0][k] == v[1][k] for k in same) for v in seen.values()) and len(seen) == 350
    for s in ("real_table", "outdoor"):
        assert sum(d["scene"] == s for d in shared) == 175
    for t, k in REST.items():                                                  # its faces, also when it is there without being asked for
        assert not k or max(c := count([{"f": d["rest_poses"][t]} for d in shared], "f").values()) - min(c) <= 3


@pytest.mark.parametrize("n", [1, 7, 20, 101, 333])
def test_any_number_of_demonstrations_gets_the_closest_counts(n):
    r = R.load()
    C, shared = R.catalogs(r, n, REST)
    assert all(len(q) == n for q in C.values()) and sum(d["shared"] is not None for q in C.values() for d in q) == 2 * len(shared)
    for q in C.values():
        assert len({d["seed"] for d in q}) == n and all(abs(count(q, k).get(o, 0) - p * n / 100) < (1.5 if k == "tools_on_table" else 1.01) for k in ("scene", "tools_on_table") for o, p in r[k].items())


def test_evenly_spread_along_the_catalogue(made):
    """Cut short, or shared between two computers, each part is still balanced."""
    for q in made[0].values():
        for part in (q[:288], q[288:], q[:200]):
            n = len(part) / 400
            assert abs(count(part, "tools_on_table")["all"] - 140 * n) <= 4 and abs(count(part, "table")["raised"] - 120 * n) <= 6 and abs(count(part, "scene")["outdoor"] - 200 * n) <= 8
        assert R.association(q) < 0.25


def test_no_environment_is_repeated_but_in_the_shared_scenes(rows, made):
    assert len({d["seed"] for d in rows}) == 5 * 260 + 350 and min(d["seed"] for d in rows) == 10000 and max(d["seed"] for d in rows) == 15349


def test_same_recipe_same_catalogues():
    a, b = R.catalogs(R.load(), 60, REST), R.catalogs(R.load(), 60, REST)
    assert a == b
    other = copy.deepcopy(RAW)
    other["seed"] = 20000
    assert R.catalogs(R.load(other), 60, REST) != a and R.fingerprint(R.load(other)) != R.fingerprint(R.load())
    assert R.fingerprint(R.load({**RAW, "tools": RAW["tools"][::-1], "table": dict(reversed(RAW["table"].items()))})) == R.fingerprint(R.load())


def test_changing_a_percentage_changes_just_that():
    other = copy.deepcopy(RAW)
    other["aruco"]["outdoor"], other["lighting"]["real_table"], other["tools_on_table"] = {"uncovered": 20, "partial": 30, "covered": 50}, {"normal": 50, "dim": 25, "bright": 25}, {"one": 100, "all": 0}
    C, shared = R.catalogs(R.load(other), 80, REST)
    assert not shared
    for q in C.values():
        out, real = ([d for d in q if d["scene"] == s] for s in ("outdoor", "real_table"))
        assert count(out, "aruco_1") == {"uncovered": 8, "partial": 12, "covered": 20} and len(out) == 40 and count(real, "lighting") == {"normal": 20, "dim": 10, "bright": 10}


@pytest.mark.parametrize("change, says", [({"table": {"low": 60, "raised": 30}}, "add up to 90"), ({"aruco": {**RAW["aruco"], "outdoor": {"libre": 100}}}, "unknown libre"),
                                          ({"aruco": {"uncovered": 100}}, "aruco.real_table: missing"), ({"tools": ["sickle", "sickle"]}, "twice"), ({"lluvia": {"si": 100}}, "unknown group lluvia"),
                                          ({"rest_pose": {"sickle": [50, 40]}}, "rest_pose.sickle")])
def test_a_wrong_recipe_says_what_is_wrong(change, says):
    with pytest.raises(ValueError, match=says):
        R.load({**RAW, **change})


def test_conditions_only_carry_what_applies(rows):
    for d in rows:
        c = R.conditions(d)
        assert (c["aruco"][0] == "uncovered") == (c["aruco_cover"][0] is None)
        assert ("wind" in c) == (d["scene"] == "outdoor")
        assert d["passerby"] is None or d["lighting"] in ("full_sun", "sun_and_clouds", "leaf_shadow")


def test_the_report_counts_what_was_recorded(made):
    q = made[0]["fruit_picker"]
    episode = lambda d: {"demo": d["demo"], "plan": d, "environment": {"tool": d["tool"], "scene": d["scene"], "raise_m": 0.104 if d["table"] == "raised" else 0.0, "rest_pose": d["rest_pose"],  # noqa: E731
                                                                     "others": [{}] * 4 if d["tools_on_table"] == "all" else [], "conditions": R.conditions(d)}}
    got = [R.from_episode(episode(d)) for d in q]
    assert got == [{k: d[k] for k in got[0]} for d in q]
    text = R.table(got, q)
    assert "different" not in text and "planned 140" in text


def test_the_place_covers_the_table_and_is_not_tied_to_the_environment(made):
    """Of the demonstrations with one tool; the others are placed by plan_catalogs.py (test_catalog_plan.py)."""
    draw, names = _draw(), sorted(REST)
    for k, t in enumerate(names):
        q = [d for d in made[0][t] if d["tools_on_table"] == "one"]
        U, env = np.array([pose_draw.pose(10000, k, d["turn"]) for d in q]), [draw(d["seed"]) for d in q]
        for d, name in enumerate(("x", "y", "yaw")):
            n = np.histogram(U[:, d], bins=10, range=(0, 1))[0]
            assert n.min() >= 20 and n.max() <= 32, f"{t}, {name}: {n}"
            for f in ("yaw", "elevation", "cloudiness", "table_r", "table_a", "tablecloth", "warmth", "wind"):
                assert abs(np.corrcoef(U[:, d], [e[f] for e in env])[0, 1]) < 0.20, f"{t}: {name} tied to {f}"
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
    plan = lambda n, raw=RAW: {"catalog": "sickle", "recipe": R.load(raw), "rest_poses": REST, "demonstrations": R.catalogs(R.load(raw), n, REST)[0]["sickle"]}  # noqa: E731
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
