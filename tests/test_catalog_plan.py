"""The plan that the recorder follows and the positions of the evaluations (experiments/celda_xarm5/catalogs_v1, evaluation_v11 and evaluation_v11_b): they say what the recipe asks for, and nothing but the selector tells
which tool is asked for in a shared scene."""
import collections
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
CELL, EXP = REPO / "tools/sim/celda_xarm5", REPO / "experiments/celda_xarm5"
spec = importlib.util.spec_from_file_location("demo_recipe", CELL / "demo_recipe.py")
R = importlib.util.module_from_spec(spec)
sys.modules["demo_recipe"] = R
spec.loader.exec_module(R)
TOOLS = ["fruit_picker", "fruit_shears", "pruning_shears", "sickle", "sprayer"]


@pytest.fixture(scope="module")
def plan():
    return json.loads((EXP / "catalogs_v1/plan.json").read_text())


@pytest.fixture(scope="module", params=["evaluation_v11", "evaluation_v11_b"])
def sets(request):
    return {"name": request.param, **{k: json.loads((EXP / f"{request.param}/{k}.json").read_text()) for k in ("all_tools", "one_tool")}}


def table(q):
    """What lies on the table, whichever tool is asked for."""
    return {t["tool"]: (*t["xy"], t["yaw"], t["rest_pose"]) for t in [q, *q.get("others", [])]}


def test_the_plan_is_the_one_of_the_recipe(plan):
    r = R.load()
    assert plan["recipe_sha256"] == R.fingerprint(r), "demo_recipe.yaml changed: make the plan again, in another folder if something was recorded"
    C, _ = R.catalogs(r, plan["per_tool"], plan["rest_poses"])
    assert sorted(plan["catalogs"]) == TOOLS
    for t, rows in plan["catalogs"].items():
        assert [{k: d[k] for k in C[t][0]} for d in rows] == json.loads(json.dumps(C[t]))


def test_every_request_says_what_its_row_says(plan):
    for t, rows in plan["catalogs"].items():
        for d in rows:
            q = d["request"]
            assert q["tool"] == t and q["seed"] == d["seed"] and q["scene"] == d["scene"] and q["conditions"] == R.conditions(d) and q["rest_pose"] == d["rest_pose"]
            assert (q["raise_m"] > 0.05) == (d["table"] == "raised") and sorted(table(q)) == (TOOLS if d["tools_on_table"] == "all" else [t])
            assert [o["tool"] for o in q.get("others", []) if o["reach"]] == ([d["twin"]] if d["twin"] else [])
            z = plan["rules"]["zona"]
            assert z["x_m"][0] <= q["xy"][0] <= z["x_m"][1] and z["y_m"][0] <= q["xy"][1] <= z["y_m"][1]


def test_a_shared_scene_is_the_same_from_both_catalogues(plan):
    seen = collections.defaultdict(list)
    for rows in plan["catalogs"].values():
        for d in rows:
            if d["shared"] is not None:
                seen[d["shared"]].append(d)
    assert len(seen) == 350
    for x, y in seen.values():
        assert x["scene_sha"] == y["scene_sha"]                                # as the world builds it: to the last leaf
        a, b = x["request"], y["request"]
        assert a["tool"] != b["tool"] and table(a) == table(b) and all(a[k] == b[k] for k in ("seed", "scene", "conditions", "raise_m"))


def test_the_closest_tool_is_not_the_answer(plan):
    """Without the selector, going to the closest tool would be right less than half of the times."""
    hits = [min([q, *q["others"]], key=lambda t: np.hypot(*t["xy"]))["tool"] == q["tool"] for rows in plan["catalogs"].values() for d in rows if (q := d["request"]).get("others")]
    assert len(hits) == 700 and np.mean(hits) < 0.5


def test_the_places_cover_the_reach_of_the_arm(plan):
    """Also with all the tools on the table, where the place depends on what fits."""
    z = plan["rules"]["zona"]
    for t, rows in plan["catalogs"].items():
        for many in ("one", "all"):
            xy = np.array([d["request"]["xy"] for d in rows if d["tools_on_table"] == many])
            u = (xy - [z["x_m"][0], z["y_m"][0]]) / [np.ptp(z["x_m"]), np.ptp(z["y_m"])]
            n = np.histogram2d(u[:, 0], u[:, 1], bins=[2, 4], range=[[0, 1], [0, 1]])[0] / len(u)
            assert n.min() > (0.02 if t != "sprayer" else 0.0), f"{t}, {many}: {n.round(2)}"


def test_the_evaluations_are_paired_balanced_and_new(plan, sets):
    every, alone = sets["all_tools"]["trials"], sets["one_tool"]["trials"]
    assert len(every) == len(alone) == 200 and [t["id"] for t in every] == [t["id"] for t in alone] == list(range(200))
    assert set(collections.Counter(t["cell"] for t in every).values()) == {10} and len({t["cell"] for t in every}) == 20
    for a, b in zip(every, alone):
        assert {k: v for k, v in a["request"].items() if k != "others"} == b["request"] and len(a["request"]["others"]) == 4
    for a, b in zip(every[::2], every[1::2]):                                  # the same scene, asking for each of the two within reach
        assert table(a["request"]) == table(b["request"]) and a["request"]["tool"] != b["request"]["tool"] and a["request"]["seed"] == b["request"]["seed"]
    used = {d["seed"] for rows in plan["catalogs"].values() for d in rows}
    used |= {t["request"]["seed"] for f in EXP.glob("evaluacion_sim_v*/posiciones.json") for t in json.loads(f.read_text()).get("trials", [])}
    used |= {t["request"]["seed"] for f in EXP.glob("evaluation_v*/all_tools.json") if f.parent.name != sets["name"] for t in json.loads(f.read_text())["trials"]}
    assert not used & {t["request"]["seed"] for t in every}                     # no environment of the demonstrations nor of any other evaluation


def test_validation_has_the_same_mixture_and_never_splits_a_scene(plan):
    """Both recordings of a scene with the five tools go to the same side: otherwise the network would be validated on tables it has seen."""
    spec = importlib.util.spec_from_file_location("validation_split", CELL / "validation_split.py")
    validation_split = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validation_split)
    rows = [{**{k: d[k] for k in ("tool", "tools_on_table", "scene", "table", "lighting", "seed")}, "name": f"{t}_{d['demo']}"} for t, c in plan["catalogs"].items() for d in c]
    val = validation_split.choose(rows)
    assert val == validation_split.choose(list(rows)) and 190 <= len(val) <= 210
    picked = [r for r in rows if r["name"] in set(val)]
    per = collections.Counter((r["tool"], r["tools_on_table"], r["scene"]) for r in picked)
    assert all(per[t, "one", s] == 13 and 6 <= per[t, "all", s] <= 8 for t in TOOLS for s in ("real_table", "outdoor"))
    assert set(collections.Counter(r["seed"] for r in picked if r["tools_on_table"] == "all").values()) == {2}
    for key in ("table", "lighting"):
        whole, some = collections.Counter(r[key] for r in rows), collections.Counter(r[key] for r in picked)
        assert all(abs(some[v] / len(picked) - whole[v] / len(rows)) < 0.05 for v in whole), key
