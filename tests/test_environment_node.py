"""The environment node, in numbers and without Isaac: every option of the recipe means what it says, and what cannot be done is refused (tools/sim/celda_xarm5/environment_node.py)."""
import json
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

CELL = Path(__file__).resolve().parents[1] / "tools/sim/celda_xarm5"
sys.path.insert(0, str(CELL))
import demo_recipe as R  # noqa: E402
import leaves as H  # noqa: E402

PARAMS = yaml.safe_load((CELL / "environment_params.yaml").read_text())
SKIES = {"noon_grass": (True, 85.5, 3.9), "rosendal_plains_2": (True, 52.1, 6.7), "je_gray_park": (True, 17.1, 9.6), "grasslands_sunset": (True, 3.3, 0.007), "overcast_soil": (False, 34.7, 0.0)}


def bar(length, width, height):
    """A tool: a bar along x, centred on its origin."""
    P = np.array([[x * length / 2, y * width / 2, height] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    a = np.radians(np.arange(0, 360, 5))
    return {"pos": [0.55, 0.0, 0.445], "yaw": 0.0, "grasp": [0.0, 0.0, height / 2], "quat": [1, 0, 0, 0], "axis": [1.0, 0, 0], "close_deg": 90.0, "width_m": width, "rest_poses": None, "hinge": None,
            "footprint": (P[:, :2] @ np.stack([np.cos(a), np.sin(a)])).max(0).tolist(), "roof": H.save_roof(P, np.array([[0, 1, 2], [0, 2, 3]])), "facing": None}


@pytest.fixture(scope="module")
def node():
    for m in ("carb", "omni", "omni.usd", "pxr"):
        sys.modules.setdefault(m, MagicMock())
    text = (CELL / "environment_node.py").read_text().replace("# <<leaves.py>>\n", (CELL / "leaves.py").read_text())
    G = {"__name__": "node"}
    exec(compile(text, "node", "exec"), G)  # noqa: S102
    m = H.leaf_shape(width=0.42)[0] * 0.3                                       # a pile: one big flat leaf is enough here
    square = lambda x, y: [[x - 0.0255, y - 0.0255], [x - 0.0255, y + 0.0255], [x + 0.0255, y + 0.0255], [x + 0.0255, y - 0.0255]]  # noqa: E731
    F = H.leaf_shape()[1]
    G["_ENV"].p = json.loads(json.dumps({**PARAMS, "recipe": R.load(environment=PARAMS)}))
    G["_ENV"].c = {"skies": {k: {"sun": s, "elevation_deg": e, "azimuth_deg": 144.0, "sun_sky_ratio": r} for k, (s, e, r) in SKIES.items()}, "tubes": 4, "table_z": 0.445, "base_z": 0.425, "raise_m": 0.104,
                   "raise_max_m": 0.124, "passerby_height_m": 1.735, "table_sides": [0.70, 0.747, -1.35], "table_center": [0.75, -0.02], "aruco_corners": [square(0.689, -0.19), square(0.691, 0.154)], "aruco_border_m": 0.0045,
                   "loose_leaves": 17, "branch_leaves": [[0.028 * i - 0.07, 0.018 * (-1) ** i, 0.004 * i] for i in range(6)], "leaf_shapes": [{}, {"width": 0.3, "bend": 0.18}], "leaf_pile": H.save_roof(m * [1, 1, 0.1], np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]], 0.001),
                   "tools": {"/World/Herramientas/bar": bar(0.20, 0.02, 0.015)}}
    return G


def plan(G, seed=1, **k):
    e = G["_episode"](seed, **k)
    G["_plan_covers"](e)
    return e


@pytest.mark.parametrize("lighting", list(PARAMS["lighting"]["outdoor"]))
@pytest.mark.parametrize("passerby", ["absent", "present"])
def test_each_outdoor_light_is_what_it_says(node, lighting, passerby):
    o, walk = PARAMS["lighting"]["outdoor"][lighting], PARAMS["passerby"]
    if passerby == "present" and lighting not in walk["lighting"]:
        with pytest.raises(ValueError, match="passer-by"):
            node["_episode"](1, "outdoor", {"lighting": lighting, "passerby": passerby})
        return
    E = [node["_episode"](s, "outdoor", {"lighting": lighting, "passerby": passerby}) for s in range(200)]
    assert {e.sky for e in E} <= set(o["skies"]) and all(e.foliage == bool(o.get("foliage")) for e in E)
    assert all((e.sun_dir is None) == (o.get("sun") is False) for e in E)
    assert all(10 <= e.elevation <= 80 for e in E)
    if lighting == "low_sun":
        assert max(e.elevation for e in E) < 26
    if lighting == "full_sun":
        assert min(e.elevation for e in E) > 40 and min(e.sun_ratio for e in E) > 3
    if o.get("clouds"):                                                        # the first one always passes while the demonstration lasts
        assert all(2 <= e.clouds[0][0] <= 7 and 0.25 <= e.clouds[0][4] <= 0.8 for e in E)
    else:
        assert not any(e.clouds for e in E)
    for e in E:
        assert (e.passerby is not None) == (passerby == "present")
        if e.passerby:
            center, side, speed, start = e.passerby
            crossing = start + 1.6 / speed
            path = center + np.linspace(-1.6, 1.6, 65)[:, None] * side
            assert 18 <= e.elevation <= 62 and crossing < 10                   # it happens while the demonstration lasts
            assert np.linalg.norm(center - [0.75, -0.02]) <= (1.735 - 0.445) / math.tan(math.radians(e.elevation)) + 0.03      # the shadow reaches the centre of the table
            assert not ((np.abs(path - [0.75, -0.02]) < [0.56, 0.58]).all(1) | (np.abs(path - [0.02, -0.015]) < [0.64, 0.58]).all(1)).any()      # and nobody walks through the table or the robot


def test_indoor_light_and_the_rest_of_the_options(node):
    for o, r in PARAMS["lighting"]["real_table"].items():
        E = [node["_episode"](s, "real_table", {"lighting": o}) for s in range(100)]
        k = np.array([e.tubes.mean() - 1 for e in E])
        assert k.min() > r["tubes"][0] - 0.1 and k.max() < r["tubes"][1] + 0.1 and all(r["temperature_k"][0] <= e.kelvin <= r["temperature_k"][1] for e in E)
        assert all(e.wind == 0 and not e.branch and e.haze == 0 and np.hypot(*e.table) < 0.04 for e in E)
    for o in ("none", "light", "strong"):
        w = [node["_episode"](s, "outdoor", {"wind": o}).wind for s in range(100)]
        assert PARAMS["wind"][o][0] <= min(w) and max(w) <= PARAMS["wind"][o][1]
    assert all(node["_episode"](s, "outdoor", {"dust": "present"}).haze > 0.04 for s in range(50)) and node["_episode"](3, "outdoor", {"dust": "absent"}).haze == 0


@pytest.mark.parametrize("cover", ["paper", "cloth", "leaves"])
def test_an_aruco_is_hidden_as_much_as_asked(node, cover):
    for s in range(15):
        e = plan(node, s, scene="outdoor", conditions={"aruco": ["partial", "covered"], "aruco_cover": [cover, cover], "leaves_on_tool": "none"}, xy=[0.50, -0.02], yaw=0.0)
        assert not e.misses and 0.30 <= e.hidden[0] <= 0.70 and e.hidden[1] > 0.98, (s, e.hidden, e.misses)
        assert [c[0] for c in e.covers] == [cover, cover]


def test_what_does_not_fit_is_said(node):
    """With the tool over the marker, nothing can cover it: the recorder then draws another place for the tool, and the percentage holds."""
    e = plan(node, 5, scene="real_table", conditions={"aruco": ["covered", "uncovered"]}, xy=[0.689, -0.19], yaw=0.0)
    assert len(e.misses) == 1 and "aruco_1 covered" in e.misses[0] and e.hidden_by_tool[0] > 0.3


def test_leaves_on_the_tool_are_counted(node):
    for option, (low, high) in {"none": (0, 0), "one": (1, 1), "several": tuple(PARAMS["leaves"]["several"])}.items():
        E = [plan(node, s, scene="outdoor", conditions={"leaves_on_tool": option, "aruco": ["uncovered", "uncovered"]}, xy=[0.55, 0.0], yaw=90.0) for s in range(12)]
        E = [e for e in E if not e.misses]
        assert len(E) >= 8 and all(low <= e.on_tool <= high for e in E), (option, [e.on_tool for e in E])


def test_the_same_request_gives_the_same_environment(node):
    ask = {"scene": "outdoor", "conditions": {"lighting": "leaf_shadow"}, "xy": [0.5, 0.05], "yaw": 20.0}
    a, b, other = plan(node, 7, **ask), plan(node, 7, **ask), plan(node, 8, **ask)
    assert a.conditions == b.conditions and a.table == b.table and np.array_equal(a.loose[0], b.loose[0]) and a.sky_yaw == b.sky_yaw
    assert other.table != a.table and not np.array_equal(other.loose[0], a.loose[0])


def test_what_is_missing_is_drawn_with_the_recipe_and_the_rest_is_refused(node):
    E = [node["_episode"](s, "auto") for s in range(1500)]
    assert abs(np.mean([e.outdoor for e in E]) - 0.5) < 0.05 and abs(np.mean([e.conditions["aruco"][0] == "covered" for e in E]) - 0.10) < 0.03
    assert all((c is None) == (a == "uncovered") for e in E for a, c in zip(e.conditions["aruco"], e.conditions["aruco_cover"]))
    for scene, asked, says in (("outdoor", {"lighting": "moon"}, "options are"), ("real_table", {"wind": "strong"}, "has no wind"), ("outdoor", {"aruco": ["covered", "half"]}, "half"), ("garden", None, "no scene")):
        with pytest.raises(ValueError, match=says):
            node["_episode"](1, scene, asked)
    assert node["_episode"](1, "reference").conditions == {} and math.isclose(node["_episode"](1, "reference").target, 1.0)


def test_a_scene_without_wind_puts_the_camera_back(node, monkeypatch):
    """It kept the last turn that the wind of the scene before had given it, up to 0.2 degrees (2027-01-01)."""
    moved, env = [], node["_ENV"]
    monkeypatch.setitem(node, "_set", lambda path, *_: moved.append(path))
    monkeypatch.setitem(node, "Gf", MagicMock(**{"Matrix4d.return_value.SetRotate.return_value.__mul__": lambda *_: 0, "Rotation.return_value.__mul__": lambda *_: 0}))
    monkeypatch.setitem(env.c, "camera", "/camera")
    monkeypatch.setattr(env, "cam0", 1, raising=False)
    for wind, times in (("strong", 1), ("none", 1), ("none", 0)):
        e = plan(node, 3, scene="outdoor", conditions={"lighting": "overcast", "wind": wind, "branch": "absent"})
        e.flights, e.sun_I, moved[:] = [], 0.0, []
        node["_continuous"](e, 0.5)
        assert moved.count("/camera") == times


def test_the_scene_digest_tells_scenes_apart(node):
    a, b, other = (plan(node, k, scene="outdoor").scene_sha for k in (5, 5, 6))
    assert a == b != other


def test_the_specks_do_not_depend_on_what_was_before():
    for m in ("carb", "omni", "omni.usd", "pxr", "warp"):
        sys.modules.setdefault(m, MagicMock())
    G = {"__name__": "camera"}
    exec(compile((CELL / "camera_node.py").read_text(), "camera", "exec"), G)  # noqa: S102
    scene, other = {"semilla": 5, "motas": 8, "viento": 0.6}, {"semilla": 9, "motas": 8, "viento": 0.0}
    first = G["_motas"](scene, 2.0)
    G["_CAM"].t = 300.0
    G["_motas"](other, 1.0)
    assert (G["_motas"](scene, 2.0) == first).all() and not (G["_motas"](scene, 3.0) == first).all()


def test_the_branch_hangs_away_from_the_way_of_the_robot(node):
    """The arm went through it in 4 of 10 demonstrations that had one (2027-01-01)."""
    b, sides = PARAMS["branch"], []
    for seed in range(60):
        y = 0.24 * (-1) ** seed * (seed % 7) / 7
        e = plan(node, seed, scene="outdoor", conditions={"lighting": "full_sun", "branch": "present", "aruco": ["uncovered", "uncovered"]}, xy=[0.56, y], yaw=20.0 * seed, raise_m=0.104 * (seed % 2))
        assert "a branch" not in e.misses
        g, c, s = np.array(e.grasp["xyz_m"][:2]), math.cos(e.branch_turn), math.sin(e.branch_turn)
        L = np.array([[c * x - s * v, s * x + c * v] for x, v, _ in node["_ENV"].c["branch_leaves"]]) + e.branch_pos[:2]
        assert np.hypot(*(L - g).T).min() > b["clear_of_grasp_m"] and (abs(g[1]) < 1e-3 or e.branch_pos[1] * g[1] < 0)
        assert b["over_table_m"][0] <= e.branch_pos[2] - 0.445 - e.raise_m <= b["over_table_m"][1]
        sides.append(e.branch_pos[1] > 0)
        line = np.array([-math.sin(e.wind_az), math.cos(e.wind_az)])            # the leaf that flies past keeps its distance from the gripper all the way
        assert abs(line @ (e.flight - g)) > b["clear_of_grasp_m"]
    assert 15 < sum(sides) < 45
