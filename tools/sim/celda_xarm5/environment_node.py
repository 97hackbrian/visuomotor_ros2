"""The cell's environment (script of the Script Node "environment"): sky, sun, clouds, foliage, wind, leaves, covers over the ArUco, table position and tablecloth.

A demonstration asks for one through ``/sim/environment/command`` (JSON) and reads what was applied in ``/sim/environment/state``:
    {"seed": 12, "scene": "auto|outdoor|real_table|reference", "conditions": {"lighting": "low_sun", "aruco": ["covered", "uncovered"]},
     "tool": "sickle", "xy": [0.55, 0.0], "yaw": 30.0, "raise_m": 0.104, "rest_pose": 1,
     "others": [{"tool": "sprayer", "xy": [0.7, 0.2], "yaw": 150.0, "rest_pose": null, "reach": true}]}
``others``: more tools on the same table (asked for by the user, 2027-01-01). The robot goes to ``tool``; the others stay where they are. ``reach``: the same scene is also recorded going to that one, so
what hangs or flies leaves both ways free. Whichever of the two is ``tool``, the scene is the same one, to the last leaf.
``conditions`` says which option of each group applies (demo_recipe.yaml has the groups); whatever is missing is drawn from the seed with the percentages of the recipe the world carries. The
seed decides everything else: the tone of the cloth, when a cloud passes, where each leaf falls. The same request always gives the same environment, and nothing here changes the robot's state.
Do not edit it inside the world: build_cell.py writes it (tools/sim/celda_xarm5/environment_node.py).
"""
import hashlib
import json
import math
import sys
import types

import carb
import numpy as np
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

_ENV = types.SimpleNamespace(p=None, node=None, ep=None, t=0.0, frame=0, cache={}, shaken=False)
_DIMS = ("scene lighting sky yaw elevation cloudiness tint tubes temperature wind_level foliage passerby leaves leaves_n branch wind wind_az "
         "dust haze specks target table_r table_a aruco_0 aruco_1 cover_0 cover_1 tablecloth relief tone warmth").split()
_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127]
A = "/World/Environment"


def _shared():
    return sys.modules.setdefault("celda_compartido", types.ModuleType("celda_compartido"))


def _draw(seed):
    """Halton with permuted digits: a few demonstrations already cover the ranges well, and no pattern repeats between factors."""
    u = {}
    for d, b in zip(_DIMS, _PRIMES):
        perm = np.r_[0, 1 + np.random.default_rng(1000 + b).permutation(b - 1)] if b > 2 else np.array([0, 1])
        i, f, x = int(seed) + 1, 1.0, 0.0
        while i > 0:
            f /= b
            x += f * perm[i % b]
            i //= b
        u[d] = (x + np.random.default_rng(b).random()) % 1.0
    return u


def _between(r, u):
    return r[0] + (r[1] - r[0]) * u


def _pick(weights, u):
    names, w = list(weights), np.cumsum(list(weights.values()))
    return names[int(np.searchsorted(w / w[-1], u, side="right").clip(0, len(names) - 1))]


def _attr(path, name):
    k = (path, name)
    if k not in _ENV.cache:
        _ENV.cache[k] = omni.usd.get_context().get_stage().GetPrimAtPath(path).GetAttribute(name)
    return _ENV.cache[k]


def _set(path, name, value):
    _attr(path, name).Set(value)


def _show(path, yes):
    _set(path, "visibility", "inherited" if yes else "invisible")


def _quat(euler_deg):
    """Euler XYZ in degrees (n, 3) -> quaternions (n, 4) as i, j, k, real."""
    h = np.radians(np.asarray(euler_deg, float)) / 2
    (sx, sy, sz), (cx, cy, cz) = np.sin(h).T, np.cos(h).T
    return np.stack([sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz, cx * cy * cz + sx * sy * sz], -1)


# <<leaves.py>>


def _set_leaves(path, pos, rot, scale=None, kind=None):
    """``rot``: Euler XYZ in degrees (n, 3) or quaternions i, j, k, real (n, 4)."""
    _set(path, "positions", Vt.Vec3fArray.FromNumpy(np.asarray(pos, np.float32)))
    _set(path, "orientations", Vt.QuathArray.FromNumpy((_quat(rot) if np.shape(rot)[1] == 3 else np.asarray(rot)).astype(np.float16)))
    if scale is not None:
        _set(path, "scales", Vt.Vec3fArray.FromNumpy(np.repeat(np.asarray(scale, np.float32)[:, None], 3, 1)))
        _set(path, "protoIndices", Vt.IntArray.FromNumpy(np.asarray(kind, np.int32)))


# ------------------------------------------------------------------------------------------------ one demonstration, in numbers
def _at_rest(b, k):
    """The tool in its rest pose ``k``. ``center``, ``axis`` and ``close_deg``: in its frame before the roll; ``grasp`` and ``quat``: fixed to the tool."""
    if k is None:
        return {**b, "center": b["grasp"], "shift": [0.0, 0.0, 0.0], "rest_quat": [1.0, 0.0, 0.0, 0.0]}
    q = b["rest_poses"][k]                            # if the camera has to line up with where it faces, the grasp frame stays fixed to the tool (its own ``quat``)
    return {**b, **{v: q[v] for v in ("center", "shift", "rest_quat", "axis", "close_deg", "width_m", "footprint", "roof", "roof_arm", "facing" if b.get("facing") else "quat")}}


def _conditions(scene, u, asked):
    """The option of each group: the one asked for or, if none, one drawn with the recipe's percentages."""
    if scene == "reference":
        return {}
    r, asked = _ENV.p["recipe"], dict(asked or {})
    groups = {"lighting": r["lighting"][scene], "aruco": r["aruco"][scene], "aruco_cover": r["aruco_cover"][scene]}
    if scene == "outdoor":
        groups |= {k: r[k] for k in ("leaves_on_tool", "wind", "dust", "branch", "passerby")}
    if extra := set(asked) - set(groups):
        raise ValueError(f"{scene} has no {', '.join(sorted(extra))}; its conditions are {', '.join(groups)}")
    dim, c = {"leaves_on_tool": "leaves", "wind": "wind_level", "aruco_cover": "cover"}, {}
    for k, g in groups.items():
        if k in ("aruco", "aruco_cover"):
            c[k] = [a if a is not None else _pick(g, u[f"{dim.get(k, k)}_{i}"]) for i, a in enumerate(asked.get(k) or [None, None])]
        else:
            c[k] = asked[k] if asked.get(k) is not None else _pick(g, u[dim.get(k, k)])
        if wrong := [x for x in (c[k] if isinstance(c[k], list) else [c[k]]) if x not in g]:
            raise ValueError(f"{k}: {wrong[0]}? The options are {', '.join(g)}")
    c["aruco_cover"] = [None if a == "uncovered" else x for a, x in zip(c["aruco"], c["aruco_cover"])]
    if c.get("passerby") == "present" and c["lighting"] not in _ENV.p["passerby"]["lighting"]:
        if asked.get("passerby"):
            raise ValueError(f"with {c['lighting']} the shadow of a passer-by does not reach the table")
        c["passerby"] = "absent"
    return c


def _plan_light(e):
    """Which sky, where its sun is, which clouds pass and who walks by."""
    p, c, u, rng = _ENV.p, _ENV.c, e.u, np.random.default_rng([e.seed, 77])
    e.sky, e.sun_ratio, e.sun_dir, e.clouds, e.passerby, e.foliage, e.tubes, e.kelvin = None, 0.0, None, [], None, False, np.ones(c["tubes"]), 0.0
    if e.ref:
        return
    o = p["lighting"][e.scene][e.conditions["lighting"]]
    if e.real:
        e.tubes = (1 + _between(o["tubes"], u["tubes"])) * (1 + p["real_table"]["tube_spread"] * rng.uniform(-1, 1, c["tubes"]))
        e.kelvin = _between(o["temperature_k"], u["temperature"])
        return
    x, w, walks = p["outdoor"], p["passerby"], e.conditions["passerby"] == "present"
    low, high = (max(x["sun_elevation_min_deg"], w["sun_elevation_deg"][0]), w["sun_elevation_deg"][1]) if walks else (x["sun_elevation_min_deg"], 80.0)
    span = {k: (max(c["skies"][k]["elevation_deg"] - x["sun_elevation_jitter_deg"], low), min(c["skies"][k]["elevation_deg"] + x["sun_elevation_jitter_deg"], high)) for k in o["skies"]}
    span = {k: v for k, v in span.items() if v[0] < v[1]}                                            # with a passer-by, only the skies whose sun throws the shadow on the table
    if not span:
        raise ValueError(f"no sky of {e.conditions['lighting']} has the sun where the shadow of a passer-by reaches the table")
    e.sky = list(span)[int(u["sky"] * len(span))]
    q, e.elevation, e.cloudiness = c["skies"][e.sky], _between(span[e.sky], u["elevation"]), _between(o.get("cloudiness", [0.0, 0.0]), u["cloudiness"])
    e.foliage, e.sky_yaw, el = bool(o.get("foliage")), 360.0 * u["yaw"], math.radians(e.elevation)
    if q["sun"] and o.get("sun", True):
        e.sun_ratio = min(x["sun_sky_ratio_max"], max(x["sun_sky_ratio_min"], q["sun_sky_ratio"])) * (1 - 0.85 * e.cloudiness)
    shadow = (c["passerby_height_m"] - c["table_z"] - e.raise_m) / math.tan(el)                        # how long it is at the height of the table
    past, middle = _between(w["shadow_past_center_m"], rng.random()), np.array(c["table_center"])
    for _ in range(60):
        az = math.radians(q["azimuth_deg"] + e.sky_yaw)
        d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        h = d[:2] / math.hypot(*d[:2])
        side, center = np.array([-h[1], h[0]]), middle + h * min(max(shadow - past, 0.70), 1.9)
        way = np.abs((center + np.linspace(-1.6, 1.6, 33)[:, None] * side)[:, None] - [middle, [0.02, -0.015]])      # to the centre of the table and of the robot's base
        if not walks or not (way < np.array([c["table_sides"][:2], [0.87, 0.75]]) / 2 + 0.28).all(2).any():     # whoever walks by does not go through either: if needed, the sky turns
            break
        e.sky_yaw = (e.sky_yaw + 137.5) % 360
    if e.sun_ratio > 0.02:
        e.sun_dir = d
    if walks:
        e.passerby = (center, side, _between(w["speed_m_s"], rng.random()), _between(w["starts_s"], rng.random()))
    n = p["clouds"]
    t = _between(n["first_s"], rng.random())
    while o.get("clouds") and t < 180:
        a, b, z = _between(n["ramp_s"], rng.random()), _between(n["lasts_s"], rng.random()), _between(n["ramp_s"], rng.random())
        e.clouds.append((t, t + a, t + a + b, t + a + b + z, _between(n["dims_to"], rng.random())))
        t += a + b + z + _between(n["every_s"], rng.random())


def _path(tool):
    path = next((r for r in _ENV.c["tools"] if r.split("/")[-1] == tool), None)
    if path is None:
        raise ValueError(f"there is no tool {tool}: {', '.join(r.split('/')[-1] for r in _ENV.c['tools'])}")
    return path


def _episode(seed, scene="auto", conditions=None, tool=None, xy=None, yaw=None, raise_m=0.0, rest_pose=None, others=None):
    """Everything about one demonstration except the covers and the leaves (``_plan_covers``, slower). It does not touch the scene."""
    p, c, u, tools = _ENV.p, _ENV.c, _draw(seed), _ENV.c["tools"]
    path = _path(tool) if tool else next(iter(tools), None)
    if scene == "auto":
        scene = _pick(p["recipe"]["scene"], u["scene"])
    if scene not in ("real_table", "outdoor", "reference"):
        raise ValueError(f"there is no scene {scene}: real_table, outdoor, reference or auto")
    e = types.SimpleNamespace(seed=int(seed), scene=scene, ref=scene == "reference", outdoor=scene == "outdoor", real=scene == "real_table", u=u, conditions=_conditions(scene, u, conditions),
                              tool=path, grasp=None, pose_xy=[float(v) for v in xy] if xy is not None else (tools[path]["pos"][:2] if path else None),
                              pose_yaw=float(yaw) if yaw is not None else (tools[path]["yaw"] if path else 0.0), rest_pose=None, b=None, covers=None, misses=[])
    if path:                                          # one that rolls, or has two faces, is always in one of its natural poses: the one asked for, or any by the seed
        n = len(tools[path].get("rest_poses") or [])
        e.rest_pose = None if not n else (int(rest_pose) % n if rest_pose is not None else int(n * np.random.default_rng([e.seed, 78]).uniform()))
        e.b = _at_rest(tools[path], e.rest_pose)
    e.raise_m = min(max(float(raise_m or 0.0), 0.0), c["raise_max_m"])
    where = p["real_table"]["raised" if e.raise_m > 0.05 else "low"]                                  # the real one ended up somewhere else when it was raised
    cx, cy = where["center_m"] if e.real else (0.0, 0.0)
    e.table_yaw = where["yaw_deg"] + p["real_table"]["yaw_max_deg"] * (2 * u["yaw"] - 1) if e.real else 0.0
    e.red = _between(p["real_table"]["red_gain"], u["warmth"] ** 2) if e.real else 1.0
    r, a = p["real_table" if e.real else "table"]["shift_max_m"] * math.sqrt(u["table_r"]), 2 * math.pi * u["table_a"]
    dx, dy = cx + r * math.cos(a), cy + r * math.sin(a)
    e.table = (0.0, 0.0) if e.ref else (round(abs(dx) if dx < -p["table"]["toward_robot_max_m"] else dx, 4), round(dy, 4))
    e.wind, e.wind_az = _between(p["wind"][e.conditions["wind"]], u["wind"]) if e.outdoor else 0.0, 2 * math.pi * u["wind_az"]
    e.branch, dusty = e.conditions.get("branch") == "present", e.conditions.get("dust") == "present"
    e.haze = p["dust"]["haze_at_08m"] * (0.3 + 0.7 * u["haze"]) if dusty else 0.0
    e.specks = int(round(p["dust"]["specks"] * u["specks"])) if dusty else 0
    e.target = 1.0 if e.ref else _between(p["real_table"]["exposure_target"] if e.real else p["camera"]["target"], u["target"])
    _plan_light(e)
    e.grasp = _predict_grasp(e)
    e.others = [_other(e, **o) for o in others or []]
    if len({t.tool for t in _on_table(e)}) <= len(e.others):
        raise ValueError("there is only one of each tool")
    return e


def _other(e, tool, xy, yaw, rest_pose=None, reach=False):
    """Another tool on the table of ``e``, with what the functions below need from it."""
    path = _path(tool)
    if (rest_pose is None) != (not _ENV.c["tools"][path].get("rest_poses")):
        raise ValueError(f"{tool}: say in which of its rest poses it is, if it has any")
    o = types.SimpleNamespace(tool=path, pose_xy=[float(v) for v in xy], pose_yaw=float(yaw), rest_pose=rest_pose, b=_at_rest(_ENV.c["tools"][path], rest_pose), reach=bool(reach),
                              table=e.table, table_yaw=e.table_yaw, raise_m=e.raise_m)
    o.grasp = _predict_grasp(o)
    return o


def _on_table(e):
    """Every tool on the table, always in the same order: whichever one the robot goes to, everything around comes out the same."""
    return sorted([e, *e.others], key=lambda t: t.tool) if e.others else [e]


def _carry(e):
    """A function that takes a point (x, y) of the nominal table to the table of this demonstration."""
    g = math.radians(e.table_yaw)
    c0, R = np.array(_ENV.c["table_center"]), [[math.cos(g), math.sin(g)], [-math.sin(g), math.cos(g)]]
    return lambda q: matmul(np.asarray(q, float) - c0, R) + c0 + e.table


def _predict_grasp(e):
    """Where the grasp point will be, without moving anything: in link_base, where the fingers close (adding 180 changes nothing), axis of the part that is held and its width."""
    if not e.tool:
        return None
    b = e.b
    a = math.radians(e.pose_yaw)
    gx, gy, gz = b["center"]
    q = _carry(e)([e.pose_xy[0] + gx * math.cos(a) - gy * math.sin(a), e.pose_xy[1] + gx * math.sin(a) + gy * math.cos(a)])
    g, (ex, ey, ez), f = a + math.radians(e.table_yaw), b["axis"], b.get("facing")
    return {"xyz_m": [round(float(v), 4) for v in (*q, b["pos"][2] + gz + e.raise_m - _ENV.c["base_z"])],
            "close_deg": round((b["close_deg"] + e.pose_yaw + e.table_yaw + 90) % 180 - 90, 2), "width_m": round(b["width_m"], 4),
            "table_m": round(_ENV.c["table_z"] + e.raise_m - _ENV.c["base_z"], 4),
            "axis": [round(v, 4) for v in (ex * math.cos(g) - ey * math.sin(g), ex * math.sin(g) + ey * math.cos(g), ez)],
            "flange_m": b.get("flange_m"), "clearance_m": b.get("clearance_m"),
            "facing": f and [round(v, 4) for v in (f[0] * math.cos(g) - f[1] * math.sin(g), f[0] * math.sin(g) + f[1] * math.cos(g), f[2])]}


def _table_margin(e):
    """Metres between the tool and the closest edge of the table (negative: it hangs). Table and tool shift together, so the nominal pose is enough."""
    lx, ly, g = _ENV.c["table_sides"]
    d, g = np.array(e.pose_xy) - _ENV.c["table_center"], math.radians(g)
    x, y = d[0] * math.cos(g) + d[1] * math.sin(g), -d[0] * math.sin(g) + d[1] * math.cos(g)
    reach = lambda deg: max(e.b["footprint"][int(k) % 72] for k in (math.floor((deg - e.pose_yaw + math.degrees(g)) / 5), math.ceil((deg - e.pose_yaw + math.degrees(g)) / 5)))
    return min(lx / 2 - x - reach(0), lx / 2 + x - reach(180), ly / 2 - y - reach(90), ly / 2 + y - reach(270))


def _rest(e):
    """Where the tool rests: position of its origin and yaw on the table (degrees). When it rolls, the grasp point stays over the same place."""
    h, (ox, oy, oz) = math.radians(e.pose_yaw), e.b["shift"]
    q = np.array(e.pose_xy) + [ox * math.cos(h) - oy * math.sin(h), ox * math.sin(h) + oy * math.cos(h)]
    return [*map(float, _carry(e)(q)), float(e.b["pos"][2] + oz + e.raise_m)], e.pose_yaw + e.table_yaw


def _plan_covers(e):
    """Where the paper, cloth or leaves over each ArUco go, and the loose leaves, on the table and on the tool. Nothing passes through anything, and nothing stays where the gripper closes (user,
    2026-12-31). ``e.misses``: what was asked for and does not fit with the tool in that pose; the recorder and the evaluator then draw another pose, and the percentages of the recipe hold."""
    p, c, r = _ENV.p, _ENV.c, np.random.default_rng([e.seed, 79])
    q, carry, table, alone, arm = p["leaves"], _carry(e), HeightMap(), HeightMap(), None                               # ``alone``: only the tools
    T, grips, swept_by, where, mine = _on_table(e) if e.tool else [], [], [], [], alone                              # ``mine``: only the one the robot goes to
    for t in T:
        at = carry(t.pose_xy), math.radians(t.pose_yaw + t.table_yaw)
        body = place(roof_points(t.b["roof"]), *at)
        table.paint(body)
        alone.paint(body)
        where.append((body, roof_hides(t.b["roof"]), at))
        a = math.radians(t.grasp["close_deg"])
        grips.append((np.array(t.grasp["xyz_m"][:2]), np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])))      # across the open gripper, and along the part it holds
        if t.b.get("hinge"):                          # shears sweep whatever lies between their handles when they close
            swept_by.append(body)
        if t is e and len(T) > 1:
            mine = HeightMap()
            mine.paint(body)
        if t is e and t.b.get("hinge"):
            arm = HeightMap()
            arm.paint(place(roof_points(t.b["roof_arm"]), *at))
    body, owner = (np.concatenate([w[0] for w in where]), np.repeat(np.arange(len(where)), [len(w[0]) for w in where])) if where else (None, None)
    grip = lambda X: sum(((np.abs(matmul(X[:, :2] - g, axes)) < q["gripper_m"]).all(1) for g, axes in grips), np.zeros(len(X), bool))  # noqa: E731
    swept = lambda X: sum((inside_hull(X, w) for w in swept_by), np.zeros(len(X), bool))  # noqa: E731
    over_tools = lambda X: max(under(X, hides, *at) for _, hides, at in where)  # noqa: E731
    (x0, x1), (y0, y1) = q["zone_m"]
    zone = np.array([carry(v) for v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    free = lambda X: inside_hull(X, zone).all() and not grip(X).any()  # noqa: E731
    # The ArUco: uncovered, partly covered or fully covered
    e.covers, e.hidden, e.hidden_by_tool, e.misses, bare = [], [], [], [], []
    none = [None] * len(c["aruco_corners"])
    for i, (corners, state, kind) in enumerate(zip(c["aruco_corners"], e.conditions.get("aruco", none), e.conditions.get("aruco_cover", none))):
        S = np.array([carry(v) for v in corners])
        M, whole, middle, cover = marker_points(S), marker_points(S, c["aruco_border_m"]), S.mean(0), None
        if kind:
            shape = roof_points(c["leaf_pile"]) if kind == "leaves" else cover_shape(kind, i)
            hides = roof_hides(c["leaf_pile"]) if kind == "leaves" else lambda X, edge=cover_outline(kind, i): inside_polygon(X, edge)
            for _ in range(60):
                a, yaw = r.uniform(0, 2 * math.pi, 2)
                way = np.array([math.cos(a), math.sin(a)])
                if state == "covered":                # marker and white border, whole
                    far = r.uniform(0, p["aruco"]["covered_shift_max_m"])
                    if under(whole, hides, middle + far * way, yaw) < 0.99:
                        continue
                else:                                 # how far it has to lie to hide just that part
                    want, near, far = r.uniform(*p["aruco"]["partial_covers"]), 0.0, 0.14
                    for _ in range(11):
                        half = (near + far) / 2
                        near, far = (half, far) if under(M, hides, middle + half * way, yaw) > want else (near, half)
                X = place(shape, middle + far * way, yaw)
                if free(X) and not swept(X).any() and not (alone.height(X) > 0).any():
                    cover = kind, middle + far * way, yaw
                    table.paint(X)
                    break
        e.covers.append(cover)
        e.hidden.append(round(under(M, hides, *cover[1:]), 3) if cover else 0.0)
        e.hidden_by_tool.append(round(over_tools(M), 3) if T else 0.0)
        if kind and not cover:
            e.misses.append(f"aruco_{i + 1} {state} with {kind}")
        if state != "covered":
            bare.append(place(np.c_[S - middle, np.zeros(4)] * (1 + 2 * (c["aruco_border_m"] + 0.002) / math.hypot(*(S[1] - S[0]))), middle, 0.0))
    # Loose leaves: first the ones on the tool; the rest on the table without touching it. They may lie on one another, but not on an ArUco that has to be seen
    asked = e.conditions.get("leaves_on_tool", "none") if e.tool else "none"
    wanted = {"none": 0, "one": 1, "several": int(round(_between(q["several"], e.u["leaves_n"])))}[asked]
    n, total = c["loose_leaves"], wanted + (int(r.integers(q["on_table"][0], q["on_table"][1] + 1)) if e.outdoor else 0)
    kinds, length = r.integers(0, len(c["leaf_shapes"]), n), r.uniform(0.045, 0.075, n)
    pos, rot, scale, e.on_tool, e.on_table = np.zeros((n, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (n, 1)), np.full(n, 1e-4), 0, 0
    e.mounted, hidden = np.full(n, -1), np.zeros(len(body) if T else 0, bool)                                         # ``mounted``: the part of the tool each one lies on; -1, none
    for i in range(min(n, total)):
        L, on = leaf_shape(**c["leaf_shapes"][kinds[i]])[0] * length[i], i < wanted
        for _ in range(80):
            spot = body[r.integers(len(body)), :2] + r.normal(0, 0.012, 2) if on else carry([r.uniform(x0, x1), r.uniform(y0, y1)])
            o = drop(table, L, spot, r.uniform(0, 2 * math.pi), r.random() < 0.3)
            # How much of the leaf is over the tool: a good part, or nothing. The maps are one cell larger on every side; what has to lie ON it is measured without that margin, or it may lie next to it
            over = 0.0 if o is None else over_tools(o[2][:, :2]) if on else float((alone.height(o[2]) > 0).mean())
            if o is None or o[3] > q["tilt_max_deg"] or not free(o[2]) or (over < 0.15 if on else over > 0) or (not on and swept(o[2]).any()) or any(inside_hull(o[2], S).any() for S in bare):
                continue
            if on:                                    # every tool has to remain in view
                leaf = HeightMap()
                leaf.paint(o[2])
                now = hidden | (leaf.height(body) > 0)
                if any(now[owner == k].mean() > q["covers_max"] for k in range(len(T))):
                    continue
                hidden, e.on_tool = now, e.on_tool + 1
                part = (mine.height(o[2]) > 0).sum()  # on another tool, which nobody moves, the leaf stays where it is
                e.mounted[i] = -1 if not part else int(arm is not None and 2 * (arm.height(o[2]) > 0).sum() > part)
            else:
                e.on_table += 1
            table.paint(o[2])
            pos[i], rot[i], scale[i] = o[0], quaternion(o[1]), length[i]
            break
    if e.on_tool < {"none": 0, "one": 1, "several": q["several"][0]}[asked]:
        e.misses.append(f"{asked} leaves on the tool")
    e.loose, e.highest = (pos, rot, scale, kinds), float(table.H.max())
    _plan_air(e, alone)
    # What was laid and where, to 0.1 mm: if two computers, or two runs, give the same one for the same demonstration, they saw the same scene
    laid = [[k, *(np.round([*v, a], 4) + 0.0).tolist()] for k, v, a in filter(None, e.covers)] + (np.c_[pos, rot, scale][scale > 1e-3].round(4) + 0.0).tolist()
    laid += [(np.round([*e.branch_pos, e.branch_turn], 4) + 0.0).tolist()] if e.branch and e.branch_pos is not None else []
    laid += [[t.tool.split("/")[-1], *t.pose_xy, t.pose_yaw, t.rest_pose] for t in T] if e.others else []
    e.scene_sha = hashlib.sha256(json.dumps(laid).encode()).hexdigest()[:12]


def _plan_air(e, tool):
    """What hangs or flies over the table, away from the way of the robot (2027-01-01: the arm went through the branch in 4 of 10 demonstrations that had one). The gripper comes from the base and the camera
    goes 11 cm from its axis: the branch hangs on the other side of the robot's plane from the tool, and the leaf that flies past goes beyond the tool. ``tool``: its height map."""
    b, r = _ENV.p["branch"], np.random.default_rng([e.seed, 81])
    near = [np.array(t.grasp["xyz_m"][:2]) for t in _on_table(e) if t is e or t.reach] if e.grasp else [np.array(_ENV.c["table_center"])]      # where the gripper goes, in this demonstration or its twin
    blows = np.array([math.cos(e.wind_az), math.sin(e.wind_az)])
    across = np.array([-blows[1], blows[0]])
    if len(near) == 1:
        g = near[0]
        e.flight = g + b["clear_of_grasp_m"] * 1.2 * across * (1 if across[0] * g[0] + across[1] * g[1] >= 0 else -1)
    else:                                             # beyond the farthest of them, across the wind
        aside, along = ([v[0] * g[0] + v[1] * g[1] for g in near] for v in (across, blows))
        way = 1 if sum(aside) >= 0 else -1
        e.flight = blows * sum(along) / len(along) + across * way * (max(way * v for v in aside) + b["clear_of_grasp_m"] * 1.2)
    sides = {math.copysign(1, g[1]) for g in near if abs(g[1]) >= 1e-3}
    e.branch_pos, e.branch_turn = None, 0.0
    for _ in range(400 if e.branch and len(sides) < 2 else 0):                                                        # with the gripper going to both sides there is no place for it
        side = -next(iter(sides)) if sides else 1 if r.random() < 0.5 else -1
        at, turn = np.array([r.uniform(*b["x_m"]), side * r.uniform(*b["y_m"]), r.uniform(*b["over_table_m"])]), r.uniform(0, 2 * math.pi)
        L = place(np.array(_ENV.c["branch_leaves"]), at[:2], turn) + [0, 0, at[2]]                               # the centre of each of its leaves, over the table
        rim = np.concatenate([L + [b["leaf_m"] * math.cos(k), b["leaf_m"] * math.sin(k), 0.0] for k in np.arange(0, 6.2, 0.785)])
        if all(np.hypot(L[:, 0] - g[0], L[:, 1] - g[1]).min() > b["clear_of_grasp_m"] for g in near) and (tool.height(rim) < rim[:, 2] - b["leaf_m"]).all():
            e.branch_pos, e.branch_turn = at + [0, 0, _ENV.c["table_z"] + e.raise_m], turn
            return
    if e.branch:
        e.misses.append("a branch")


# ------------------------------------------------------------------------------------------------ putting it in the scene
def _light(e):
    p, c, u = _ENV.p, _ENV.c, e.u
    dome, sun = "/World/Luces/ambiente", A + "/sun"
    for i in range(c["tubes"]):
        _show(f"/World/Luces/techo_{i}", not e.outdoor)
    e.sun_I = 0.0
    if not e.outdoor:
        _set(dome, "inputs:texture:file", Sdf.AssetPath(""))
        _set(dome, "inputs:enableColorTemperature", True)
        _set(dome, "inputs:intensity", float(c["dome_lab"] * e.tubes.mean()))
        for i in range(c["tubes"]):
            _set(f"/World/Luces/techo_{i}", "inputs:intensity", float(c["ceiling_lab"] * e.tubes[i]))
            _set(f"/World/Luces/techo_{i}", "inputs:colorTemperature", float(c["temperature_lab"] + e.kelvin))
        _set(dome, "inputs:colorTemperature", float(c["temperature_lab"] + e.kelvin))
        _show(sun, False)
        return
    x, q = p["outdoor"], c["skies"][e.sky]
    _set(dome, "inputs:texture:file", Sdf.AssetPath(q["file"]))
    _set(dome, "inputs:enableColorTemperature", False)
    _set(dome, "inputs:intensity", float(x["sky_intensity"]))
    _set(dome, "xformOp:rotateZ", float(e.sky_yaw))
    _show(sun, e.sun_dir is not None)
    if e.sun_dir is None:
        return
    _set(sun, "xformOp:orient", Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*e.sun_dir.tolist())).GetQuat())
    tint = x["sun_tint"] * (0.7 + 0.6 * u["tint"])
    _set(sun, "inputs:color", Gf.Vec3f(*(1 + tint * (np.array(q["sun_color"]) - 1)).clip(0.05, 3).tolist()))
    _set(sun, "inputs:angle", float(0.6 + 5 * e.cloudiness ** 2))
    e.sun_I = e.sun_ratio * x["sky_intensity"] * q["horizontal_light"] / (math.pi * e.sun_dir[2])       # see prepare_sky.py


def _tipped_deg(e):
    """Degrees between how the tool was asked for and how it is now, leaving out the yaw on the table."""
    q = _bodies()[e.tool].get_world_poses()[1]
    q = np.asarray(q.numpy() if hasattr(q, "numpy") else q, float)[0]
    up = Gf.Rotation(Gf.Quatd(*map(float, e.b["rest_quat"])).GetInverse()).TransformDir(Gf.Vec3d(0, 0, 1))
    return math.degrees(math.acos(min(max(Gf.Rotation(Gf.Quatd(*q.tolist())).TransformDir(up)[2], -1.0), 1.0)))


def _objects(e):
    p, c, rng, u = _ENV.p, _ENV.c, np.random.default_rng([e.seed, 80]), e.u
    (dx, dy), top, t = e.table, c["table_z"] + e.raise_m, _carry(e)([0.0, 0.0])
    for path in ("/World/Mesa", "/World/Marcadores"):
        _set(path, "xformOp:translate", Gf.Vec3d(float(t[0]), float(t[1]), e.raise_m))
        _set(path, "xformOp:rotateZ", float(e.table_yaw))
    if not e.ref or _ENV.ep is not None:              # when the world opens the tool is already in its place
        _bodies()
        here = {t.tool: t for t in _on_table(e)}
        for path, b in c["tools"].items():
            t = here.get(path)
            if t:
                (x, y, z), yaw = _rest(t)
                _move_tool(path, [x, y, z + 0.002], yaw, t.b["rest_quat"])
            else:
                _move_tool(path, b["waiting"], 0.0)
            _show(path, bool(t))
            if b.get("straps") and t:
                up = Gf.Rotation(Gf.Quatd(*map(float, t.b["rest_quat"])).GetInverse()).TransformDir(Gf.Vec3d(0, 0, 1))[2] > 0
                for k, yes in zip(b["straps"], (up, not up)):
                    _show(k, yes)
    # Tablecloth: relief, tone and dirt
    k = "/World/Materiales/mantel/Shader"
    e.tablecloth = None if e.ref else int(u["tablecloth"] * len(c["cloth_photos" if e.real else "cloth_normals"]))
    _set(k, "inputs:diffuse_texture", Sdf.AssetPath(c["cloth_photos"][e.tablecloth] if e.real else ""))
    _set(k, "inputs:normalmap_texture", Sdf.AssetPath(c["cloth_normals"][e.tablecloth if e.outdoor else 0]))
    _set(k, "inputs:bump_factor", float(c["cloth_relief"] if e.ref else (p["real_table"]["relief"] if e.real else _between(p["tablecloth"]["relief"], u["relief"]))))
    for kind, rgb in p["real_table" if e.real else "outdoor"]["covers_rgb"].items():
        _set(f"/World/Materiales/cover_{kind}/Shader", "inputs:diffuse_color_constant", Gf.Vec3f(*map(float, rgb)))
    tone = _between(p["tablecloth"]["tone"], u["tone"]) if e.outdoor else 1.0
    warm = p["tablecloth"]["warmth"] * (2 * u["warmth"] - 1) if e.outdoor else 0.0
    _set(k, "inputs:diffuse_color_constant", Gf.Vec3f(*(np.array(c["cloth_color"]) * tone * [1 + warm, 1, 1 - warm]).clip(0, 0.95).tolist()))
    # What covers the ArUco, and the loose leaves
    for i, cover in enumerate(e.covers):
        for kind in ("paper", "cloth", "leaves"):
            _show(f"{A}/cover_{i}/{kind}", bool(cover) and cover[0] == kind)
        _set(f"{A}/cover_{i}", "xformOp:translate", Gf.Vec3d(*(map(float, cover[1]) if cover else (0.0, 0.0)), top))
        _set(f"{A}/cover_{i}", "xformOp:rotateZ", math.degrees(cover[2]) if cover else 0.0)
    pos, rot, scale, kinds = e.loose
    e.loose = pos + [0.0, 0.0, top], rot
    _show(A + "/loose", bool((scale > 1e-3).any()))
    _set_leaves(A + "/loose", *e.loose, scale, kinds)
    if e.tool:                                        # how the tool lies, to carry along the leaves that are on it
        (x, yaw), (w, *v) = _rest(e), e.b["rest_quat"]
        h = math.radians(yaw) / 2
        e.rest = Gf.Vec3d(*x), Gf.Quatd(math.cos(h), 0.0, 0.0, math.sin(h)) * Gf.Quatd(float(w), *map(float, v))
        e.leaves_at = np.array([*e.rest[0], *e.rest[1].GetImaginary(), e.rest[1].GetReal()])[None]
    # Foliage between the table and the sun: it throws its shadow on the table without entering the image
    _show(A + "/foliage", e.foliage)
    if e.foliage:
        n, d = p["foliage"]["leaves"], e.sun_dir
        g = max(3, int(26 * (0.25 + 0.75 * u["foliage"])))
        base = np.c_[rng.uniform(0.35, 1.15, g) + dx, rng.uniform(-0.42, 0.40, g) + dy, np.full(g, top)]
        twigs = base + d * rng.uniform(*p["foliage"]["distance_m"], g)[:, None]
        e.foliage_pos = twigs[rng.integers(0, g, n)] + rng.normal(0, 0.075, (n, 3))
        e.foliage_rot = np.c_[rng.uniform(-55, 55, n), rng.uniform(-55, 55, n), rng.uniform(0, 360, n)]
        e.foliage_phase = rng.uniform(0, 2 * math.pi, (n, 3))
        _set_leaves(A + "/foliage", e.foliage_pos, e.foliage_rot, rng.uniform(0.04, 0.085, n), rng.integers(0, 2, n))
    # A branch between the camera and the table, beside the way of the gripper
    e.branch = e.branch and e.branch_pos is not None
    _show(A + "/branch", e.branch)
    if e.branch:
        _set(A + "/branch", "xformOp:translate", Gf.Vec3d(*e.branch_pos.tolist()))
        _set(A + "/branch", "xformOp:rotateZ", math.degrees(e.branch_turn))
    _show(A + "/passerby", False)
    _show(A + "/flying", False)
    e.flights = [] if e.wind < 0.15 else list(np.cumsum(rng.exponential(p["wind"]["flying_leaf_every_s"] / e.wind, 12)))


def _bodies():
    """The rigid bodies of ALL the tools, before moving any: creating one makes PhysX read the scene again and put the others back in the pose of the file. With several tools, the first
    request left its own unmoved (and the table went through it when raised)."""
    from isaacsim.core.experimental.prims import RigidPrim
    for path, d in _ENV.c["tools"].items():
        if path not in _ENV.bodies:
            _ENV.bodies[path] = RigidPrim(path + "/cuerpo" if d.get("hinge") else path)
            if d.get("hinge"):                        # hinged shears are two bodies: open, both have the same pose
                _ENV.arms[path] = RigidPrim(path + "/brazo")
    return _ENV.bodies


def _pose(body):
    """Position (Gf.Vec3d) and orientation (Gf.Quatd) of a rigid body, now."""
    p, q = (np.asarray(v.numpy() if hasattr(v, "numpy") else v, float)[0] for v in body.get_world_poses())
    return Gf.Vec3d(*p.tolist()), Gf.Quatd(*q.tolist())


def _hinge_deg(e):
    """How many degrees the shears have closed since they were open. ``None`` if the tool has no hinge."""
    if not (e.tool and e.b.get("hinge")):
        return None
    (_, a), (_, b) = _pose(_bodies()[e.tool]), _pose(_ENV.arms[e.tool])
    return 2 * math.degrees(math.acos(min(abs((a.GetInverse() * b).GetReal()), 1.0)))


def _spring(e):
    """The spring of hinged shears, stretched between their two halves. It is only seen: the hinge makes the force."""
    b, path = e.b["hinge"], e.tool
    (pc, qc), (pb, qb) = _pose(_bodies()[path]), _pose(_ENV.arms[path])
    a0, b0 = np.array(b["resorte_cuerpo_m"]), np.array(b["resorte_brazo_m"])
    a1 = np.array(pc + Gf.Rotation(qc).TransformDir(Gf.Vec3d(*a0.tolist())))
    b1 = np.array(pb + Gf.Rotation(qb).TransformDir(Gf.Vec3d(*b0.tolist())))
    base = lambda u, z: np.stack([u, np.cross(z, u), z])                       # rows: along, sideways, up
    l0, l1 = np.linalg.norm(b0 - a0), np.linalg.norm(b1 - a1)
    u1, z1 = (b1 - a1) / l1, np.array(Gf.Rotation(qc).TransformDir(Gf.Vec3d(0, 0, 1)))
    z1 = z1 - u1 * (z1 @ u1)
    m = np.eye(4)
    m[:3, :3] = base((b0 - a0) / l0, np.array([0.0, 0.0, 1.0])).T @ np.diag([l1 / l0, 1.0, 1.0]) @ base(u1, z1 / np.linalg.norm(z1))
    m[3, :3] = a1 - a0 @ m[:3, :3]
    root = UsdGeom.XformCache().GetLocalToWorldTransform(omni.usd.get_context().get_stage().GetPrimAtPath(path))
    _set(path + "/resorte", "xformOp:transform", Gf.Matrix4d(*m.flatten().tolist()) * root.GetInverse())


def _carry_leaves(e):
    """The leaves on the tool go with it: if it slides, rolls or closes, they do not stay floating where they were."""
    parts = [_pose(c) for c in (_bodies()[e.tool], _ENV.arms.get(e.tool)) if c is not None]
    now = np.array([[*p, *q.GetImaginary(), q.GetReal()] for p, q in parts])
    if np.abs(now - e.leaves_at).max() < 2e-4:
        return
    (pos, rot), e.leaves_at, (p0, q0) = e.loose, now, e.rest
    P, Q = pos.copy(), rot.copy()
    for i in np.flatnonzero(e.mounted >= 0):
        p, q = parts[e.mounted[i]]
        d = q * q0.GetInverse()
        P[i] = p + Gf.Rotation(d).TransformDir(Gf.Vec3d(*pos[i].tolist()) - p0)
        r = d * Gf.Quatd(float(rot[i][3]), *rot[i][:3].tolist())
        Q[i] = [*r.GetImaginary(), r.GetReal()]
    _set_leaves(A + "/loose", P, Q)


def _move_tool(path, pos, yaw_deg, rest_quat=(1.0, 0.0, 0.0, 0.0)):
    """With the physics running it moves the rigid body; otherwise, its transform. ``rest_quat``: how it is rolled, before the yaw on the table."""
    pos, h = [float(v) for v in pos], math.radians(yaw_deg) / 2
    q = Gf.Quatd(math.cos(h), 0.0, 0.0, math.sin(h)) * Gf.Quatd(*map(float, rest_quat))
    rot = [q.GetReal(), *q.GetImaginary()]
    try:
        for c in filter(None, (_bodies()[path], _ENV.arms.get(path))):
            c.set_world_poses(np.array([pos], np.float32), np.array([rot], np.float32))
            c.set_velocities(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32))
    except Exception:  # noqa: BLE001 - the physics is not ready
        _set(path, "xformOp:translate", Gf.Vec3d(*pos))


def _session():
    """The changes go to the session layer: the world's file is never modified."""
    st = omni.usd.get_context().get_stage()
    return Usd.EditContext(st, st.GetSessionLayer())


def apply(seed, scene="auto", conditions=None, **tool):
    e = _episode(seed, scene, conditions, **tool)
    _plan_covers(e)
    with _session():
        _light(e)
        _objects(e)
    _ENV.ep, _ENV.t, _ENV.frame = e, 0.0, 0
    _shared().imagen = {"automatica": not e.ref, "objetivo": e.target, "bruma": e.haze, "motas": e.specks, "viento": e.wind, "semilla": e.seed, "reinicio": True, "since": _now(),      # read by camera_node.py
                        "blancos": 0.0 if e.ref else (1.0 if e.real else _ENV.p["camera"]["white_strength"]), "real": not e.ref, "rojo": e.red}
    with _session():
        _continuous(e, 0.0)
    return e


def _continuous(e, t):
    if e.outdoor and e.sun_I > 0:
        k = 1.0
        for a, b, c_, d, dim in e.clouds:
            if a < t < d:
                x = (t - a) / (b - a) if t < b else (1.0 if t < c_ else (d - t) / (d - c_))
                k = 1 - (1 - dim) * x * x * (3 - 2 * x)
        _set(A + "/sun", "inputs:intensity", float(e.sun_I * k))
        e.cloud = k
    w = e.wind
    gust = w * (0.55 + 0.45 * math.sin(0.55 * t + e.u["wind"] * 6) * math.sin(0.23 * t + 1)) if w else 0.0
    blows = np.array([math.cos(e.wind_az), math.sin(e.wind_az), 0.0])
    if e.foliage and w and _ENV.frame % 2 == 0:
        sway = np.sin(2 * math.pi * np.array([0.7, 1.1, 1.6]) * t + e.foliage_phase)
        _set_leaves(A + "/foliage", e.foliage_pos + gust * (0.05 * sway[:, :1] * blows + 0.05 * blows + 0.012 * sway), e.foliage_rot + 24 * gust * sway)
    if e.branch and w:
        _set(A + "/branch", "xformOp:translate", Gf.Vec3d(*(e.branch_pos + 0.02 * gust * np.array([math.sin(5 * t), math.sin(6.3 * t + 1), 0.3 * math.sin(4 * t)])).tolist()))
    flight = next((v for v in e.flights if v < t < v + 1.2), None)
    if flight is not None:
        s = (t - flight) * (0.9 + 0.8 * w) - 0.7
        q = np.array([*e.flight, _ENV.c["table_z"] + e.raise_m + max(0.215, e.highest + 0.09)]) + s * blows + [0, 0, 0.05 * math.sin(9 * t)]            # higher than the tool, and beyond it
        _set(A + "/flying", "xformOp:translate", Gf.Vec3d(*q.tolist()))
        _set(A + "/flying", "xformOp:rotateXYZ", Gf.Vec3f(400 * t % 360, 260 * t % 360, 0))
    if getattr(e, "_flies", None) != (flight is not None):
        e._flies = flight is not None
        _show(A + "/flying", e._flies)
    if e.passerby:
        center, side, v, t0 = e.passerby
        s = (t - t0) * v - 1.6
        q, inside = center + side * s, -1.6 <= s <= 1.6
        if inside:
            _set(A + "/passerby", "xformOp:translate", Gf.Vec3d(float(q[0]), float(q[1]), 0.0))
        if getattr(e, "_walks", None) != inside:
            e._walks = inside
            _show(A + "/passerby", inside)
    # The camera shakes only in the image: the robot's state does not see it
    v = _ENV.p["wind"]
    if w or _ENV.shaken:                              # the first time without wind, it takes away the turn that the scene before left on the camera (2027-01-01)
        n = lambda k: math.sin(2 * math.pi * (3.1 + 1.7 * k) * t + k) * 0.6 + math.sin(2 * math.pi * (6.3 + 0.9 * k) * t + 2 * k) * 0.4
        mm, deg = v["shake_mm"] * gust, v["shake_deg"] * gust
        R = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), deg * n(0)) * Gf.Rotation(Gf.Vec3d(0, 1, 0), deg * n(1)) * Gf.Rotation(Gf.Vec3d(0, 0, 1), deg * n(2)))
        R.SetTranslateOnly(Gf.Vec3d(*(1e-3 * mm * np.array([n(3), n(4), n(5)])).tolist()))
        _set(_ENV.c["camera"], "xformOp:transform", R * _ENV.cam0)
        _ENV.shaken = bool(w)


def _now():
    """Simulated time (s) since the simulator was opened."""
    from isaacsim.core.simulation_manager import SimulationManager
    return SimulationManager._simulation_manager_interface.get_simulation_time_monotonic()


def _grasp_now(e):
    """Where the grasp point is NOW (the tool can move): position in link_base and quaternion. x = where the fingers close; y = axis of the part.
    In hinged shears, halfway between the two halves: they turn opposite ways when they close, and that point does not move."""
    b, L = e.b, [_pose(c) for c in (_bodies()[e.tool], _ENV.arms.get(e.tool)) if c is not None]
    p = sum((p + Gf.Rotation(q).TransformDir(Gf.Vec3d(*b["grasp"])) for p, q in L), Gf.Vec3d(0)) / len(L)
    v = [np.array([q.GetReal(), *q.GetImaginary()]) for _, q in L]
    q = sum(x if x @ v[0] >= 0 else -x for x in v)
    o = Gf.Quatd(*(q / np.linalg.norm(q)).tolist()) * Gf.Quatd(*b["quat"])
    return (p[0], p[1], p[2] - _ENV.c["base_z"]), o


def _publish_grasp(e):
    p, o = _grasp_now(e)
    m = _ENV.Pose()
    ns = int(round(_now() * 1e9))
    m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id = ns // 10**9, ns % 10**9, "link_base"
    m.pose.position.x, m.pose.position.y, m.pose.position.z = p
    m.pose.orientation.w, (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z) = o.GetReal(), o.GetImaginary()
    _ENV.pub_grasp.publish(m)


def _state(e, ready):
    """Everything asked for and applied: it goes to the state topic and into each recorded demonstration."""
    return {"seed": e.seed, "scene": e.scene, "scene_sha": e.scene_sha, "ready": ready, "conditions": e.conditions, "misses": e.misses, "table_dx_dy_m": list(e.table), "table_yaw_deg": round(e.table_yaw, 2), "raise_m": e.raise_m,
            "tool": e.tool and e.tool.split("/")[-1], "rest_pose": e.rest_pose, "roll_deg": None if e.rest_pose is None else e.b["rest_poses"][e.rest_pose]["roll_deg"], "grasp": e.grasp,
            "aruco_hidden": e.hidden, "aruco_hidden_by_tool": e.hidden_by_tool, "leaves": {"on_tool": e.on_tool, "on_table": e.on_table}, "sky": e.sky,
            "sun": None if e.sun_dir is None else {"elevation_deg": round(e.elevation, 1), "azimuth_deg": round(math.degrees(math.atan2(e.sun_dir[1], e.sun_dir[0])) % 360, 1), "sun_sky_ratio": round(e.sun_ratio, 2)},
            "clouds_s": [round(q[0], 1) for q in e.clouds if q[0] < 30], "passerby_s": round(e.passerby[3], 1) if e.passerby else None, "wind": round(e.wind, 2), "haze": round(e.haze, 3), "specks": e.specks,
            "tablecloth": e.tablecloth, "draw": {k: round(v, 4) for k, v in e.u.items()},
            "others": [{"tool": t.tool.split("/")[-1], "xy": t.pose_xy, "yaw": t.pose_yaw, "rest_pose": t.rest_pose, "reach": t.reach, "grasp": t.grasp} for t in e.others]}


def _publish(e, ready):
    if _ENV.node is not None:
        from std_msgs.msg import String
        _ENV.pub.publish(String(data=json.dumps(_state(e, ready))))


def setup(db):
    _ENV.p, _ENV.c = json.loads(db.inputs.params), json.loads(db.inputs.cell)
    _ENV.bodies, _ENV.arms, _ENV.cache, _ENV.request, _ENV.refused = {}, {}, {}, None, None
    root = omni.usd.get_context().get_stage().GetRootLayer()
    for q in _ENV.c["skies"].values():
        q["file"] = root.ComputeAbsolutePath(q["file"])
    for k in ("cloth_normals", "cloth_photos"):
        _ENV.c[k] = [root.ComputeAbsolutePath(x) for x in _ENV.c[k]]
    _ENV.cam0 = Gf.Matrix4d(_attr(_ENV.c["camera"], "xformOp:transform").Get())
    topics = _ENV.p["topics"]
    try:
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String
        if not rclpy.ok():
            rclpy.init()
        _ENV.node = rclpy.create_node("cell_environment")
        _ENV.pub = _ENV.node.create_publisher(String, topics["state"], QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        from geometry_msgs.msg import PoseStamped
        _ENV.pub_grasp, _ENV.Pose = _ENV.node.create_publisher(PoseStamped, topics["grasp"], 10), PoseStamped
        _ENV.node.create_subscription(String, topics["command"], lambda m: setattr(_ENV, "request", m.data), 5)
    except Exception as x:  # noqa: BLE001 - without ROS the environment works just the same
        print("[environment] no ROS:", x, flush=True)
    apply(_ENV.p["initial"]["seed"], _ENV.p["initial"]["scene"])


def compute(db):
    if _ENV.node is not None:
        import rclpy
        rclpy.spin_once(_ENV.node, timeout_sec=0)
    if _ENV.request is not None:
        text, _ENV.request, _ENV.refused = _ENV.request, None, None
        try:
            q = json.loads(text)
            apply(int(q.pop("seed", 0)), q.pop("scene", "auto"), q.pop("conditions", None), **q)
            _publish(_ENV.ep, False)
        except (ValueError, KeyError, TypeError) as x:
            _ENV.refused = f"{x!r} in {text[:160]}"
            print("[environment] refused:", _ENV.refused, flush=True)
    e = _ENV.ep
    _ENV.frame += 1
    _ENV.t += db.inputs.dt
    with _session():
        _continuous(e, _ENV.t)
        hinged = [t for t in _on_table(e) if t.b.get("hinge")] if e.tool else []
        if e.tool and _ENV.frame > 1 and (hinged or (e.mounted >= 0).any()):
            try:
                if (e.mounted >= 0).any():
                    _carry_leaves(e)
                for t in hinged:
                    _spring(t)
            except Exception as x:  # noqa: BLE001 - in the first frames the physics gives no poses yet
                if _ENV.frame == int(db.inputs.ready_frames):
                    print("[environment] the spring or the leaves do not move:", x, flush=True)
    if _ENV.node is not None and e.tool and _ENV.frame > 1:
        try:
            _publish_grasp(e)
        except Exception as x:  # noqa: BLE001 - in the first frames the physics gives no poses yet
            if _ENV.frame == int(db.inputs.ready_frames):
                print("[environment] no pose of the tool:", x, flush=True)
    # DLSS keeps the previous frames: without this reset a trace of the last scene (what was covered, the tool that moved) stays for hundreds of frames. Twice: when the objects change and
    # once the textures have loaded.
    if _ENV.frame in (2, 5, 13, 16):
        carb.settings.get_settings().set("/rtx-transient/post/dlss/forceParamReset", _ENV.frame in (2, 13))
    if _ENV.frame == int(db.inputs.ready_frames):            # the texture of the sky and the exposure have settled
        _publish(e, True)
    return True


def cleanup(db):
    if _ENV.node is not None:
        _ENV.node.destroy_node()
    _ENV.node = _ENV.ep = None
