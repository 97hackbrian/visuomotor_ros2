#!/usr/bin/env python3
"""From a recipe with percentages to an exact batch of demonstrations: what each one gets. No Isaac and no ROS (asked for by the user, 2026-12-31).

    python3 tools/sim/celda_xarm5/demo_recipe.py --demos 500                               # how many of each thing
    python3 tools/sim/celda_xarm5/demo_recipe.py --demos 500 --csv batch.csv               # the whole batch, one row per demonstration
    python3 tools/sim/celda_xarm5/demo_recipe.py --report datasets/raw_sim/<name>          # what was really recorded, against the plan

The recipe is ``demo_recipe.yaml`` (or another one, with --recipe). **The percentages are met exactly**, not on average: 10 % of 500 is 50. They are also spread evenly: every tool gets the same
share of everything (give or take one), and so do the first half of the batch and the second, in case it is cut short or recorded on two computers. What a demonstration gets from one group says
nothing about what it gets from another: of several random orders, the one that ties them the least is used. Same recipe, same seed and same number: always the same batch.
"""
import argparse
import collections
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
OPTIONS = {"table": ("low", "raised"), "scene": ("real_table", "outdoor"), "aruco": ("uncovered", "partial", "covered"), "leaves_on_tool": ("none", "one", "several"),
           "wind": ("none", "light", "strong"), "dust": ("absent", "present"), "branch": ("absent", "present"), "passerby": ("absent", "present")}
COVERS = {"real_table": ("paper", "cloth"), "outdoor": ("paper", "cloth", "leaves")}
OUTDOOR_ONLY = ("leaves_on_tool", "wind", "dust", "branch")
SEEDS_PER_TOOL = 1000


def _group(name, d, options):
    if not isinstance(d, dict) or not d:
        raise ValueError(f"recipe, {name}: missing, or not a list of options with their percentage")
    if extra := set(d) - set(options):
        raise ValueError(f"recipe, {name}: unknown {', '.join(sorted(map(str, extra)))}; the options are {', '.join(options)}")
    p = {k: float(d.get(k, 0)) for k in options}
    if min(p.values()) < 0 or abs(sum(p.values()) - 100) > 1e-6:
        raise ValueError(f"recipe, {name}: the percentages add up to {sum(p.values()):g}, not 100")
    return p


def load(recipe=HERE / "demo_recipe.yaml", environment=HERE / "environment_params.yaml"):
    """The recipe, checked. Both arguments can be files or dictionaries already read."""
    r, env = (q if isinstance(q, dict) else yaml.safe_load(Path(q).read_text()) for q in (recipe, environment))
    if extra := set(r) - {"seed", "tool", "rest_pose", "aruco_cover", "lighting", *OPTIONS}:
        raise ValueError(f"recipe: unknown group {', '.join(sorted(extra))}")
    out = {"seed": int(r["seed"]), "tool": _group("tool", r["tool"], tuple(r["tool"]))} | {k: _group(k, r.get(k), o) for k, o in OPTIONS.items()}
    out["aruco_cover"] = {s: _group(f"aruco_cover.{s}", r.get("aruco_cover", {}).get(s), o) for s, o in COVERS.items()}
    out["lighting"] = {s: _group(f"lighting.{s}", r.get("lighting", {}).get(s), tuple(env["lighting"][s])) for s in OPTIONS["scene"]}
    rest = r.get("rest_pose", "equal")
    if rest != "equal":
        rest = {k: [float(x) for x in v] for k, v in rest.items()}
        for k, v in rest.items():
            if k not in out["tool"] or min(v) < 0 or abs(sum(v) - 100) > 1e-6:
                raise ValueError(f"recipe, rest_pose.{k}: unknown tool, or the percentages do not add up to 100")
    return {**out, "rest_pose": rest, "passerby_lighting": list(env["passerby"]["lighting"])}


def fingerprint(recipe):
    """sha256 of a loaded recipe: two files written differently that ask for the same give the same one."""
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def quotas(p, n):
    """How many of ``n`` each option gets: the whole part, and what is left goes to the ones that were short by the most."""
    x = {k: v * n / 100 for k, v in p.items()}
    q = {k: int(v + 1e-9) for k, v in x.items()}
    for k in sorted(x, key=lambda k: q[k] - x[k])[: n - sum(q.values())]:
        q[k] += 1
    return q


def deal(strata, p, rng, window=10):
    """An option for each number in ``strata`` (lists): the exact quota overall, its share give or take one in each list, and nearly the same share in any stretch. -> {number: option}"""
    everyone = [i for s in strata for i in s]
    n, options = len(everyone), list(p)
    q = np.array(list(quotas(p, n).values()), float)
    given, out = np.zeros(len(options)), np.empty(n, int)
    for j in range(n):
        out[j] = np.argmax(np.where(given < q, q * (j + 1) / n - given + 1e-6 * rng.random(len(options)), -np.inf))
        given[out[j]] += 1
    a = 0
    for s in strata:                                                           # random order within short stretches: two groups with the same rhythm would be tied
        for k in range(a, a + len(s), window):
            e = min(k + window, a + len(s))
            out[k:e] = rng.permutation(out[k:e])
        a += len(s)
    return {i: options[k] for i, k in zip(everyone, out)}


def _draw(r, n, rest_poses, rng):
    R = [{"demo": i} for i in range(n)]

    def put(key, p, where=lambda d: True, within=(), window=10):
        """Deals ``p`` among those that meet ``where``, evenly in each combination of ``within``."""
        g = collections.defaultdict(list)
        for d in R:
            if where(d):
                g[tuple(str(d[k]) for k in within)].append(d["demo"])
        return {d["demo"]: v for d, v in ((R[i], v) for i, v in deal([g[k] for k in sorted(g)], p, rng, window).items())} if g else {}

    def fill(key, *a, **k):
        out = put(key, *a, **k)
        for d in R:
            d[key] = out.get(d["demo"], d.get(key))
    fill("tool", r["tool"], window=1)                                          # they take turns
    fill("scene", r["scene"], within=("tool",))
    fill("table", r["table"], within=("tool", "scene"))
    for d in R:
        d["rest_pose"] = None
    for tool, k in (rest_poses or {}).items():
        if k and r["tool"].get(tool):
            p = r["rest_pose"].get(tool) if isinstance(r["rest_pose"], dict) else None
            if p is not None and len(p) != k:
                raise ValueError(f"recipe, rest_pose.{tool}: the world has {k} rest poses")
            fill("rest_pose", dict(enumerate(p or [100 / k] * k)), lambda d: d["tool"] == tool, ("scene", "table"))  # noqa: B023
    for s in COVERS:
        fill("lighting", r["lighting"][s], lambda d: d["scene"] == s, ("tool",))  # noqa: B023
    for m in (1, 2):
        fill(f"aruco_{m}", r["aruco"], within=("scene", "tool"))
        for s in COVERS:
            fill(f"aruco_{m}_cover", r["aruco_cover"][s], lambda d: d["scene"] == s and d[f"aruco_{m}"] != "uncovered", (f"aruco_{m}",))  # noqa: B023
    for k in OUTDOOR_ONLY:
        fill(k, r[k], lambda d: d["scene"] == "outdoor", ("tool",) if k in ("leaves_on_tool", "branch") else ("lighting",))
    fill("passerby", r["passerby"], lambda d: d["scene"] == "outdoor" and d["lighting"] in r["passerby_lighting"], ("lighting",))
    return R


def association(R, pairs=False):
    """How much one group says about another within each scene, from 0 (nothing) to 1 (everything): the highest Cramér's V of any two, minus what pure chance would give. ``pairs``: that of each pair."""
    out = {}
    for s, a, b in itertools.product(COVERS, *[[k for k in R[0] if k not in ("demo", "scene", "turn", "seed")]] * 2):
        x = [(str(d[a]), str(d[b])) for d in R if d["scene"] == s and d[a] is not None and d[b] is not None] if a < b and {a, b} != {"tool", "rest_pose"} else []
        A, B = sorted({q[0] for q in x}), sorted({q[1] for q in x})
        if min(len(A), len(B)) < 2:
            continue
        T = np.zeros((len(A), len(B)))
        np.add.at(T, ([A.index(q[0]) for q in x], [B.index(q[1]) for q in x]), 1)
        E = T.sum(1, keepdims=True) * T.sum(0, keepdims=True) / T.sum()
        phi, free = ((T - E) ** 2 / E).sum() / T.sum(), (len(A) - 1) * (len(B) - 1) / max(T.sum() - 1, 1)
        out[s, a, b] = float(np.sqrt(max(phi - free, 0) / (min(T.shape) - 1)))
    return out if pairs else max(out.values(), default=0.0)


def batch(recipe, n, rest_poses=None, orders=40):
    """The ``n`` demonstrations of a loaded recipe. ``rest_poses``: how many natural poses each tool has in the world ({sickle: 2, …}); without it, ``rest_pose`` stays None."""
    R = min((_draw(recipe, n, rest_poses, np.random.default_rng([recipe["seed"], n, k])) for k in range(orders)), key=association)
    names, count = sorted(recipe["tool"]), collections.Counter()
    for d in R:
        t = d["tool"]
        d["turn"] = count[t]                                                   # which one of that tool it is: the place on the table is drawn with it (pose_draw.py)
        if d["turn"] >= SEEDS_PER_TOOL:
            raise ValueError(f"more than {SEEDS_PER_TOOL} demonstrations of {t}: the environment seeds would repeat")
        d["seed"] = recipe["seed"] + SEEDS_PER_TOOL * names.index(t) + d["turn"]
        count[t] += 1
    return R


def conditions(d):
    """What the environment node needs from a row (environment_node.py). The rest (when each cloud passes, the tone of the cloth, the exact breeze) comes from the seed."""
    c = {"lighting": d["lighting"], "aruco": [d["aruco_1"], d["aruco_2"]], "aruco_cover": [d["aruco_1_cover"], d["aruco_2_cover"]]}
    return c if d["scene"] != "outdoor" else c | {k: d[k] for k in OUTDOOR_ONLY} | {"passerby": d["passerby"] or "absent"}


_out = lambda d: d["scene"] == "outdoor"  # noqa: E731
GROUPS = (("tool", "all", lambda d: True), ("scene", "all", lambda d: True), ("table", "all", lambda d: True), ("aruco_1", "all", lambda d: True), ("aruco_2", "all", lambda d: True),
          ("aruco_1_cover", "aruco_1 partial or covered", lambda d: d["aruco_1"] != "uncovered"), ("aruco_2_cover", "aruco_2 partial or covered", lambda d: d["aruco_2"] != "uncovered"),
          ("lighting", "real_table", lambda d: not _out(d)), ("lighting", "outdoor", _out), *((k, "outdoor", _out) for k in OUTDOOR_ONLY), ("passerby", "outdoor with the sun high", lambda d: d["passerby"] is not None))


def table(R, planned=None):
    """How many there are of each option; with ``planned`` (what was asked for), both counts."""
    out = []
    for k, where, which in GROUPS:
        g = [d for d in R if which(d)]
        if not g:
            continue
        c, want = collections.Counter(d[k] for d in g), collections.Counter(d[k] for d in planned if which(d)) if planned else {}
        out.append(f"\n{k} ({where}: {len(g)})")
        for o in sorted({*c, *want}, key=str):
            out.append(f"  {str(o):<16}{c[o]:>5}   {100 * c[o] / len(g):5.1f} %" + (f"   {100 * c[o] / len(R):5.1f} % of all" if len(g) < len(R) else "")
                       + (f"   | planned {want[o]}{'' if c[o] == want[o] else '  <-- different'}" if planned else ""))
    return "\n".join(out)


def from_episode(m):
    """The row of a recorded episode, from its .json: what the environment node applied, not what it was asked for."""
    e = m["environment"]
    c, outdoor = e["conditions"], e["scene"] == "outdoor"
    d = {"demo": m["demo"], "tool": e["tool"], "scene": e["scene"], "table": "raised" if e["raise_m"] > 0.05 else "low", "rest_pose": e["rest_pose"], "lighting": c["lighting"]}
    for m_ in (0, 1):
        d |= {f"aruco_{m_ + 1}": c["aruco"][m_], f"aruco_{m_ + 1}_cover": c["aruco_cover"][m_]}
    return d | {k: c[k] if outdoor else None for k in OUTDOOR_ONLY} | {"passerby": (m.get("plan") or c)["passerby"] if outdoor else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", default=str(HERE / "demo_recipe.yaml"))
    ap.add_argument("--demos", type=int, default=500)
    ap.add_argument("--csv", type=Path, help="write the batch, one row per demonstration")
    ap.add_argument("--report", type=Path, help="folder of recorded raw episodes: counts what is there and compares it with its plan")
    a = ap.parse_args()
    if a.report:
        P = json.loads((a.report / "batch.json").read_text())
        R = [from_episode(json.loads(f.read_text())) for f in sorted(a.report.glob("episode_*.json"))]
        have = {d["demo"] for d in R}
        print(f"{len(R)} recorded of {len(P['demonstrations'])}; recipe {P['recipe_sha256'][:12]}, seed {P['recipe']['seed']}")
        print(table(R, [d for d in P["demonstrations"] if d["demo"] in have]))
        return
    r = load(a.recipe)
    R = batch(r, a.demos)
    print(f"{a.demos} demonstrations; recipe {fingerprint(r)[:12]}, seed {r['seed']}; strongest link between two groups: {association(R):.2f} (0 none, 1 total)")
    print(table(R))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(R[0]))
            w.writeheader()
            w.writerows(R)
        print("\nwritten", a.csv)


if __name__ == "__main__":
    try:
        main()
    except ValueError as x:
        sys.exit(str(x))
