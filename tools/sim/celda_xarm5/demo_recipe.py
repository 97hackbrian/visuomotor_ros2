#!/usr/bin/env python3
"""From a recipe with percentages to the exact catalogues of demonstrations: what each one gets. No Isaac and no ROS (asked for by the user, 2026-12-31 and 2027-01-01).

    python3 tools/sim/celda_xarm5/demo_recipe.py --per-tool 400                            # how many of each thing in each catalogue
    python3 tools/sim/celda_xarm5/demo_recipe.py --per-tool 400 --csv rows.csv             # every demonstration, one row each
    python3 tools/sim/celda_xarm5/demo_recipe.py --report datasets/raw_sim/<name>          # what was really recorded, against the plan

The recipe is ``demo_recipe.yaml`` (or another one, with --recipe). There is one catalogue per tool, and **each one meets the percentages exactly**, not on average: 30 % of 400 is 120. They are also
spread evenly along it, in case it is cut short or recorded on two computers. What a demonstration gets from one group says nothing about what it gets from another: of several random orders, the one
that ties them the least is used. Same recipe, same seed and same number: always the same catalogues.

In the demonstrations with all the tools on the table, two of them are within reach, and the same scene is recorded twice, once for each. The only thing that changes is which tool was asked for, so a
model cannot do without the selector, nor learn to go to the closest tool. Each of those scenes belongs to two catalogues (``shared``, and ``twin``: the other tool it is recorded for).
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
ARUCO = ("uncovered", "partial", "covered")
OPTIONS = {"tools_on_table": ("one", "all"), "table": ("low", "raised"), "scene": ("real_table", "outdoor"), "leaves_on_tool": ("none", "one", "several"),
           "wind": ("none", "light", "strong"), "dust": ("absent", "present"), "branch": ("absent", "present"), "passerby": ("absent", "present")}
COVERS = {"real_table": ("paper", "cloth"), "outdoor": ("paper", "cloth", "leaves")}
OUTDOOR_ONLY = ("leaves_on_tool", "wind", "dust", "branch")
SEEDS_PER_TOOL = 1000                                                          # of the environment: a block for each tool and, after them, the shared scenes
NOT_A_GROUP = ("demo", "scene", "tool", "turn", "seed", "shared", "twin", "pair", "rest_poses")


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
    if extra := set(r) - {"seed", "tools", "rest_pose", "aruco", "aruco_cover", "lighting", *OPTIONS}:
        raise ValueError(f"recipe: unknown group {', '.join(sorted(extra))}")
    if len(set(r["tools"])) != len(r["tools"]) or not r["tools"]:
        raise ValueError("recipe, tools: none, or one of them twice")
    out = {"seed": int(r["seed"]), "tools": sorted(r["tools"])} | {k: _group(k, r.get(k), o) for k, o in OPTIONS.items()}
    out["aruco"] = {s: _group(f"aruco.{s}", r.get("aruco", {}).get(s), ARUCO) for s in COVERS}
    out["aruco_cover"] = {s: _group(f"aruco_cover.{s}", r.get("aruco_cover", {}).get(s), o) for s, o in COVERS.items()}
    out["lighting"] = {s: _group(f"lighting.{s}", r.get("lighting", {}).get(s), tuple(env["lighting"][s])) for s in OPTIONS["scene"]}
    rest = r.get("rest_pose", "equal")
    if rest != "equal":
        rest = {k: [float(x) for x in v] for k, v in rest.items()}
        for k, v in rest.items():
            if k not in out["tools"] or min(v) < 0 or abs(sum(v) - 100) > 1e-6:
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


def missing(p, n, have):
    """How many of each option are still to be given among ``n`` rows when some of them, ``have``, already have theirs."""
    q = quotas(p, n)
    for k in have:
        q[k] -= 1
    while min(q.values()) < 0:                                                 # one that already has more than its share: another one gets less
        q[min(q, key=q.get)] += 1
        q[max(q, key=q.get)] -= 1
    return q


def deal(strata, q, rng, window=10):
    """An option for each number in ``strata`` (lists): exactly ``q`` of each overall, its share give or take one in each list, and nearly the same share in any stretch. -> {number: option}"""
    everyone = [i for s in strata for i in s]
    n, options, q = len(everyone), list(q), np.array(list(q.values()), float)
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


def _fill(r, R, rng, have=(), by=()):
    """Gives the rows ``R`` everything they do not have yet, but for the rest pose. ``have``: rows already complete that count toward the same percentages. ``by``: each value of these gets the same share."""
    given = set(R[0])

    def fill(key, p, where=lambda d: True, within=()):
        g = collections.defaultdict(list)
        for i, d in enumerate(R):
            if where(d):
                g[tuple(str(d[k]) for k in within)].append(i)
        if key not in given:
            n = sum(map(len, g.values()))
            out = deal([g[k] for k in sorted(g)], missing(p, n + sum(where(d) for d in have), [d[key] for d in have if where(d)]), rng) if n else {}
            for i, d in enumerate(R):
                d[key] = out.get(i, d.get(key))
    fill("scene", r["scene"], within=by)
    fill("table", r["table"], within=(*by, "scene"))
    for s in COVERS:
        here = lambda d: d["scene"] == s  # noqa: B023, E731
        fill("lighting", r["lighting"][s], here, ("table", *by))                # each light as often with the table low as raised
        for m in (1, 2):
            fill(f"aruco_{m}", r["aruco"][s], here, by)
            fill(f"aruco_{m}_cover", r["aruco_cover"][s], lambda d: d["scene"] == s and d[f"aruco_{m}"] != "uncovered", (f"aruco_{m}",))  # noqa: B023
    for k in OUTDOOR_ONLY:
        fill(k, r[k], lambda d: d["scene"] == "outdoor", by if k in ("leaves_on_tool", "branch") else ("lighting",))
    fill("passerby", r["passerby"], lambda d: d["scene"] == "outdoor" and d["lighting"] in r["passerby_lighting"], ("lighting",))
    return R


def _faces(r, tool, k):
    """The percentages of the rest poses of a tool that has ``k``."""
    p = r["rest_pose"].get(tool) if isinstance(r["rest_pose"], dict) else None
    if p is not None and len(p) != k:
        raise ValueError(f"recipe, rest_pose.{tool}: the world has {k} rest poses")
    return dict(enumerate(p or [100 / k] * k))


def _split(total, weight, tools, rng, most=None):
    """``total`` scenes among the pairs of tools, as their ``weight`` says, give or take one, and no more than ``most`` of each; of all the ways, one that leaves the tools the most even. -> {pair: how many}"""
    pairs, w = list(weight), sum(weight.values()) or 1
    out = {p: int(total * weight[p] / w + 1e-9) for p in pairs}
    ways = [pairs[i] for i in rng.permutation(len(pairs)) if most is None or most[pairs[i]] > out[pairs[i]]]
    uneven = lambda extra: np.ptp([sum(out[p] + (p in extra) for p in pairs if t in p) for t in tools])  # noqa: E731
    return {p: out[p] + (p in best) for best in [min(itertools.combinations(ways, total - sum(out.values())), key=uneven)] for p in pairs}


def _shared(r, n, rest_poses, rng, scene=None, table=None):
    """The scenes with all the tools on the table: ``n`` demonstrations for each tool, two for each scene. Every pair of tools within reach appears as many times as any other, give or take one."""
    tools = r["tools"]
    if len(tools) < 2:
        raise ValueError("recipe, tools_on_table: with a single tool there are no scenes with all of them")
    total = n * len(tools) // 2
    each = _split(total, dict.fromkeys(itertools.combinations(tools, 2), 1), tools, rng)
    S = collections.defaultdict(list)
    for s, k in quotas(scene or r["scene"], total).items():
        left = {p: each[p] - len(S[p]) for p in each}
        here = _split(k, each, tools, rng, each) if s != OPTIONS["scene"][-1] else left
        for h, m in quotas(table or r["table"], k).items():
            now = _split(m, here, tools, rng, here) if h != OPTIONS["table"][-1] else {p: here[p] - sum(x[0] == s for x in S[p]) for p in each}
            for p in each:
                S[p] += [(s, h)] * now[p]
    for p in S:                                                                # each pair goes through its cases evenly, and the pairs take turns
        order = deal([list(range(len(S[p])))], dict(collections.Counter(S[p])), rng)
        S[p] = [order[i] for i in range(len(S[p]))]
    turns = [(p, *S[p][i]) for i in range(max(map(len, S.values()))) for p in (list(S)[j] for j in rng.permutation(len(S))) if i < len(S[p])]
    R = _fill(r, [{"shared": i, "pair": p, "scene": s, "table": h} for i, (p, s, h) in enumerate(turns)], rng, by=("pair",))
    for d in R:
        d["rest_poses"] = dict.fromkeys(tools)
    for t in tools:                                                            # its faces, evenly where the robot goes to it and where it does not
        if k := (rest_poses or {}).get(t):
            for mine in (True, False):
                g = collections.defaultdict(list)
                for d in R:
                    if (t in d["pair"]) == mine:
                        g[d["scene"], d["table"]].append(d["shared"])
                n_ = sum(map(len, g.values()))
                for i, face in (deal([g[x] for x in sorted(g)], quotas(_faces(r, t, k), n_), rng) if n_ else {}).items():
                    R[i]["rest_poses"][t] = face
    return R


def _seen_from(d, tool):
    """The row of a shared scene in the catalogue of ``tool``."""
    return {"tool": tool, "tools_on_table": "all", "rest_pose": d["rest_poses"][tool], **{k: v for k, v in d.items() if k not in ("pair", "rest_poses")}, "twin": next(t for t in d["pair"] if t != tool), "turn": None}


def association(R, pairs=False):
    """How much one group says about another within each scene, from 0 (nothing) to 1 (everything): the highest Cramér's V of any two, minus what pure chance would give. ``pairs``: that of each pair."""
    out = {}
    for s, a, b in itertools.product(COVERS, *[[k for k in R[0] if k not in NOT_A_GROUP]] * 2):
        x = [(str(d[a]), str(d[b])) for d in R if d["scene"] == s and d[a] is not None and d[b] is not None] if a < b else []
        A, B = sorted({q[0] for q in x}), sorted({q[1] for q in x})
        if min(len(A), len(B)) < 2:
            continue
        T = np.zeros((len(A), len(B)))
        np.add.at(T, ([A.index(q[0]) for q in x], [B.index(q[1]) for q in x]), 1)
        E = T.sum(1, keepdims=True) * T.sum(0, keepdims=True) / T.sum()
        phi, free = ((T - E) ** 2 / E).sum() / T.sum(), (len(A) - 1) * (len(B) - 1) / max(T.sum() - 1, 1)
        out[s, a, b] = float(np.sqrt(max(phi - free, 0) / (min(T.shape) - 1)))
    return out if pairs else max(out.values(), default=0.0)


def catalogs(recipe, per_tool, rest_poses=None, orders=40):
    """The catalogues of a loaded recipe, with ``per_tool`` demonstrations each. ``rest_poses``: how many natural poses each tool has in the world ({sickle: 2, …}); without it, ``rest_pose`` stays None.
    -> ({tool: its rows}, the shared scenes)"""
    r, tools, rng = recipe, recipe["tools"], lambda *k: np.random.default_rng([recipe["seed"], per_tool, *k])  # noqa: E731
    n = quotas(r["tools_on_table"], per_tool)
    if n["all"] * len(tools) % 2:                                              # two demonstrations for each scene: they have to pair up
        n = {"one": n["one"] + 1, "all": n["all"] - 1}
    if n["one"] > SEEDS_PER_TOOL:
        raise ValueError(f"more than {SEEDS_PER_TOOL} demonstrations with one tool: the environment seeds would repeat")
    shared, out = [], {}
    if n["all"]:
        uneven = lambda S: max(np.ptp([sum(d[k] == o for d in S if t in d["pair"]) for t in tools]) for k in ("table", "lighting", "aruco_1", "aruco_2", "branch", "leaves_on_tool") for o in {d[k] for d in S} - {None})  # noqa: E731
        shared = min((_shared(r, n["all"], rest_poses, rng(0, k)) for k in range(orders)), key=lambda S: association(S) + uneven(S) / 20)
        for d in shared:
            d["seed"] = r["seed"] + SEEDS_PER_TOOL * len(tools) + d["shared"]
    for i, t in enumerate(tools):
        have = [_seen_from(d, t) for d in shared if t in d["pair"]]
        k = (rest_poses or {}).get(t)

        def draw(g):
            R = _fill(r, [{"tool": t, "tools_on_table": "one", "rest_pose": None} for _ in range(n["one"])], g, have)  # noqa: B023
            if k and R:                                                        # noqa: B023
                s = collections.defaultdict(list)
                for j, d in enumerate(R):
                    s[d["scene"], d["table"]].append(j)
                for j, face in deal([s[x] for x in sorted(s)], missing(_faces(r, t, k), per_tool, [d["rest_pose"] for d in have]), g).items():  # noqa: B023
                    R[j]["rest_pose"] = face
            return R
        alone = min((draw(rng(1 + i, k_)) for k_ in range(orders)), key=lambda R: association(R + have)) if n["one"] else []  # noqa: B023
        for j, d in enumerate(alone):                                          # ``turn``: which one of that tool it is; the place on the table is drawn with it (pose_draw.py)
            d.update(turn=j, seed=r["seed"] + SEEDS_PER_TOOL * i + j, shared=None, twin=None)
        where, a, b = deal([list(range(per_tool))], n, rng(99, i)), iter(alone), iter(have)
        out[t] = [{"demo": j, **next(a if where[j] == "one" else b)} for j in range(per_tool)]
    return out, shared


def conditions(d):
    """What the environment node needs from a row (environment_node.py). The rest (when each cloud passes, the tone of the cloth, the exact breeze) comes from the seed."""
    c = {"lighting": d["lighting"], "aruco": [d["aruco_1"], d["aruco_2"]], "aruco_cover": [d["aruco_1_cover"], d["aruco_2_cover"]]}
    return c if d["scene"] != "outdoor" else c | {k: d[k] for k in OUTDOOR_ONLY} | {"passerby": d["passerby"] or "absent"}


_out = lambda d: d["scene"] == "outdoor"  # noqa: E731
GROUPS = (("tools_on_table", "all", lambda d: True), ("scene", "all", lambda d: True), ("tools_on_table", "real_table", lambda d: not _out(d)), ("table", "all", lambda d: True), ("aruco_1", "all", lambda d: True), ("aruco_2", "all", lambda d: True),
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
    d = {"demo": m["demo"], "tool": e["tool"], "tools_on_table": "all" if e.get("others") else "one", "scene": e["scene"], "table": "raised" if e["raise_m"] > 0.05 else "low", "rest_pose": e["rest_pose"], "lighting": c["lighting"]}
    for m_ in (0, 1):
        d |= {f"aruco_{m_ + 1}": c["aruco"][m_], f"aruco_{m_ + 1}_cover": c["aruco_cover"][m_]}
    return d | {k: c[k] if outdoor else None for k in OUTDOOR_ONLY} | {"passerby": (m.get("plan") or c)["passerby"] if outdoor else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", default=str(HERE / "demo_recipe.yaml"))
    ap.add_argument("--per-tool", type=int, default=400)
    ap.add_argument("--csv", type=Path, help="write every demonstration, one row each")
    ap.add_argument("--report", type=Path, help="folder of recorded raw episodes: counts what is there and compares it with its plan")
    a = ap.parse_args()
    if a.report:
        P = json.loads((a.report / "batch.json").read_text())
        R = [from_episode(json.loads(f.read_text())) for f in sorted(a.report.glob("episode_*.json"))]
        have = {d["demo"] for d in R}
        print(f"{P['catalog']}: {len(R)} recorded of {len(P['demonstrations'])}; recipe {P['recipe_sha256'][:12]}, seed {P['recipe']['seed']}")
        print(table(R, [d for d in P["demonstrations"] if d["demo"] in have]))
        return
    r = load(a.recipe)
    C, shared = catalogs(r, a.per_tool)
    print(f"{len(C)} catalogues of {a.per_tool}; {len(shared)} scenes with all the tools, each one recorded for two; recipe {fingerprint(r)[:12]}, seed {r['seed']}")
    for t, R in C.items():
        print(f"\n=== {t}; strongest link between two groups: {association(R):.2f} (0 none, 1 total)")
        print(table(R))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(C[r["tools"][0]][0]))
            w.writeheader()
            w.writerows(d for R in C.values() for d in R)
        print("\nwritten", a.csv)


if __name__ == "__main__":
    try:
        main()
    except ValueError as x:
        sys.exit(str(x))
