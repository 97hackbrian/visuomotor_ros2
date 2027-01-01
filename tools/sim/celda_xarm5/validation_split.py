#!/usr/bin/env python3
"""Which demonstrations are left out of the training to validate it: a tenth of each catalogue, with the same mixture as the rest. Always the same ones for the same demonstrations.

A scene with the five tools is recorded twice, going to one tool and to the other. Both go to the same side: otherwise the network would be validated on tables it has already seen.
"""
import hashlib
from collections import Counter, defaultdict


def _order(*key):
    return hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()


def choose(rows, share=0.1):
    """``rows``: dicts with name, tool, tools_on_table (``one`` or ``all``), scene, table, lighting and seed. Returns the names to validate with, in the order of ``rows``."""
    val = set()
    groups, scenes = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["tools_on_table"] == "all":
            scenes[r["seed"]].append(r)
        else:
            groups[r["tool"], r["scene"]].append(r)
    for key, g in groups.items():                                              # with one tool: every tenth, after sorting by light and table
        g.sort(key=lambda r: (r["lighting"], r["table"], _order(r["seed"])))
        every = 1 / share
        val |= {g[int(every * (k + 0.5))]["name"] for k in range(round(len(g) * share))}
    if scenes:                                                                 # with the five: whole scenes, until each tool has its tenth
        tools = sorted({r["tool"] for s in scenes.values() for r in s})
        kinds = sorted({s[0]["scene"] for s in scenes.values()})
        have = Counter((r["tool"], r["scene"]) for s in scenes.values() for r in s)
        best = None
        for salt in range(400):
            left, got, per = {(t, k): share * have[t, k] for t in tools for k in kinds}, [], Counter()
            for seed, s in sorted(scenes.items(), key=lambda x: _order(salt, x[0])):
                pair = tuple(sorted(r["tool"] for r in s))
                if all(left[r["tool"], r["scene"]] >= 0.5 for r in s) and per[pair] < share * 1.3 * sum(tuple(sorted(r["tool"] for r in x)) == pair for x in scenes.values()) + 1:
                    got.append(seed)
                    per[pair] += 1
                    for r in s:
                        left[r["tool"], r["scene"]] -= 1
            off = sum(abs(v) for v in left.values()), max(abs(v) for v in left.values())
            if best is None or off < best[0]:
                best = (off, got)
            if off[1] <= 0.5:
                break
        val |= {r["name"] for seed in best[1] for r in scenes[seed]}
    return [r["name"] for r in rows if r["name"] in val]
