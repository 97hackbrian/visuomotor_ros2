#!/usr/bin/env python3
"""What changed in the tools between two worlds of the cell: grasp points, rest poses, where they face, heights… It only reads.

    python3 tools/sim/celda_xarm5/compare_worlds.py previous.usda isaac_worlds/celda_xarm5.usda [--tolerance 1e-6]
Run it every time a tool changes: the expert can score almost 200 of 200 even though a grasping rule was lost. That is how the picker came out upside down (2026-12-31): when it was rebuilt it lost the
mark that lines it up with its mouth (``facing``).
"""
import argparse
import json
import re
from pathlib import Path

MARK = '"tools": '


def tools(world):
    """The configuration of the tools that the world carries in its environment node."""
    s = Path(world).read_text()
    i = s.index(MARK + '{"/World') + len(MARK)
    return {k.split("/")[-1]: v for k, v in json.JSONDecoder().raw_decode(s[i:])[0].items()}


def differences(a, b, tol=1e-6, where=""):
    """List of (key, before, now) with everything that does not match."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted({*a, *b}) for x in (differences(a[k], b[k], tol, f"{where}.{k}") if k in a and k in b else [(f"{where}.{k}", a.get(k, "missing"), b.get(k, "missing"))])]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(where, f"{len(a)} items", f"{len(b)} items")]
        return [x for p, q in zip(a, b) for x in differences(p, q, tol, where + "[]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return [] if abs(a - b) <= tol else [(where, a, b)]
    return [] if a == b else [(where, a, b)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before")
    ap.add_argument("now")
    ap.add_argument("--tolerance", type=float, default=1e-6)
    o = ap.parse_args()
    A, B = tools(o.before), tools(o.now)
    for t in sorted({*A, *B}):
        groups = {}
        for k, x, y in differences(A.get(t), B.get(t), o.tolerance):
            groups.setdefault(re.sub(r"\[\d+\]", "[]", k), []).append((x, y))
        print(f"{t}: {len(groups)} different keys" if groups else f"{t}: the same")
        for k, v in groups.items():
            print(f"    {k[1:]}: {len(v)} value{'s' if len(v) > 1 else ''}, {str(v[0][0])[:70]} -> {str(v[0][1])[:70]}")
