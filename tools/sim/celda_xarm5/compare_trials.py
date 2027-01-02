#!/usr/bin/env python3
"""Puts evaluations of the cell side by side, trial by trial. It only reads the intentos.csv that evaluar.sh leaves.

    python3 tools/sim/celda_xarm5/compare_trials.py REFERENCE [OTHER …] [--failures] [--out TABLE.md]

Each argument is the folder of an evaluation (or name=folder). The rates are of each one, with its Wilson interval; the comparisons, paired: only the trials that both have, with the same position and the same
scene (``scene_sha``), exact McNemar and Newcombe's interval (docs/plans/plan_evaluacion_simulada_5_herramientas.md, §7). With several comparisons, Holm. What is measured when the gripper closes is given as median
and 90th percentile over all the trials that closed it, good or bad: the criterion of success (held, and it stops by itself) does not see a gripper that arrives too tilted.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_rl_eval import holm, mcnemar_exact, newcombe_paired  # noqa: E402
from sim_common import wilson  # noqa: E402

MEASURES = (("error_xy_mm_al_cerrar", "flange, plane (mm)"), ("error_z_mm_al_cerrar", "flange, height (mm)"), ("error_inclinacion_deg_al_cerrar", "tilt (deg)"), ("error_giro_deg_al_cerrar", "turn (deg)"),
            ("t_termino_s", "time until it stops (s)"))
TILT = 8                                                                       # what the expert allows itself with the fruit picker, the only tool whose right tilt changes
GROUPS = (("herramienta", "tool"), ("escenario", "scene"), ("table", "table"))


def load(folder):
    rows = {r["id"]: r for r in csv.DictReader(open(Path(folder) / "intentos.csv")) if r["valido"] == "True"}
    for r in rows.values():
        r["ok"], r["table"] = r["exito"] == "True", "raised" if float(r["elevacion_m"] or 0) > 0 else "low"
    return rows


def rate(rows):
    p, lo, hi = wilson(sum(r["ok"] for r in rows), len(rows))
    return f"{sum(r['ok'] for r in rows)}/{len(rows)} ({100 * p:.0f} %, {100 * lo:.0f}–{100 * hi:.0f})" if rows else "–"


def spread(rows, key):
    v = sorted(abs(float(r[key])) for r in rows if r.get(key) not in (None, ""))
    return f"{statistics.median(v):.1f} / {v[min(int(0.9 * len(v)), len(v) - 1)]:.1f}" if v else "–"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evaluations", nargs="+")
    ap.add_argument("--failures", action="store_true", help="list the trials that the last one fails")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    runs = {}
    for e in a.evaluations:
        name, _, folder = e.rpartition("=")
        runs[name or Path(folder).name] = load(folder)
    names, out = list(runs), []
    out += ["Successes, with the 95 % interval of Wilson", ""]
    values = {k: sorted({r[k] for rows in runs.values() for r in rows.values()}) for k, _ in GROUPS}
    out += table(["", *names], [["all", *(rate(list(runs[n].values())) for n in names)], ["goes to the tool asked for", *(f"{sum(r['right_tool'] == 'True' for r in runs[n].values())}/{len(runs[n])}" for n in names)],
                                *([f"{title}: {v}", *(rate([r for r in runs[n].values() if r[k] == v]) for n in names)] for k, title in GROUPS for v in values[k])])
    out += ["When the gripper closes: median / 90th percentile", ""]
    out += table(["", *names], [*([title, *(spread(runs[n].values(), k) for n in names)] for k, title in MEASURES),
                                *([f"tilt (deg), {t}", *(spread([r for r in runs[n].values() if r["herramienta"] == t], MEASURES[2][0]) for n in names)] for t in values["herramienta"]),
                                *([f"{t}, tilt within {TILT} deg", *(f"{sum(abs(float(r[MEASURES[2][0]])) <= TILT for r in v)}/{len(v)}" for v in ([r for r in runs[n].values() if r["herramienta"] == t and r[MEASURES[2][0]]] for n in names))]
                                  for t in values["herramienta"] if t == "fruit_picker")])
    pairs = []
    for n in names[1:]:
        both = [i for i in runs[names[0]] if i in runs[n]]
        other = [i for i in both if runs[names[0]][i]["scene_sha"] != runs[n][i]["scene_sha"]]
        if other:
            sys.exit(f"{names[0]} and {n}: {len(other)} trials with the same number show another scene ({other[:5]}): they cannot be compared")
        cells = [sum((runs[n][i]["ok"], runs[names[0]][i]["ok"]) == w for i in both) for w in ((True, True), (True, False), (False, True), (False, False))]
        pairs.append((n, len(both), cells))
    if pairs:
        p = holm([mcnemar_exact(c[1], c[2]) for _, _, c in pairs])
        out += [f"Against {names[0]}, by pairs (same position and same scene)", ""]
        rows = []
        for (n, k, c), q in zip(pairs, p):
            d, lo, hi = newcombe_paired(*c)
            rows.append([n, str(k), f"{c[0] + c[2]} → {c[0] + c[1]}", f"{c[1]} / {c[2]}", f"{100 * d:+.0f} ({100 * lo:+.0f} to {100 * hi:+.0f})", f"{q:.2g}"])
        out += table(["", "pairs", "successes", "won / lost", "difference in points, 95 %", "exact McNemar" + (", Holm" if len(pairs) > 1 else "")], rows)
    if a.failures:
        bad = [r for r in runs[names[-1]].values() if not r["ok"]]
        out += [f"{names[-1]} fails {len(bad)}", ""] + (table(["id", "tool", "scene", "table", "why", "plane", "height", "tilt", "turn"], [
            [r["id"], r["herramienta"], r["escenario"], r["table"], r["motivo"], *(r[k] or "–" for k, _ in MEASURES[:4])] for r in sorted(bad, key=lambda r: (r["herramienta"], int(r["id"])))]) if bad else [])
    text = "\n".join(out)
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
