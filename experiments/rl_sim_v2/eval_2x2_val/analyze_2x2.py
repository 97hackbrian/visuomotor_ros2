#!/usr/bin/env python3
"""Análisis pre-registrado del 2x2 (README.md): Wilson por celda, McNemar exacto pareado y Holm.

Excluye episodios sim_timeout/spawn_invalid y saca su pose del pareo del contraste.
Uso: python3 analyze_2x2.py  (desde esta carpeta; escribe stats_2x2.json)
"""
import csv, json, math
from statistics import median

CELLS = {"base_now": "base_now/eval_episodes.csv",
         "base_v7": "../diagnostics/2026-12-18_scene_v7layout/eval_episodes.csv",
         "rl_now": "rl_now/eval_episodes.csv",
         "rl_v7": "rl_v7layout/eval_episodes.csv"}
CONTRASTS = [("scene_in_base", "base_v7", "base_now"),
             ("dppo_in_current_scene", "rl_now", "base_now"),
             ("dppo_in_v7_scene", "rl_v7", "base_v7")]
INVALID = {"sim_timeout", "spawn_invalid"}

def load(p):
    return {r["pose_id"]: r for r in csv.DictReader(open(p))}

def ok(r):
    return r["success"] in ("1", "True", "true")

def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]

def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

d = {k: load(v) for k, v in CELLS.items()}
out = {"cells": {}, "contrasts": {}}
for k, rows in d.items():
    v = [r for r in rows.values() if r["outcome"] not in INVALID]
    s = sum(ok(r) for r in v)
    out["cells"][k] = {"n_valid": len(v), "n_invalid": len(rows) - len(v), "successes": s,
                       "rate": s / len(v), "wilson95": wilson(s, len(v)),
                       "invalid_poses": sorted(p for p, r in rows.items() if r["outcome"] in INVALID),
                       "models": sorted({r["model_id"] for r in rows.values()}),
                       "git": sorted({r["git_commit"] for r in rows.values()})}
for name, a, b in CONTRASTS:
    keys = sorted(k for k in d[a] if k in d[b] and d[a][k]["outcome"] not in INVALID and d[b][k]["outcome"] not in INVALID)
    ao = [k for k in keys if ok(d[a][k]) and not ok(d[b][k])]
    bo = [k for k in keys if ok(d[b][k]) and not ok(d[a][k])]
    both = [k for k in keys if ok(d[a][k]) and ok(d[b][k])]
    ta = [float(d[a][k]["time_to_success_s"]) for k in both]; tb = [float(d[b][k]["time_to_success_s"]) for k in both]
    out["contrasts"][name] = {"a": a, "b": b, "n_pairs": len(keys),
                              "a_successes": sum(ok(d[a][k]) for k in keys), "b_successes": sum(ok(d[b][k]) for k in keys),
                              "a_only": ao, "b_only": bo, "p_mcnemar_exact": mcnemar(len(ao), len(bo)),
                              "both_success": len(both),
                              "median_time_to_success_both_s": [median(ta), median(tb)] if both else None,
                              "a_faster_in": sum(x < y for x, y in zip(ta, tb))}
# Holm sobre los tres contrastes
ps = sorted(out["contrasts"].items(), key=lambda kv: kv[1]["p_mcnemar_exact"])
m = len(ps); prev = 0.0
for i, (name, c) in enumerate(ps):
    adj = min(1.0, max(prev, (m - i) * c["p_mcnemar_exact"])); prev = adj
    c["p_holm"] = adj
# Sensibilidad: inválidos de DPPO contados como fracaso de DPPO
sens = {}
for name, a, b in CONTRASTS[1:]:
    keys = sorted(k for k in d[a] if k in d[b] and d[b][k]["outcome"] not in INVALID)
    ao = [k for k in keys if ok(d[a][k]) and not ok(d[b][k])]
    bo = [k for k in keys if ok(d[b][k]) and not ok(d[a][k])]
    sens[name] = {"n_pairs": len(keys), "a_only": len(ao), "b_only": len(bo), "p": mcnemar(len(ao), len(bo))}
out["sensitivity_invalid_as_dppo_failure"] = sens
# Fracasos: distancia mínima pinza-objeto (mediana, mm) y levantados >= 8 cm
for k, rows in d.items():
    f = [r for r in rows.values() if r["outcome"] not in INVALID and not ok(r)]
    out["cells"][k]["fail_min_dist_median_mm"] = median(float(r["min_dist_tcp_obj_m"]) * 1000 for r in f) if f else None
    out["cells"][k]["fail_lifted_8cm"] = sum(float(r["max_lift_m"]) >= 0.08 for r in f)
json.dump(out, open("stats_2x2.json", "w"), indent=2)
for k, c in out["cells"].items():
    print(k, f'{c["successes"]}/{c["n_valid"]}', [round(x * 100, 1) for x in c["wilson95"]], "inv", c["invalid_poses"],
          "fail_md", round(c["fail_min_dist_median_mm"], 1), "lift8", c["fail_lifted_8cm"])
for k, c in out["contrasts"].items():
    print(k, c["n_pairs"], c["a_successes"], c["b_successes"], "a_only", c["a_only"], "b_only", c["b_only"],
          "p", f'{c["p_mcnemar_exact"]:.3g}', "holm", f'{c["p_holm"]:.3g}', "t", c["median_time_to_success_both_s"], c["a_faster_in"], "/", c["both_success"])
print(sens)
