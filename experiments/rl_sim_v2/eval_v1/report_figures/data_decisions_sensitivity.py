#!/usr/bin/env python3
"""Sensibilidad del resultado principal a las decisiones sobre los datos de la evaluación de test.

Alternativas (cada una se compara con el análisis principal; McNemar exacto pareado por pose, Newcombe 95 %, Holm sobre
los 3 niveles):
  A. principal: se descartan los `sim_timeout` y `spawn_invalid`; los 29 episodios de OOD-lejos de la instancia con la
     física rota se reemplazan por su repetición (`rl_test_derived/eval_episodes_d42_rerun_merged.csv`).
  B. los 2 `sim_timeout` de la base cuentan como fracaso (en vez de salir del pareo).
  C. no se repiten los 29 episodios de la instancia 42: se usan los originales de `rl_test/eval_episodes.csv`.
  D. se descartan los 29 episodios de la instancia 42 (la pose sale del pareo).
  E. se retiran las poses de prueba que tienen una pose de entrenamiento a menos de 1 cm en (x, y) y a menos de 10 grados
     de giro (las poses de prueba no se excluyeron del entrenamiento; se fijaron antes por semilla distinta).

Solo lee los CSV versionados y escribe data_decisions_sensitivity.json junto a este script.
Uso (en el contenedor): python3 experiments/rl_sim_v2/eval_v1/report_figures/data_decisions_sensitivity.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
EV = ROOT / "experiments/rl_sim_v2/eval_v1"
TIERS = ["id", "ood_near", "ood_far"]
BAD = {"sim_timeout", "spawn_invalid"}


def read(p, drop_bad=True):
    d = pd.read_csv(p)
    if drop_bad:
        d = d[~d.outcome.isin(BAD)]
    return d.drop_duplicates("pose_id", keep="last").set_index("pose_id")


def paired_ci(x_rl, x_base):
    n = len(x_rl)
    p1, p2 = x_rl.mean(), x_base.mean()
    z = 1.959964

    def w(p):
        den = 1 + z * z / n
        cen = (p + z * z / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return cen - h, cen + h

    l1, u1 = w(p1)
    l2, u2 = w(p2)
    # correlación phi de Newcombe sobre la tabla pareada
    a = int(((x_rl == 1) & (x_base == 1)).sum())
    b = int(((x_rl == 1) & (x_base == 0)).sum())
    c = int(((x_rl == 0) & (x_base == 1)).sum())
    d = int(((x_rl == 0) & (x_base == 0)).sum())
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if den == 0 else (a * d - b * c) / np.sqrt(den)
    phi = max(phi, 0.0)
    delta = p1 - p2
    lo = delta - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2))
    hi = delta + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2))
    return float(delta), float(lo), float(hi), b, c


def analyse(base, rl):
    res = {}
    ps = []
    for t in TIERS:
        ids = base.index[base.tier == t].intersection(rl.index[rl.tier == t])
        xb = base.loc[ids, "success"].astype(int).to_numpy()
        xr = rl.loc[ids, "success"].astype(int).to_numpy()
        delta, lo, hi, b, c = paired_ci(xr, xb)
        p = float(stats.binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
        ps.append(p)
        res[t] = {"pares": int(len(ids)), "base": int(xb.sum()), "dppo": int(xr.sum()), "solo_dppo": b,
                  "solo_base": c, "dif_pp": 100 * delta, "ic_lo": 100 * lo, "ic_hi": 100 * hi, "p": p}
    order = np.argsort(ps)
    m = len(ps)
    holm = np.zeros(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        holm[i] = run
    for t, h in zip(TIERS, holm):
        res[t]["p_holm"] = float(h)
    return res


base_all = read(EV / "base_test/eval_episodes.csv", drop_bad=False)
base_ok = base_all[~base_all.outcome.isin(BAD)]
base_bad = base_all[base_all.outcome.isin(BAD)]
rl_main = read(EV / "rl_test_derived/eval_episodes_d42_rerun_merged.csv")
rl_orig = read(EV / "rl_test/eval_episodes.csv", drop_bad=False)
rl_orig_ok = rl_orig[~rl_orig.outcome.isin(BAD)]
rl_minus = read(EV / "rl_test_derived/eval_episodes_minus_d42_fault.csv")

# B: los timeouts de la base cuentan como fracaso
base_b = base_all.copy()
base_b["success"] = base_b["success"].astype(bool) & ~base_b.outcome.isin(BAD)
# C: originales de la instancia 42
# D: sin los 29 episodios
# E: sin las poses de prueba con una pose de entrenamiento cercana
tr = pd.read_csv(EV.parent / "train_dppo_v7_sim_v2/train_logs/rl_episodes.csv")
P = tr[["obj_init_x", "obj_init_y"]].to_numpy()
Y = tr["spawn_yaw"].to_numpy()
te = base_all.copy()
Q = te[["obj_init_x_lb", "obj_init_y_lb"]].to_numpy()
Yq = te["spawn_yaw"].to_numpy()
dxy = np.sqrt(((Q[:, None, :] - P[None, :, :]) ** 2).sum(-1))
dyaw = np.abs((Yq[:, None] - Y[None, :] + np.pi) % (2 * np.pi) - np.pi)
near = ((dxy < 0.01) & (dyaw < np.deg2rad(10))).any(1)
near_ids = set(te.index[near])
keep_b = base_ok[~base_ok.index.isin(near_ids)]
keep_r = rl_main[~rl_main.index.isin(near_ids)]

out = {
    "A_principal": analyse(base_ok, rl_main),
    "B_timeouts_de_la_base_como_fracaso": analyse(base_b, rl_main.reindex(base_b.index.intersection(rl_main.index))),
    "C_sin_repetir_instancia_42": analyse(base_ok, rl_orig_ok),
    "D_sin_los_29_de_la_instancia_42": analyse(base_ok, rl_minus),
    "E_sin_poses_con_vecino_de_entrenamiento": analyse(keep_b, keep_r),
    "conteos": {
        "poses_con_vecino_de_entrenamiento_por_nivel": te[near].groupby("tier").size().to_dict(),
        "base_descartados": base_bad.groupby("outcome").size().to_dict(),
        "base_descartados_por_nivel": base_bad.groupby("tier").size().to_dict(),
        "rl_original_descartados": rl_orig[rl_orig.outcome.isin(BAD)].groupby("outcome").size().to_dict(),
        "rl_original_outcomes_ood_far": rl_orig[rl_orig.tier == "ood_far"].outcome.value_counts().to_dict(),
    },
}
Path(__file__).with_name("data_decisions_sensitivity.json").write_text(json.dumps(out, indent=1, default=int))
for k, v in out.items():
    if k == "conteos":
        print(k, v)
        continue
    print(k)
    for t, r in v.items():
        print(f"  {t:9s} n={r['pares']:3d} base {r['base']:3d} dppo {r['dppo']:3d}  solo_dppo {r['solo_dppo']:2d} "
              f"solo_base {r['solo_base']:2d}  {r['dif_pp']:+5.1f} pp [{r['ic_lo']:.1f}; {r['ic_hi']:.1f}] "
              f"p={r['p']:.3g} Holm={r['p_holm']:.3g}")
