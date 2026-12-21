#!/usr/bin/env python3
"""Métricas de precisión de la evaluación final (secundarias, descriptivas): distancia mínima TCP-objeto,
fracción de episodios que llegan a menos de 1, 3 y 5 cm, y, en los episodios con éxito, distancia mínima y
longitud de la trayectoria. Pares por pose; Wilcoxon de rangos con signo y Hodges-Lehmann sobre las diferencias.
Solo lee los CSV de la evaluación final y escribe precision_metrics.json junto a este script.

Uso (en el contenedor): python3 experiments/rl_sim_v2/eval_v1/report_figures/precision_metrics.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
EV = ROOT / "experiments/rl_sim_v2/eval_v1"
BAD = {"sim_timeout", "spawn_invalid"}


def load(p):
    d = pd.read_csv(p)
    return d[~d.outcome.isin(BAD)].drop_duplicates("pose_id", keep="last").set_index("pose_id")


def hl(x):
    w = (x[:, None] + x[None, :]) / 2
    return float(np.median(w[np.triu_indices(len(x))]))


def q(x):
    return [float(v) for v in np.percentile(x, [25, 50, 75])]


b = load(EV / "base_test/eval_episodes.csv")
r = load(EV / "rl_test_derived/eval_episodes_d42_rerun_merged.csv")
ids = b.index.intersection(r.index)
b, r = b.loc[ids], r.loc[ids]
out = {}
for t in ["id", "ood_near", "ood_far"]:
    m = (b.tier == t).to_numpy()
    db, dr = b[m].min_dist_tcp_obj_m.to_numpy() * 1e3, r[m].min_dist_tcp_obj_m.to_numpy() * 1e3
    o = {"n": int(m.sum()), "min_dist_mm_q25_50_75": {"base": q(db), "rl": q(dr)}}
    for thr in (10, 30, 50):
        o[f"frac_below_{thr}mm"] = {"base": int((db < thr).sum()), "rl": int((dr < thr).sum())}
    d = dr - db
    o["paired_diff_mm_rl_minus_base"] = {"hodges_lehmann": hl(d),
                                         "wilcoxon_p": float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
                                         "rl_closer": int((d < 0).sum()), "base_closer": int((d > 0).sum())}
    lb, lr = b[m].max_lift_m.to_numpy() * 1e3, r[m].max_lift_m.to_numpy() * 1e3
    o["lift_ge_8cm"] = {"base": int((lb >= 80).sum()), "rl": int((lr >= 80).sum())}
    sb, sr = b[m].success.astype(bool).to_numpy(), r[m].success.astype(bool).to_numpy()
    both = sb & sr
    o["success_both"] = int(both.sum())
    if both.sum() > 1:
        o["success_both_min_dist_mm_median"] = {"base": float(np.median(db[both])), "rl": float(np.median(dr[both]))}
        pb, pr = b[m].path_length_m.to_numpy()[both], r[m].path_length_m.to_numpy()[both]
        o["success_both_path_m_median"] = {"base": float(np.median(pb)), "rl": float(np.median(pr))}
    o["success_min_dist_mm_median_all"] = {"base": float(np.median(db[sb])) if sb.any() else None,
                                           "rl": float(np.median(dr[sr])) if sr.any() else None}
    out[t] = o
(Path(__file__).resolve().parent / "precision_metrics.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
