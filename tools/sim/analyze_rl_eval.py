#!/usr/bin/env python3
"""Análisis estadístico de la evaluación en simulación (base vs. ajustadas con RL).

Lee uno o más ``eval_episodes.csv`` (una fila por modelo y pose) y produce, en
``--out-dir``: ``summary.json``, ``summary.md``, ``table_success.tex``,
``table_time.tex`` y cuatro figuras (PNG 300 dpi + PDF). Sin ROS ni GPU.

Métodos (todos con numpy/scipy; no hay statsmodels ni lifelines):
  * Tasas: intervalo de Wilson al 95 % (Wilson, 1927).
  * Pareado de éxito: McNemar exacto (binomial sobre discordantes) y diferencia
    de tasas con IC de Newcombe para proporciones pareadas, método 10
    (Newcombe, 1998, Stat. Med. 17:2635). Pares = misma (pose_set, pose_id, seed).
  * Corrección de Holm (1979). Familias: (modelos x tiers) por separado para
    éxito, log-rank y Wilcoxon; el global (todos los tiers) es una familia
    propia sobre los modelos.
  * Tiempo hasta el éxito: Kaplan-Meier con las fallas censuradas en el límite
    de tiempo; mediana con IC de Brookmeyer-Crowley sobre la banda log-log
    (Brookmeyer y Crowley, 1982; Borgan y Liestol, 1990); log-rank de dos
    muestras (Mantel, 1966; varianza hipergeométrica con empates).
  * Pares con éxito en ambos: Wilcoxon de rangos con signo y estimador de
    Hodges-Lehmann con IC por inversión del test exacto de rangos con signo
    (Hollander y Wolfe).
  * Éxito vs. ood_dist_m: Wilson por intervalos y regresión logística (IRLS,
    IC de Wald).

Uso:
    python3 tools/sim/analyze_rl_eval.py --csv a/eval_episodes.csv [b/...] \
        --out-dir DIR [--split test] [--reference base] [--models base,rl1]
"""
import argparse
import csv
import json
import logging
import math
import os
import sys
from collections import Counter, OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger("analyze_rl_eval")

Z95 = float(stats.norm.ppf(0.975))
TIER_ORDER = ["id", "ood_near", "ood_far"]
OUTCOMES = ["success", "dropped", "out_of_workspace", "time_limit", "sim_timeout", "spawn_invalid"]
# Episodios que no miden a la política (falla de infraestructura o pose imposible): se excluyen del análisis
INVALID_OUTCOMES = {"sim_timeout", "spawn_invalid"}
NUM_FIELDS = [
    "spawn_x", "spawn_y", "spawn_z", "spawn_yaw", "ood_dist_m", "seed",
    "env_steps", "sim_time_s", "time_to_success_s", "min_dist_tcp_obj_m",
    "max_lift_m", "false_done_count", "path_length_m",
]
INT_FIELDS = ["success", "grasped", "lifted", "done_first_step", "done_at_success"]
GLOBAL = "global"


# ----------------------------------------------------------------------------
# Lectura y depuración
# ----------------------------------------------------------------------------
def _f(v) -> float:
    """Convierte a float; NaN si está vacío o no es número."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load_rows(paths: Sequence[str]) -> List[dict]:
    """Lee los CSV en orden y convierte los campos numéricos."""
    rows = []
    for p in paths:
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                for k in NUM_FIELDS:
                    r[k] = _f(r.get(k))
                for k in INT_FIELDS:
                    v = _f(r.get(k))
                    r[k] = int(v) if math.isfinite(v) else 0
                r["_src"] = p
                rows.append(r)
    return rows


def dedupe(rows: List[dict]) -> Tuple[List[dict], int]:
    """Deja la última fila por (modelo, pose_set, pose, semilla); cuenta las repetidas."""
    last = OrderedDict()
    dup = 0
    for r in rows:
        k = (r["model_id"], r["pose_set"], r["pose_id"], r["seed"])
        if k in last:
            dup += 1
            del last[k]  # reinserta al final: conserva el orden de llegada de la última
        last[k] = r
    return list(last.values()), dup


def pkey(r: dict) -> tuple:
    """Clave de emparejamiento entre modelos."""
    return (r["pose_set"], r["pose_id"], r["seed"])


# ----------------------------------------------------------------------------
# Estadística básica
# ----------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = Z95) -> Tuple[float, float, float]:
    """Proporción e IC de Wilson. Devuelve (p, lo, hi); NaN si n = 0."""
    if n <= 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """p bilateral exacto: binomial(b + c, 0.5) sobre los discordantes."""
    m = b + c
    if m == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), m, 0.5)))


def newcombe_paired(a: int, b: int, c: int, d: int) -> Tuple[float, float, float]:
    """Diferencia pareada p1 - p2 con IC de Newcombe (método 10).

    a = ambos éxito, b = solo modelo (1), c = solo referencia (2), d = ninguno.
    """
    n = a + b + c + d
    if n == 0:
        return (float("nan"),) * 3
    p1, l1, u1 = wilson(a + b, n)
    p2, l2, u2 = wilson(a + c, n)
    # Sin discordantes phi = 1 y el IC degenera a ancho 0; se suaviza con 1/2
    # por celda solo para el cálculo de phi (acuerdo perfecto no es certeza).
    aa, bb, cc, dd = (a + .5, b + .5, c + .5, d + .5) if b + c == 0 else (a, b, c, d)
    den = math.sqrt(float((aa + bb) * (cc + dd) * (aa + cc) * (bb + dd)))
    phi = (aa * dd - bb * cc) / den if den > 0 else 0.0
    delta = p1 - p2
    lo = delta - math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2
                               - 2 * phi * (p1 - l1) * (u2 - p2)))
    hi = delta + math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2
                               - 2 * phi * (u1 - p1) * (p2 - l2)))
    return delta, lo, hi


def holm(pvals: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Ajuste de Holm-Bonferroni; los None se ignoran y se devuelven como None."""
    idx = [i for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
    out: List[Optional[float]] = [None] * len(pvals)
    order = sorted(idx, key=lambda i: pvals[i])
    m = len(order)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        out[i] = min(1.0, run)
    return out


def quantile_summary(x: Sequence[float]) -> dict:
    """Mediana, Q1, Q3, p90 y n de los valores finitos."""
    a = np.asarray([v for v in x if math.isfinite(v)], float)
    if a.size == 0:
        return {"n": 0, "median": None, "q1": None, "q3": None, "p90": None}
    q1, med, q3, p90 = np.percentile(a, [25, 50, 75, 90])
    return {"n": int(a.size), "median": float(med), "q1": float(q1),
            "q3": float(q3), "p90": float(p90)}


# ----------------------------------------------------------------------------
# Kaplan-Meier y log-rank
# ----------------------------------------------------------------------------
def kaplan_meier(t: Sequence[float], e: Sequence[int]) -> dict:
    """Estimador producto-límite con varianza de Greenwood y banda log-log."""
    t = np.asarray(t, float)
    e = np.asarray(e, int)
    times = np.unique(t[e == 1])
    surv, lo, hi, nrisk, dev = [], [], [], [], []
    s, gv = 1.0, 0.0
    for u in times:
        n = int((t >= u).sum())
        d = int(((t == u) & (e == 1)).sum())
        s *= 1 - d / n
        gv += d / (n * (n - d)) if n > d else float("inf")
        if s <= 0.0:
            lo_, hi_ = 0.0, 0.0
        elif gv == 0.0:
            lo_, hi_ = s, s
        else:
            se = math.sqrt(gv) / abs(math.log(s))
            lo_ = s ** math.exp(Z95 * se)
            hi_ = s ** math.exp(-Z95 * se)
        surv.append(s)
        lo.append(lo_)
        hi.append(hi_)
        nrisk.append(n)
        dev.append(d)
    return {"times": times, "surv": np.array(surv), "lo": np.array(lo),
            "hi": np.array(hi), "n_risk": nrisk, "events": dev}


def km_median(km: dict) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Mediana e IC de Brookmeyer-Crowley; None donde la curva no cruza 0.5."""
    def first(arr):
        ix = np.where(arr <= 0.5)[0]
        return float(km["times"][ix[0]]) if ix.size else None
    return first(km["surv"]), first(km["hi"]), first(km["lo"])


def km_cum_inc(km: dict, grid: np.ndarray) -> np.ndarray:
    """1 - S(t) evaluada en una malla (función escalón continua por la derecha)."""
    out = np.zeros_like(grid, float)
    for i, g in enumerate(grid):
        ix = np.searchsorted(km["times"], g, side="right") - 1
        out[i] = 0.0 if ix < 0 else 1.0 - km["surv"][ix]
    return out


def logrank(t1, e1, t2, e2) -> Tuple[float, float]:
    """Log-rank de dos muestras. Devuelve (chi2, p)."""
    t1, e1, t2, e2 = (np.asarray(v) for v in (t1, e1, t2, e2))
    ev = np.unique(np.concatenate([t1[e1 == 1], t2[e2 == 1]]))
    o_minus_e, var = 0.0, 0.0
    for u in ev:
        n1, n2 = int((t1 >= u).sum()), int((t2 >= u).sum())
        n = n1 + n2
        d1 = int(((t1 == u) & (e1 == 1)).sum())
        d2 = int(((t2 == u) & (e2 == 1)).sum())
        d = d1 + d2
        if n < 2:
            continue
        o_minus_e += d1 - d * n1 / n
        var += n1 * n2 * d * (n - d) / (n * n * (n - 1))
    if var <= 0:
        return 0.0, 1.0
    chi = o_minus_e ** 2 / var
    return float(chi), float(stats.chi2.sf(chi, 1))


# ----------------------------------------------------------------------------
# Wilcoxon + Hodges-Lehmann
# ----------------------------------------------------------------------------
def _signed_rank_cdf(n: int) -> np.ndarray:
    """P(T+ <= m), m = 0..n(n+1)/2, bajo H0 (conteo exacto por programación dinámica)."""
    top = n * (n + 1) // 2
    cnt = np.zeros(top + 1)
    cnt[0] = 1.0
    for r in range(1, n + 1):
        cnt[r:] = cnt[r:] + cnt[:top + 1 - r].copy()
    return np.cumsum(cnt) / 2.0 ** n


def hodges_lehmann(d: Sequence[float]) -> Tuple[float, float, float]:
    """Estimador de HL (mediana de promedios de Walsh) e IC 95 % por inversión del test exacto."""
    d = np.asarray(d, float)
    n = d.size
    if n == 0:
        return (float("nan"),) * 3
    iu = np.triu_indices(n)
    w = np.sort(((d[:, None] + d[None, :]) / 2.0)[iu])
    big_n = w.size
    est = float(np.median(w))
    if n > 300:  # aproximación normal
        k = int(math.floor(n * (n + 1) / 4 - Z95 * math.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
        k = max(k, 0)
    else:
        cdf = _signed_rank_cdf(n)
        ok = np.where(cdf <= 0.025)[0]
        k = int(ok[-1]) if ok.size else 0
    return est, float(w[k]), float(w[big_n - 1 - k])


def wilcoxon_p(d: Sequence[float]) -> float:
    """p bilateral de Wilcoxon (ceros descartados); 1 si no hay diferencias."""
    d = np.asarray([v for v in d if v != 0.0], float)
    if d.size == 0:
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox", method="auto").pvalue)


# ----------------------------------------------------------------------------
# Regresión logística
# ----------------------------------------------------------------------------
def logistic_fit(x: Sequence[float], y: Sequence[int], min_n: int = 30,
                 min_class: int = 5) -> Optional[dict]:
    """Logit y ~ a + b x por IRLS con IC de Wald; None si no hay datos suficientes."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    if x.size < min_n or y.sum() < min_class or (1 - y).sum() < min_class or np.ptp(x) == 0:
        return None
    X = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(50):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        w = np.clip(mu * (1 - mu), 1e-10, None)
        hess = X.T @ (X * w[:, None])
        step = np.linalg.solve(hess, X.T @ (y - mu))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    else:
        return None
    if np.max(np.abs(beta)) > 25:  # separación casi perfecta
        return None
    cov = np.linalg.inv(hess)
    se = np.sqrt(np.diag(cov))
    return {"n": int(x.size), "intercept": float(beta[0]), "coef": float(beta[1]),
            "se": float(se[1]), "ci_lo": float(beta[1] - Z95 * se[1]),
            "ci_hi": float(beta[1] + Z95 * se[1]),
            "p": float(2 * stats.norm.sf(abs(beta[1] / se[1]))),
            "odds_ratio": float(math.exp(beta[1]))}


# ----------------------------------------------------------------------------
# Análisis
# ----------------------------------------------------------------------------
def rate_block(rs: List[dict], field: str) -> dict:
    """n, k, tasa e IC de Wilson de una bandera 0/1."""
    k = int(sum(r[field] for r in rs))
    p, lo, hi = wilson(k, len(rs))
    return {"n": len(rs), "k": k, "rate": p, "ci_lo": lo, "ci_hi": hi}


def descriptive(rs: List[dict]) -> dict:
    """Descriptivas robustas (mediana [IQR], p90) de las métricas continuas."""
    return {
        "sim_time_s": quantile_summary([r["sim_time_s"] for r in rs]),
        "path_length_m": quantile_summary([r["path_length_m"] for r in rs]),
        "min_dist_tcp_obj_m": quantile_summary([r["min_dist_tcp_obj_m"] for r in rs]),
        "time_to_success_s": quantile_summary([r["time_to_success_s"] for r in rs if r["success"]]),
    }


def km_inputs(rs: List[dict], limit: float) -> Tuple[np.ndarray, np.ndarray]:
    """Tiempos y eventos: éxito en time_to_success_s, resto censurado en el límite."""
    t, e = [], []
    for r in rs:
        if r["success"]:
            tt = r["time_to_success_s"]
            t.append(tt if math.isfinite(tt) else r["sim_time_s"])
            e.append(1)
        else:
            t.append(limit)
            e.append(0)
    return np.asarray(t, float), np.asarray(e, int)


def verdict_success(delta, lo, hi, p_mcn_holm) -> str:
    """Frase sobria: solo habla de diferencia si el IC excluye 0 y p Holm <= 0,05."""
    if delta is None:
        return "sin pares suficientes"
    sig = (lo > 0 or hi < 0) and p_mcn_holm is not None and p_mcn_holm <= 0.05
    txt = f"{100 * delta:+.1f} pp (IC 95 % {100 * lo:+.1f} a {100 * hi:+.1f})"
    return (f"diferencia en la tasa de éxito: {txt}" if sig
            else f"sin evidencia de diferencia: {txt}")


def row_n_sim(r: dict) -> Optional[int]:
    """n_sim_instances de una fila; None si falta (CSV de schema 1) o está vacío."""
    v = _f(r.get("n_sim_instances"))
    return int(v) if math.isfinite(v) and v >= 1 else None


def model_conditions(valid_by_model: Dict[str, List[dict]]) -> Dict[str, List[dict]]:
    """Condiciones (host, n_sim_instances) de las filas válidas de cada modelo; n desconocido = None."""
    out = {}
    for m, rs in valid_by_model.items():
        conds = {(str(r.get("host") or "") or None, row_n_sim(r)) for r in rs}
        out[m] = [{"host": h, "n_sim_instances": n} for h, n in sorted(conds, key=lambda c: (str(c[0]), c[1] or 0))]
    return out


def check_conditions(conds: Dict[str, List[dict]], train_runs: Optional[Dict[str, str]],
                     allow_mixed: bool) -> Tuple[List[str], List[dict]]:
    """Regla: mismo host y mismo N conocido en todos los modelos, y N de evaluación = N del entrenamiento.

    Devuelve (advertencias, run_configs usados). Sin ``allow_mixed`` lanza SystemExit ante cualquier violación.
    """
    problems: List[str] = []
    allc = {(c["host"], c["n_sim_instances"]) for cs in conds.values() for c in cs}
    detail = "; ".join(f"{m}: " + ", ".join(f"(host={c['host']}, n={c['n_sim_instances']})" for c in cs)
                       for m, cs in conds.items())
    if len(allc) != 1 or any(h is None or n is None for h, n in allc):
        problems.append("los modelos no comparten exactamente UNA misma condición (mismo host y mismo "
                        f"n_sim_instances conocido) [{detail}]. La demora efectiva en tiempo simulado depende de N y "
                        "de la máquina")
    used: List[dict] = []
    for m, d in (train_runs or {}).items():
        cfg_path = os.path.join(d, "run_config.json")
        if not os.path.exists(cfg_path):
            raise SystemExit(f"--train-run {m}: no existe {cfg_path}")
        with open(cfg_path) as fh:
            cfg = json.load(fh)
        n_train = cfg.get("n_sim_instances")
        if n_train is None:
            n_train = cfg.get("params", {}).get("n_envs")
        used.append({"model": m, "run_config": cfg_path, "n_envs_train": n_train, "host_train": cfg.get("host")})
        if m not in conds:
            raise SystemExit(f"--train-run {m}: ese modelo no está en la evaluación ({list(conds)})")
        evaln = {c["n_sim_instances"] for c in conds[m]}
        if n_train is None or evaln != {int(n_train)}:
            problems.append(f"el modelo {m} se entrenó con {n_train} entornos ({cfg_path}) y se evaluó con "
                            f"n_sim_instances={sorted(x for x in evaln if x is not None) or 'desconocido'}")
        evalh = {c["host"] for c in conds[m]}
        if cfg.get("host") is None or evalh != {cfg.get("host")}:
            problems.append(f"el modelo {m} se entrenó en el host {cfg.get('host')} ({cfg_path}) y se evaluó en "
                            f"{sorted(str(h) for h in evalh)}")
    if problems and not allow_mixed:
        raise SystemExit("Condiciones de evaluación incompatibles:\n- " + "\n- ".join(problems)
                         + "\nUse --allow-mixed-conditions solo si es deliberado (queda una advertencia en el informe).")
    return problems, used


def analyze(rows_all: List[dict], reference: str, split: str,
            models: Optional[List[str]], ood_edges: List[float],
            ood_unit: float, allow_mixed: bool = False,
            train_runs: Optional[Dict[str, str]] = None) -> dict:
    """Calcula todo el análisis y devuelve un diccionario serializable."""
    rows_all, n_dup = dedupe(rows_all)
    rows = [r for r in rows_all if split == "all" or r["split"] == split]
    present = list(OrderedDict.fromkeys(r["model_id"] for r in rows))
    if reference not in present:
        raise SystemExit(f"La referencia '{reference}' no está en los datos ({present}).")
    if models:
        missing = [m for m in models if m not in present]
        if missing:
            raise SystemExit(f"Modelos ausentes en los datos: {missing}")
        present = models
    if reference not in present:
        present = [reference] + present
    mlist = [reference] + [m for m in present if m != reference]
    pose_sets = sorted(set(r["pose_set"] for r in rows))
    tiers = [t for t in TIER_ORDER if any(r["tier"] == t for r in rows)]
    tiers += sorted(set(r["tier"] for r in rows) - set(tiers))
    strata = tiers + [GLOBAL]

    timeouts = {m: sum(1 for r in rows if r["model_id"] == m and r["outcome"] == "sim_timeout")
                for m in mlist}
    spawn_invalid = {m: sum(1 for r in rows if r["model_id"] == m and r["outcome"] == "spawn_invalid")
                     for m in mlist}
    valid = [r for r in rows if r["outcome"] not in INVALID_OUTCOMES and r["model_id"] in mlist]
    by_model = {m: [r for r in valid if r["model_id"] == m] for m in mlist}
    conditions = model_conditions(by_model)
    cond_warnings, train_used = check_conditions(conditions, train_runs, allow_mixed)
    limit = max([r["sim_time_s"] for r in valid if math.isfinite(r["sim_time_s"])] or [0.0])

    def sub(m, s):
        return [r for r in by_model[m] if s == GLOBAL or r["tier"] == s]

    res: dict = {
        "meta": {"split": split, "reference": reference, "models": mlist,
                 "pose_sets": pose_sets, "tiers": tiers, "time_limit_s": limit,
                 "duplicates_removed": n_dup, "sim_timeout_by_model": timeouts,
                 "spawn_invalid_by_model": spawn_invalid,
                 "paired_ci_method": "Newcombe (1998), metodo 10",
                 "n_rows": len(rows), "conditions_by_model": conditions,
                 "condition_warnings": cond_warnings, "allow_mixed_conditions": allow_mixed,
                 "train_runs_used": train_used},
        "per_model": {}, "paired": {}, "time": {}, "ood": {}, "done_signal": {},
    }

    for m in mlist:
        res["per_model"][m] = {}
        for s in strata:
            rs = sub(m, s)
            res["per_model"][m][s] = {
                "success": rate_block(rs, "success"),
                "grasped": rate_block(rs, "grasped"),
                "lifted": rate_block(rs, "lifted"),
                "outcomes": {o: sum(1 for r in rs if r["outcome"] == o)
                             for o in OUTCOMES if o not in INVALID_OUTCOMES},
                "descriptive": descriptive(rs),
            }

    # ---- pareado de éxito ----
    ref_idx = {s: {pkey(r): r for r in sub(reference, s)} for s in strata}
    all_ref = {pkey(r) for r in rows if r["model_id"] == reference}
    for m in mlist[1:]:
        res["paired"][m] = {}
        all_m = {pkey(r) for r in rows if r["model_id"] == m}
        for s in strata:
            mi = {pkey(r): r for r in sub(m, s)}
            keys = sorted(set(mi) & set(ref_idx[s]))
            a = b = c = d = 0
            for k in keys:
                x, y = mi[k]["success"], ref_idx[s][k]["success"]
                a += x and y
                b += x and not y
                c += (not x) and y
                d += (not x) and (not y)
            tier_keys = {pkey(r) for r in rows
                         if s == GLOBAL or r["tier"] == s}
            dropped_to = len((tier_keys & all_m & all_ref) - set(keys))
            inv_keys = {pkey(r) for r in rows if r["outcome"] == "spawn_invalid"
                        and r["model_id"] in (m, reference) and (s == GLOBAL or r["tier"] == s)}
            dropped_sp = len(inv_keys - set(keys))
            delta, lo, hi = newcombe_paired(a, b, c, d)
            res["paired"][m][s] = {
                "n_pairs": len(keys), "table": {"both": int(a), "only_model": int(b),
                                                "only_ref": int(c), "neither": int(d)},
                "poses_dropped_sim_timeout": dropped_to,
                "poses_dropped_spawn_invalid": dropped_sp,
                "delta": delta if keys else None, "delta_lo": lo if keys else None,
                "delta_hi": hi if keys else None,
                "p_mcnemar": mcnemar_exact(int(b), int(c)) if keys else None,
            }
    _apply_holm(res["paired"], mlist[1:], tiers, "p_mcnemar", "p_holm")
    for m in mlist[1:]:
        for s in strata:
            e = res["paired"][m][s]
            e["verdict"] = verdict_success(e["delta"], e["delta_lo"], e["delta_hi"], e["p_holm"]) \
                if e["n_pairs"] else "sin pares suficientes"

    # ---- tiempo hasta el éxito ----
    for m in mlist:
        res["time"][m] = {}
        for s in strata:
            rs = sub(m, s)
            t, e = km_inputs(rs, limit)
            if len(t) == 0:
                res["time"][m][s] = {"n": 0}
                continue
            km = kaplan_meier(t, e)
            med, mlo, mhi = km_median(km)
            res["time"][m][s] = {"n": len(t), "events": int(e.sum()),
                                 "km_median_s": med, "km_median_lo": mlo,
                                 "km_median_hi": mhi}
    for m in mlist[1:]:
        for s in strata:
            ra, rb = sub(m, s), sub(reference, s)
            if not ra or not rb:
                continue
            t1, e1 = km_inputs(ra, limit)
            t2, e2 = km_inputs(rb, limit)
            chi, p = logrank(t1, e1, t2, e2)
            ent = res["time"][m][s]
            ent["logrank_chi2"], ent["p_logrank"] = chi, p
            mi = {pkey(r): r for r in ra if r["success"]}
            ri = {pkey(r): r for r in rb if r["success"]}
            keys = sorted(set(mi) & set(ri))
            dif = [mi[k]["time_to_success_s"] - ri[k]["time_to_success_s"] for k in keys]
            dif = [v for v in dif if math.isfinite(v)]
            ent["n_pairs_both_success"] = len(dif)
            if dif:
                hl, hlo, hhi = hodges_lehmann(dif)
                ent.update({"hl_diff_s": hl, "hl_lo": hlo, "hl_hi": hhi,
                            "p_wilcoxon": wilcoxon_p(dif)})
    # Holm sobre log-rank y Wilcoxon (familias separadas)
    for key, out in (("p_logrank", "p_logrank_holm"), ("p_wilcoxon", "p_wilcoxon_holm")):
        wrap = {m: {s: res["time"][m].get(s, {}) for s in strata} for m in mlist[1:]}
        _apply_holm(wrap, mlist[1:], tiers, key, out)

    # ---- éxito vs distancia fuera de cobertura ----
    edges = [-math.inf] + list(ood_edges) + [math.inf]
    for m in mlist:
        rs = [r for r in by_model[m] if math.isfinite(r["ood_dist_m"])]
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [r for r in rs if lo < r["ood_dist_m"] <= hi]
            if not sel:
                continue
            p, wlo, whi = wilson(sum(r["success"] for r in sel), len(sel))
            bins.append({"lo": None if lo == -math.inf else lo,
                         "hi": None if hi == math.inf else hi, "n": len(sel),
                         "k": int(sum(r["success"] for r in sel)),
                         "rate": p, "ci_lo": wlo, "ci_hi": whi})
        fit = logistic_fit([r["ood_dist_m"] / ood_unit for r in rs],
                           [r["success"] for r in rs])
        res["ood"][m] = {"bins": bins, "logistic": fit, "logistic_unit_m": ood_unit}

    # ---- señal de término ----
    for m in mlist:
        rs = by_model[m]
        succ = [r for r in rs if r["success"]]
        k = sum(r["done_at_success"] for r in succ)
        p, lo, hi = wilson(k, len(succ))
        fd = [r["false_done_count"] for r in rs]
        res["done_signal"][m] = {
            "n_success": len(succ), "done_at_success": k, "rate": p,
            "ci_lo": lo, "ci_hi": hi,
            "false_done": quantile_summary(fd),
        }
    return res


def _apply_holm(block: dict, models: List[str], tiers: List[str], src: str, dst: str):
    """Holm sobre (modelos x tiers); el global es una familia propia sobre los modelos."""
    fam = [(m, s) for m in models for s in tiers if block[m].get(s, {}).get(src) is not None]
    adj = holm([block[m][s][src] for m, s in fam])
    for (m, s), v in zip(fam, adj):
        block[m][s][dst] = v
    gfam = [m for m in models if block[m].get(GLOBAL, {}).get(src) is not None]
    gadj = holm([block[m][GLOBAL][src] for m in gfam])
    for m, v in zip(gfam, gadj):
        block[m][GLOBAL][dst] = v
    for m in models:
        for s in tiers + [GLOBAL]:
            if block[m].get(s) is not None and dst not in block[m][s]:
                block[m][s][dst] = None


# ----------------------------------------------------------------------------
# Salida: JSON, Markdown, LaTeX
# ----------------------------------------------------------------------------
def _clean(o):
    """Hace serializable: NaN/inf -> None, numpy -> tipos nativos."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def pct(v, d=1):
    return "–" if v is None or not math.isfinite(v) else f"{100 * v:.{d}f}"


def num(v, d=2):
    return "–" if v is None or not math.isfinite(v) else f"{v:.{d}f}"


def pval(p):
    if p is None:
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ci_txt(lo, hi, scale=100.0, d=1):
    if lo is None or hi is None:
        return "–"
    return f"[{scale * lo:.{d}f}; {scale * hi:.{d}f}]"


def write_markdown(res: dict, path: str, csvs: List[str]):
    meta, pm = res["meta"], res["per_model"]
    ref, mlist, tiers = meta["reference"], meta["models"], meta["tiers"]
    strata = tiers + [GLOBAL]
    L = []
    L.append(f"# Resumen estadístico de la evaluación en simulación\n")
    for w in meta.get("condition_warnings", []):
        L.append(f"> **ADVERTENCIA (condiciones mezcladas, --allow-mixed-conditions):** {w}\n")
    L.append("- Condiciones (host, n_sim_instances) por modelo: " + "; ".join(
        f"`{m}` " + ", ".join(f"({c['host']}, {c['n_sim_instances']})" for c in cs)
        for m, cs in meta.get("conditions_by_model", {}).items()) + ".")
    L.append(f"- Conjunto de poses: {', '.join(meta['pose_sets'])}; partición: `{meta['split']}`.")
    L.append(f"- Referencia: `{ref}`. Modelos: {', '.join('`%s`' % m for m in mlist)}.")
    L.append(f"- Archivos: {', '.join(os.path.basename(os.path.dirname(c)) + '/' + os.path.basename(c) for c in csvs)}.")
    L.append(f"- Filas duplicadas descartadas (misma pose, modelo y semilla; se conserva la última): {meta['duplicates_removed']}.")
    L.append("- Episodios `sim_timeout` (fallas de infraestructura, excluidos del análisis): "
             + ", ".join(f"`{m}` {n}" for m, n in meta["sim_timeout_by_model"].items()) + ".")
    L.append("- Episodios `spawn_invalid` (objeto caído o inclinado tras el respawn, excluidos del análisis; la pose sale del pareo): "
             + ", ".join(f"`{m}` {n}" for m, n in meta["spawn_invalid_by_model"].items()) + ".")
    L.append("- IC al 95 %. Tasas con intervalo de Wilson; diferencias pareadas con Newcombe (método 10); "
             "p de McNemar exacto con corrección de Holm sobre modelos × tiers (el global es una familia propia). "
             f"Tiempo límite de censura: {meta['time_limit_s']:.1f} s.\n")

    L.append("## 1. Tasas por modelo y tier\n")
    L.append("Cierre = `is_clamped` del entorno: se activa también al cerrar la pinza en el aire, lejos del objeto. "
             "No es una tasa de agarre: para el contacto, ver la elevación (>= 8 cm) y `min_dist_tcp_obj_m`.\n")
    L.append("| Modelo | Tier | n | Éxito % [IC] | Cierre % [IC] | Elevación % [IC] |")
    L.append("|---|---|---:|---|---|---|")
    for m in mlist:
        for s in strata:
            e = pm[m][s]
            L.append(f"| {m} | {s} | {e['success']['n']} | "
                     f"{pct(e['success']['rate'])} {ci_txt(e['success']['ci_lo'], e['success']['ci_hi'])} | "
                     f"{pct(e['grasped']['rate'])} {ci_txt(e['grasped']['ci_lo'], e['grasped']['ci_hi'])} | "
                     f"{pct(e['lifted']['rate'])} {ci_txt(e['lifted']['ci_lo'], e['lifted']['ci_hi'])} |")
    L.append("\n### Desglose de outcomes (conteo)\n")
    ocs = [o for o in OUTCOMES if o not in INVALID_OUTCOMES]
    L.append("| Modelo | Tier | " + " | ".join(ocs) + " |")
    L.append("|---|---|" + "---:|" * len(ocs))
    for m in mlist:
        for s in strata:
            L.append(f"| {m} | {s} | " + " | ".join(str(pm[m][s]["outcomes"][o]) for o in ocs) + " |")

    L.append(f"\n## 2. Comparación pareada con `{ref}`\n")
    L.append("| Modelo | Tier | Pares | Ambos | Solo modelo | Solo ref. | Ninguno | Δ pp [IC] | p McNemar | p Holm | Poses fuera por sim_timeout | Lectura |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|")
    for m in mlist[1:]:
        for s in strata:
            e = res["paired"][m][s]
            t = e["table"]
            L.append(f"| {m} | {s} | {e['n_pairs']} | {t['both']} | {t['only_model']} | {t['only_ref']} | "
                     f"{t['neither']} | {pct(e['delta'])} {ci_txt(e['delta_lo'], e['delta_hi'])} | "
                     f"{pval(e['p_mcnemar'])} | {pval(e['p_holm'])} | {e['poses_dropped_sim_timeout']} | {e['verdict']} |")

    L.append("\n## 3. Tiempo hasta el éxito\n")
    L.append("Kaplan-Meier con las fallas censuradas en el límite; mediana con IC de Brookmeyer-Crowley "
             "(\"–\" si la curva no cruza 0,5). Δ = modelo − referencia en poses con éxito de ambos (Hodges-Lehmann, IC por inversión del test de rangos con signo).\n")
    L.append("| Modelo | Tier | n | Éxitos | Mediana KM s [IC] | p log-rank | p Holm | Pares | Δ HL s [IC] | p Wilcoxon | p Holm | Lectura |")
    L.append("|---|---|---:|---:|---|---:|---:|---:|---|---:|---:|---|")
    for m in mlist:
        for s in strata:
            e = res["time"][m].get(s, {})
            if not e.get("n"):
                continue
            med = f"{num(e['km_median_s'], 1)} {ci_txt(e['km_median_lo'], e['km_median_hi'], 1.0, 1)}"
            if m == ref:
                L.append(f"| {m} | {s} | {e['n']} | {e['events']} | {med} | – | – | – | – | – | – | referencia |")
                continue
            sig_t = (e.get("p_wilcoxon_holm") is not None and e["p_wilcoxon_holm"] <= 0.05
                     and "hl_lo" in e and (e["hl_lo"] > 0 or e["hl_hi"] < 0))
            lect = ("diferencia en el tiempo entre pares" if sig_t
                    else "sin evidencia de diferencia")
            L.append(f"| {m} | {s} | {e['n']} | {e['events']} | {med} | {pval(e.get('p_logrank'))} | "
                     f"{pval(e.get('p_logrank_holm'))} | {e.get('n_pairs_both_success', 0)} | "
                     f"{num(e.get('hl_diff_s'), 2)} {ci_txt(e.get('hl_lo'), e.get('hl_hi'), 1.0, 2)} | "
                     f"{pval(e.get('p_wilcoxon'))} | {pval(e.get('p_wilcoxon_holm'))} | {lect} |")

    L.append("\n## 4. Éxito vs. distancia fuera de la cobertura (`ood_dist_m`)\n")
    for m in mlist:
        o = res["ood"][m]
        L.append(f"**{m}**\n")
        L.append("| Intervalo (m) | n | Éxito % [IC] |")
        L.append("|---|---:|---|")
        for b in o["bins"]:
            lo = "−∞" if b["lo"] is None else f"{b['lo']:g}"
            hi = "∞" if b["hi"] is None else f"{b['hi']:g}"
            L.append(f"| ({lo}; {hi}] | {b['n']} | {pct(b['rate'])} {ci_txt(b['ci_lo'], b['ci_hi'])} |")
        f = o["logistic"]
        if f:
            L.append(f"\nRegresión logística (por {o['logistic_unit_m']:g} m): coeficiente {f['coef']:.3f} "
                     f"[{f['ci_lo']:.3f}; {f['ci_hi']:.3f}], razón de momios {f['odds_ratio']:.2f}, p = {pval(f['p'])}, n = {f['n']}.\n")
        else:
            L.append("\nRegresión logística: datos insuficientes; solo intervalos.\n")

    L.append("## 5. Señal de término\n")
    L.append("| Modelo | Éxitos | Con done al éxito % [IC] | false_done mediana [IQR] | p90 |")
    L.append("|---|---:|---|---|---:|")
    for m in mlist:
        d = res["done_signal"][m]
        fd = d["false_done"]
        iqr = f"{num(fd['median'], 1)} [{num(fd['q1'], 1)}; {num(fd['q3'], 1)}]" if fd["n"] else "–"
        L.append(f"| {m} | {d['n_success']} | {pct(d['rate'])} {ci_txt(d['ci_lo'], d['ci_hi'])} | {iqr} | {num(fd['p90'], 1)} |")

    L.append("\n## 6. Métricas descriptivas (mediana [IQR], p90)\n")
    L.append("| Modelo | Tier | sim_time_s | path_length_m | min_dist_tcp_obj_m |")
    L.append("|---|---|---|---|---|")

    def qs(q, d):
        return "–" if not q["n"] else f"{num(q['median'], d)} [{num(q['q1'], d)}; {num(q['q3'], d)}], p90 {num(q['p90'], d)}"
    for m in mlist:
        for s in strata:
            e = pm[m][s]["descriptive"]
            L.append(f"| {m} | {s} | {qs(e['sim_time_s'], 1)} | {qs(e['path_length_m'], 3)} | {qs(e['min_dist_tcp_obj_m'], 4)} |")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def _tex(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _texp(p):
    if p is None:
        return "--"
    return "$<0{,}001$" if p < 0.001 else f"{p:.3f}".replace(".", "{,}")


def _texnum(v, d=1, scale=1.0):
    return "--" if v is None or not math.isfinite(v) else f"{scale * v:.{d}f}".replace(".", "{,}")


def _texci(lo, hi, scale=1.0, d=1):
    if lo is None or hi is None:
        return "--"
    return f"[{_texnum(lo, d, scale)}; {_texnum(hi, d, scale)}]"


def write_tex(res: dict, out_dir: str):
    """Tablas booktabs de éxito y de tiempo."""
    meta, pm = res["meta"], res["per_model"]
    ref, mlist = meta["reference"], meta["models"]
    strata = meta["tiers"] + [GLOBAL]
    L = [r"\begin{tabular}{llrccc}", r"\toprule",
         r"Modelo & Tier & $n$ & Éxito \% [IC 95\,\%] & $\Delta$ vs. ref. (pp) [IC 95\,\%] & $p$ Holm \\",
         r"\midrule"]
    for i, m in enumerate(mlist):
        for s in strata:
            e = pm[m][s]["success"]
            if m == ref:
                dl, ph = "--", "--"
            else:
                p = res["paired"][m][s]
                dl = (f"{_texnum(p['delta'], 1, 100)} {_texci(p['delta_lo'], p['delta_hi'], 100)}"
                      if p["n_pairs"] else "--")
                ph = _texp(p["p_holm"])
            L.append(f"{_tex(m)} & {_tex(s)} & {e['n']} & {_texnum(e['rate'], 1, 100)} "
                     f"{_texci(e['ci_lo'], e['ci_hi'], 100)} & {dl} & {ph} \\\\")
        if i < len(mlist) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out_dir, "table_success.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")

    L = [r"\begin{tabular}{llrrccccc}", r"\toprule",
         r"Modelo & Tier & $n$ & Éxitos & Mediana KM (s) [IC 95\,\%] & $p$ log-rank (Holm) & "
         r"Pares & $\Delta$ HL (s) [IC 95\,\%] & $p$ Wilcoxon (Holm) \\", r"\midrule"]
    for i, m in enumerate(mlist):
        for s in strata:
            e = res["time"][m].get(s, {})
            if not e.get("n"):
                continue
            med = f"{_texnum(e['km_median_s'], 1)} {_texci(e['km_median_lo'], e['km_median_hi'])}"
            if m == ref:
                tail = "-- & -- & -- & --"
            else:
                tail = (f"{_texp(e.get('p_logrank_holm'))} & {e.get('n_pairs_both_success', 0)} & "
                        f"{_texnum(e.get('hl_diff_s'), 2)} {_texci(e.get('hl_lo'), e.get('hl_hi'), 1.0, 2)} & "
                        f"{_texp(e.get('p_wilcoxon_holm'))}")
            L.append(f"{_tex(m)} & {_tex(s)} & {e['n']} & {e['events']} & {med} & {tail} \\\\")
        if i < len(mlist) - 1:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(out_dir, "table_time.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------
def _save(fig, out_dir: str, name: str):
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def make_figures(res: dict, rows: List[dict], out_dir: str):
    """Genera las cuatro figuras (inglés, Agg, PNG 300 dpi + PDF)."""
    meta, pm = res["meta"], res["per_model"]
    mlist, tiers = meta["models"], meta["tiers"]
    strata = tiers + [GLOBAL]
    ps = ", ".join(meta["pose_sets"])
    colors = {m: plt.get_cmap("tab10")(i) for i, m in enumerate(mlist)}

    # (a) tasa de éxito por modelo y tier
    fig, ax = plt.subplots(figsize=(1.6 * len(strata) + 3, 4))
    w = 0.8 / len(mlist)
    for i, m in enumerate(mlist):
        x = np.arange(len(strata)) + (i - (len(mlist) - 1) / 2) * w
        p = np.array([pm[m][s]["success"]["rate"] for s in strata], float)
        lo = np.array([pm[m][s]["success"]["ci_lo"] for s in strata], float)
        hi = np.array([pm[m][s]["success"]["ci_hi"] for s in strata], float)
        ax.bar(x, 100 * np.nan_to_num(p), w, color=colors[m], label=m,
               yerr=[100 * np.nan_to_num(p - lo), 100 * np.nan_to_num(hi - p)], capsize=3)
    ax.set_xticks(np.arange(len(strata)))
    ax.set_xticklabels([f"{s}\n(n={pm[mlist[0]][s]['success']['n']})" for s in strata])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Success rate by model and tier (95% Wilson CI) — {ps}")
    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, out_dir, "fig_success_by_tier")

    # (b) 1 - S(t) por tier
    limit = meta["time_limit_s"]
    grid = np.linspace(0, limit, 400)
    valid = [r for r in rows if r["outcome"] not in INVALID_OUTCOMES and r["model_id"] in mlist]
    fig, axes = plt.subplots(1, len(strata), figsize=(4 * len(strata), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, strata):
        for m in mlist:
            rs = [r for r in valid if r["model_id"] == m and (s == GLOBAL or r["tier"] == s)]
            if not rs:
                continue
            t, e = km_inputs(rs, limit)
            km = kaplan_meier(t, e)
            ax.step(grid, 100 * km_cum_inc(km, grid), where="post", color=colors[m], label=m)
        ax.set_title(s)
        ax.set_xlabel("Simulation time (s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Episodes with success, 1 − S(t) (%)")
    axes[-1].legend(title="Model")
    fig.suptitle(f"Time to success (Kaplan–Meier, failures censored at limit) — {ps}", y=1.04)
    _save(fig, out_dir, "fig_km_time_to_success")

    # (c) éxito vs ood_dist_m
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = None
    for i, m in enumerate(mlist):
        bins = res["ood"][m]["bins"]
        if labels is None or len(bins) > len(labels):
            labels = [(b["lo"], b["hi"]) for b in bins]
        x = np.arange(len(bins)) + (i - (len(mlist) - 1) / 2) * 0.12
        p = np.array([b["rate"] for b in bins])
        lo = np.array([b["ci_lo"] for b in bins])
        hi = np.array([b["ci_hi"] for b in bins])
        ax.errorbar(x, 100 * p, yerr=[100 * (p - lo), 100 * (hi - p)], fmt="o-", ms=5,
                    capsize=3, color=colors[m], label=m, alpha=0.9)
    if labels:
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels([f"({'-inf' if lo is None else format(lo, 'g')}, "
                            f"{'inf' if hi is None else format(hi, 'g')}]" for lo, hi in labels],
                           rotation=20)
    ax.set_xlabel("Distance outside demonstration coverage, ood_dist_m (m)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-3, 105)
    ax.set_title(f"Success vs. distance outside coverage (95% Wilson CI) — {ps}")
    ax.grid(alpha=0.3)
    ax.legend(title="Model")
    _save(fig, out_dir, "fig_success_vs_ood_dist")

    # (d) outcomes apilados
    ocs = [o for o in OUTCOMES if o not in INVALID_OUTCOMES]
    cmap = {"success": "#2e7d32", "dropped": "#f9a825", "out_of_workspace": "#c62828",
            "time_limit": "#757575"}
    fig, axes = plt.subplots(1, len(strata), figsize=(3.6 * len(strata), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, strata):
        bottom = np.zeros(len(mlist))
        for o in ocs:
            frac = np.array([pm[m][s]["outcomes"][o] / max(1, pm[m][s]["success"]["n"])
                             for m in mlist])
            ax.bar(np.arange(len(mlist)), 100 * frac, bottom=100 * bottom,
                   color=cmap.get(o), label=o)
            bottom += frac
        ax.set_xticks(np.arange(len(mlist)))
        ax.set_xticklabels(mlist, rotation=30, ha="right")
        ax.set_title(f"{s} (n={pm[mlist[0]][s]['success']['n']})")
    axes[0].set_ylabel("Episodes (%)")
    axes[-1].legend(title="Outcome", loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(f"Outcome breakdown by model and tier — {ps}", y=1.04)
    _save(fig, out_dir, "fig_outcomes")


# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", nargs="+", required=True, help="uno o más eval_episodes.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", default="test", help="val, test o all")
    ap.add_argument("--reference", default="base")
    ap.add_argument("--models", default="", help="lista separada por comas (orden de salida)")
    ap.add_argument("--ood-edges", default="0,0.05,0.10,0.20",
                    help="bordes internos de los intervalos de ood_dist_m, en m")
    ap.add_argument("--ood-unit-m", type=float, default=0.1,
                    help="unidad del coeficiente logístico (m)")
    ap.add_argument("--allow-mixed-conditions", action="store_true",
                    help="seguir aunque los modelos difieran en host o n_sim_instances, o N de evaluación != N de "
                         "entrenamiento (queda una advertencia en el informe)")
    ap.add_argument("--train-run", action="append", default=[], metavar="MODEL_ID=DIR",
                    help="repetible: DIR/run_config.json del entrenamiento de ese modelo; compara su N de entornos "
                         "con el n_sim_instances de la evaluación")
    args = ap.parse_args(argv)
    train_runs = {}
    for t in args.train_run:
        mid, sep, d = t.partition("=")
        if not sep or not mid or not d:
            ap.error(f"--train-run espera MODEL_ID=DIR, recibido '{t}'")
        train_runs[mid] = d
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    rows = load_rows(args.csv)
    _, n_dup = dedupe(rows)
    if n_dup:
        log.warning("%d filas duplicadas (modelo, pose, semilla): se conserva la última", n_dup)
    models = [m for m in args.models.split(",") if m] or None
    edges = [float(v) for v in args.ood_edges.split(",") if v]
    res = analyze(rows, args.reference, args.split, models, edges, args.ood_unit_m,
                  args.allow_mixed_conditions, train_runs)
    for m, n in res["meta"]["sim_timeout_by_model"].items():
        if n:
            log.warning("modelo %s: %d episodios sim_timeout excluidos", m, n)
    for m, n in res["meta"]["spawn_invalid_by_model"].items():
        if n:
            log.warning("modelo %s: %d episodios spawn_invalid excluidos", m, n)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as fh:
        json.dump(_clean(res), fh, indent=2, ensure_ascii=False)
    write_markdown(res, os.path.join(args.out_dir, "summary.md"), args.csv)
    write_tex(res, args.out_dir)
    dd, _ = dedupe(rows)
    used = [r for r in dd if args.split == "all" or r["split"] == args.split]
    make_figures(res, used, args.out_dir)
    log.info("Resultados en %s", args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
