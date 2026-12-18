#!/usr/bin/env python3
"""Resumen de una corrida de entrenamiento DPPO para el informe (sin ROS ni GPU).

Lee, en solo lectura, `rl_iterations.csv`, `rl_episodes.csv` y `run_config.json` de una
corrida de `rl_train_node.py` (se ignoran `*.pre_resume_*.csv` y `*.pre_repair_*.csv`),
clasifica cada episodio por nivel (id, ood_near, ood_far, margin) con el casco y la caja
de `eval_poses.json` y escribe en --out-dir:

  - training_summary.json        todos los números
  - training_numbers.tex         macros LaTeX (coma decimal)
  - training_curves_report.png/.pdf   figura 2x2 (PNG 300 dpi y PDF)

Uso:
  python3 tools/sim/summarize_rl_training.py \
      --run-dir visuomotor_core/outputs/<corrida> \
      --out-dir experiments/rl_sim_v2/<carpeta> \
      [--poses experiments/rl_sim_v2/eval_poses/v1/eval_poses.json] \
      [--window 50] [--edge-frac 0.2] [--macro-prefix Train]

Los episodios de entrenamiento son on-policy con ruido de exploración: el resumen es
descriptivo, no una prueba.
"""

import argparse
import csv
import datetime as dt
import json
import logging
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analyze_rl_eval import _clean, wilson  # noqa: E402
from make_eval_poses import in_box, signed_distance_to_polygon, tier_of  # noqa: E402

log = logging.getLogger("summarize_rl_training")

TIERS = ["id", "ood_near", "ood_far", "margin"]
PLOT_TIERS = ["id", "ood_near", "ood_far"]
NOTE = "descriptive only: on-policy training episodes with exploration noise; not a test"
TIER_MACRO = {"id": "Id", "ood_near": "OodNear", "ood_far": "OodFar", "margin": "Margin"}


# --------------------------------------------------------------------------- lectura
def _f(v) -> float:
    """Convierte a float; vacío o 'nan' -> NaN."""
    if v is None:
        return float("nan")
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _b(v) -> bool:
    """Booleano desde 0/1 o True/False."""
    s = str(v).strip().lower()
    if s in ("true", "1", "1.0"):
        return True
    if s in ("", "false", "0", "0.0", "nan"):
        return False
    return _f(s) == 1.0


def read_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def load_iterations(run_dir: Path) -> List[Dict]:
    """Iteraciones sin duplicados (se conserva la última aparición), ordenadas."""
    last: Dict[int, Dict[str, str]] = {}
    for r in read_rows(run_dir / "rl_iterations.csv"):
        last[int(_f(r["iteration"]))] = r
    rows = []
    for it in sorted(last):
        r = last[it]
        d = {k: _f(v) for k, v in r.items() if k not in ("timestamp_utc",)}
        d["timestamp_utc"] = r.get("timestamp_utc", "")
        d["iteration"] = it
        d["is_warmup"] = _b(r.get("is_warmup"))
        d["kl_early_stop"] = _b(r.get("kl_early_stop"))
        rows.append(d)
    return rows


def load_episodes(run_dir: Path) -> List[Dict]:
    """Episodios sin duplicados por episode_id (la última), ordenados por fin de iteración."""
    last: Dict[str, Dict[str, str]] = {}
    for r in read_rows(run_dir / "rl_episodes.csv"):
        last[r["episode_id"]] = r
    eps = []
    for r in last.values():
        eps.append({
            "episode_id": int(_f(r["episode_id"])),
            "iteration_end": _f(r["iteration_end"]),
            "timestamp_utc": r.get("timestamp_utc", ""),
            "spawn_region": r.get("spawn_region", ""),
            "x": _f(r.get("obj_init_x")), "y": _f(r.get("obj_init_y")),
            "outcome": r.get("outcome", ""),
            "success": int(_f(r.get("success")) == 1.0),
            "spawn_rejections": 0 if math.isnan(_f(r.get("spawn_rejections"))) else int(_f(r.get("spawn_rejections"))),
        })
    eps.sort(key=lambda e: (e["iteration_end"], e["timestamp_utc"], e["episode_id"]))
    return eps


def assign_tiers(eps: List[Dict], poses: Dict) -> None:
    """Asigna el nivel de cada episodio (campo 'tier'): 'margin' si tier_of devuelve None, 'unknown' sin posición."""
    hull = np.asarray(poses["hull_xy_link_base"], float)
    box = poses["action_box_base_link_base"]
    margin = float(poses["params"]["id_margin_m"])
    for e in eps:
        if math.isnan(e["x"]) or math.isnan(e["y"]):
            e["tier"] = "unknown"
            continue
        d = signed_distance_to_polygon((e["x"], e["y"]), hull)
        e["tier"] = tier_of(d, in_box(e["x"], e["y"], box), margin) or "margin"


# --------------------------------------------------------------------------- estadística
def rate_block(k: int, n: int) -> Dict:
    p, lo, hi = wilson(k, n)
    return {"n": n, "successes": k, "rate": p, "lo": lo, "hi": hi}


def group_stats(eps: List[Dict], key: str) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for g in sorted({e[key] for e in eps}):
        sub = [e for e in eps if e[key] == g]
        out[g] = rate_block(sum(e["success"] for e in sub), len(sub))
    return out


def edge_block(sub: List[Dict], edge_frac: float) -> Optional[Dict]:
    """Primeros y últimos ceil(edge_frac * n) episodios de un grupo."""
    n = len(sub)
    if n == 0:
        return None
    m = max(1, math.ceil(edge_frac * n))

    def blk(part):
        k = sum(e["success"] for e in part)
        p, lo, hi = wilson(k, len(part))
        return {"k": k, "n": len(part), "rate": p, "lo": lo, "hi": hi}

    return {"first": blk(sub[:m]), "last": blk(sub[-m:])}


def nanq(a, q):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return float(np.percentile(a, q)) if a.size else float("nan")


def _utc(s: str) -> Optional[dt.datetime]:
    try:
        return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None


def summarize(run_dir: Path, poses: Dict, window: int, edge_frac: float) -> Dict:
    cfg = json.load(open(run_dir / "run_config.json"))
    params = cfg.get("params", {})
    its = load_iterations(run_dir)
    eps = load_episodes(run_dir)
    assign_tiers(eps, poses)
    if not its:
        raise SystemExit("rl_iterations.csv sin filas")

    period = float(params.get("control_period_s", float("nan")))
    last_it = its[-1]
    env_steps = int(last_it["env_steps_total"])
    post = [r for r in its if not r["is_warmup"]]

    def col(rows, k):
        return np.array([r.get(k, float("nan")) for r in rows], float)

    wall = col(its, "wall_rollout_s") + col(its, "wall_update_s")
    t0 = _utc(its[0]["timestamp_utc"])
    t1 = _utc(its[-1]["timestamp_utc"])
    span_h = (t1 - t0).total_seconds() / 3600.0 if t0 and t1 else float("nan")
    target_kl = float(params.get("target_kl", float("nan")))
    kl_mean = col(post, "approx_kl_mean")
    ev = col(its, "explained_variance")
    ev_last = ev[-min(20, len(ev)):]
    applied = float(np.nansum(col(post, "n_minibatches_applied")))
    planned = float(np.nansum(col(post, "n_minibatches_planned")))
    rej = [e["spawn_rejections"] for e in eps]
    by_tier = group_stats(eps, "tier")
    first_last = {}
    for t in TIERS + ["unknown"]:
        b = edge_block([e for e in eps if e["tier"] == t], edge_frac)
        if b:
            first_last[t] = b
    tot = edge_block(eps, edge_frac)
    if tot:
        first_last["total"] = tot
    ok = int(sum(e["success"] for e in eps))

    return {
        "run_dir": str(run_dir),
        "n_sim_instances": cfg.get("n_sim_instances"),
        "host": cfg.get("host"),
        "gpu": cfg.get("gpu"),
        "git_commit": cfg.get("git_commit"),
        "n_resumes": len(cfg.get("resumes", [])),
        "iterations_planned": params.get("n_iterations"),
        "iterations_completed": int(last_it["iteration"]),
        "warmup_iterations": int(sum(r["is_warmup"] for r in its)),
        "env_steps_total": env_steps,
        "macro_steps_total": int(last_it["macro_steps_total"]),
        "sim_time_total_s": env_steps * period,
        "wall_first_utc": its[0]["timestamp_utc"],
        "wall_last_utc": its[-1]["timestamp_utc"],
        "wall_span_h": span_h,
        "wall_per_iteration_s": {"median": nanq(wall, 50), "p10": nanq(wall, 10), "p90": nanq(wall, 90)},
        "episodes": {
            "total": len(eps), "successes": ok, **{k: v for k, v in rate_block(ok, len(eps)).items()
                                                  if k in ("rate", "lo", "hi")},
            "outcomes": dict(Counter(e["outcome"] for e in eps)),
            "by_spawn_region": group_stats(eps, "spawn_region"),
            "by_tier": by_tier,
            "first_vs_last": first_last,
            "edge_frac": edge_frac,
            "note": NOTE,
        },
        "spawn_rejections": {"total": int(sum(rej)), "episodes_with_rejections": int(sum(1 for r in rej if r > 0)),
                             "max": int(max(rej)) if rej else 0},
        "kl": {
            "target_kl": target_kl,
            "median_mean_post_warmup": nanq(kl_mean, 50),
            "p90_mean_post_warmup": nanq(kl_mean, 90),
            "median_max_post_warmup": nanq(col(post, "approx_kl_max"), 50),
            "frac_iters_kl_early_stop": float(np.mean([r["kl_early_stop"] for r in post])) if post else float("nan"),
            "frac_iters_kl_mean_above_target": float(np.mean(kl_mean > target_kl)) if post else float("nan"),
        },
        "clipfrac": {"median_post_warmup": nanq(col(post, "clipfrac_mean"), 50)},
        "explained_variance": {"median_last": nanq(ev_last, 50), "n_last": int(len(ev_last))},
        "minibatches_applied_frac": applied / planned if planned > 0 else float("nan"),
        "gpu_mem_peak_mb": float(np.nanmax(col(its, "gpu_mem_peak_mb"))),
    }


# --------------------------------------------------------------------------- LaTeX
def fnum(x: float, dec: int = 0) -> str:
    """Número con coma decimal es-CL; enteros >= 10000 con separador de miles."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/d"
    if dec == 0:
        v = int(round(x))
        s = f"{abs(v):,}".replace(",", "\\,") if abs(v) >= 10000 else str(abs(v))
        return ("-" if v < 0 else "") + s
    s = f"{x:.{dec}f}".replace(".", "{,}")
    return s


def write_tex(summ: Dict, path: Path, prefix: str, run_dir: Path) -> None:
    e = summ["episodes"]
    bt = e["by_tier"]
    m = {
        "Iters": fnum(summ["iterations_completed"]),
        "ItersPlanned": fnum(summ["iterations_planned"]),
        "WarmupIters": fnum(summ["warmup_iterations"]),
        "Episodes": fnum(e["total"]),
        "Successes": fnum(e["successes"]),
        "SuccessPct": fnum(100 * e["rate"], 1),
        "SuccessLo": fnum(100 * e["lo"], 1),
        "SuccessHi": fnum(100 * e["hi"], 1),
        "EnvSteps": fnum(summ["env_steps_total"]),
        "SimHours": fnum(summ["sim_time_total_s"] / 3600.0, 1),
        "WallHours": fnum(summ["wall_span_h"], 1),
        "SpawnRejections": fnum(summ["spawn_rejections"]["total"]),
        "EpisodesWithRejections": fnum(summ["spawn_rejections"]["episodes_with_rejections"]),
        "NSim": fnum(summ["n_sim_instances"] or 0),
        "Resumes": fnum(summ["n_resumes"]),
        "KLMedian": fnum(summ["kl"]["median_mean_post_warmup"], 3),
        "KLEarlyStopPct": fnum(100 * summ["kl"]["frac_iters_kl_early_stop"], 1),
        "ClipfracMedian": fnum(summ["clipfrac"]["median_post_warmup"], 3),
        "EVLast": fnum(summ["explained_variance"]["median_last"], 2),
    }
    for t in TIERS:
        b = bt.get(t, {"n": 0, "rate": float("nan")})
        m[TIER_MACRO[t] + "N"] = fnum(b["n"])
        if t != "margin":
            m[TIER_MACRO[t] + "Pct"] = fnum(100 * b["rate"], 1)
    lines = [f"% generado por tools/sim/summarize_rl_training.py desde {run_dir}",
             f"% fecha UTC: {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}"]
    lines += [f"\\newcommand{{\\{prefix}{k}}}{{{v}}}" for k, v in m.items()]
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- figura
def moving_rate(sub: List[Dict], window: int):
    """Media móvil de éxito con banda de Wilson (ventana creciente al inicio)."""
    xs, ps, los, his = [], [], [], []
    s = np.array([e["success"] for e in sub], float)
    for i in range(len(sub)):
        lo_i = max(0, i + 1 - window)
        k = int(s[lo_i:i + 1].sum())
        n = i + 1 - lo_i
        p, lo, hi = wilson(k, n)
        xs.append(sub[i]["iteration_end"]); ps.append(p); los.append(lo); his.append(hi)
    return np.array(xs), np.array(ps), np.array(los), np.array(his)


def _no_data(ax):
    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)


def make_figure(summ: Dict, its: List[Dict], eps: List[Dict], window: int, out_base: Path) -> None:
    x = np.array([r["iteration"] for r in its], float)
    steps = np.array([r["env_steps_total"] for r in its], float)
    warm = [r["iteration"] for r in its if r["is_warmup"]]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    ax_a, ax_b, ax_c, ax_d = axs.ravel()

    # (a) éxito por nivel
    drawn = False
    for t, c in zip(PLOT_TIERS, ("tab:blue", "tab:orange", "tab:red")):
        sub = [e for e in eps if e["tier"] == t]
        if not sub:
            continue
        xs, p, lo, hi = moving_rate(sub, window)
        start = min(window, max(1, len(sub) // 2)) - 1      # sin el arranque con pocos episodios
        xs, p, lo, hi = xs[start:], p[start:], lo[start:], hi[start:]
        ax_a.plot(xs, p, color=c, lw=1.4, label=f"{t} (n={len(sub)})")
        ax_a.fill_between(xs, lo, hi, color=c, alpha=0.15)
        drawn = True
    if drawn:
        ax_a.set_ylim(-0.02, 1.02)
        ax_a.set_ylabel("Success rate")
        ax_a.legend(fontsize=8, loc="best")
    else:
        _no_data(ax_a)
    ax_a.set_title(f"Training success rate (moving average, {window} episodes)")

    warm_mask = np.array([r["is_warmup"] for r in its], bool)
    ls_pts = "-o" if len(x) <= 30 else "-"

    def series(ax, keys, title, ylabel, log_y=False, skip_warmup=False):
        ok = False
        for k, lab, c in keys:
            y = np.array([r.get(k, float("nan")) for r in its], float)
            if skip_warmup:
                y[warm_mask] = np.nan              # actor congelado: KL y recorte no aplican
            if log_y:
                y[y <= 0] = np.nan
            if np.any(~np.isnan(y)):
                ax.plot(x, y, ls_pts, color=c, lw=1.0, ms=3, label=lab)
                ok = True
        ax.set_title(title)
        if ok:
            ax.set_ylabel(ylabel)
            if log_y:
                ax.set_yscale("log")
        else:
            _no_data(ax)
        return ok

    series(ax_b, [("approx_kl_max", "approx KL (max)", "tab:orange"), ("approx_kl_mean", "approx KL (mean)", "tab:blue")],
           "Approximate KL divergence", "KL", log_y=True, skip_warmup=True)
    tk = summ["kl"]["target_kl"]
    if not math.isnan(tk):
        ax_b.axhline(tk, color="k", ls="--", lw=1, label=f"target KL = {tk:g}")
    series(ax_c, [("clipfrac_mean", "clip fraction", "tab:green")], "PPO clip fraction", "Clip fraction",
           skip_warmup=True)
    series(ax_d, [("explained_variance", "explained variance", "tab:brown")], "Critic explained variance",
           "Explained variance")
    ax_d.axhline(0.0, color="k", lw=1)

    for i, ax in enumerate(axs.ravel()):
        if warm:
            ax.axvspan(min(warm) - 0.5, max(warm) + 0.5, color="0.85", alpha=0.6, zorder=0,
                       label="critic warm-up" if i == 1 else None)
        ax.grid(True, ls="--", alpha=0.5)
        ax.set_xlabel("Iteration")
        if i != 0 or drawn:
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, loc="best")
        if len(x) > 1 and np.all(np.diff(steps) > 0) and i != 0:
            # Ajuste lineal (pasos por iteración casi constantes): extrapola fuera de los datos sin repetir marcas.
            slope, icpt = np.polyfit(x, steps, 1)
            sec = ax.secondary_xaxis("top", functions=(lambda v, m=slope, c=icpt: (m * np.asarray(v) + c) / 1e6,
                                                       lambda s, m=slope, c=icpt: (np.asarray(s) * 1e6 - c) / m))
            sec.set_xlabel("Environment steps (millions)")
    fig.tight_layout()
    fig.savefig(str(out_base) + ".png", dpi=300)
    fig.savefig(str(out_base) + ".pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--poses", default="experiments/rl_sim_v2/eval_poses/v1/eval_poses.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--edge-frac", type=float, default=0.2)
    ap.add_argument("--macro-prefix", default="Train")
    return ap


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    a = build_parser().parse_args(argv)
    run_dir = Path(a.run_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    poses = json.load(open(a.poses))
    summ = summarize(run_dir, poses, a.window, a.edge_frac)
    its = load_iterations(run_dir)
    eps = load_episodes(run_dir)
    assign_tiers(eps, poses)

    (out_dir / "training_summary.json").write_text(json.dumps(_clean(summ), indent=2) + "\n")
    write_tex(summ, out_dir / "training_numbers.tex", a.macro_prefix, run_dir)
    make_figure(summ, its, eps, a.window, out_dir / "training_curves_report")

    e = summ["episodes"]
    log.info("Corrida %s: %s/%s iteraciones (%s de warm-up), %s reanudaciones",
             run_dir.name, summ["iterations_completed"], summ["iterations_planned"],
             summ["warmup_iterations"], summ["n_resumes"])
    log.info("Pasos de entorno %s (%.2f h simuladas), reloj %.2f h", summ["env_steps_total"],
             summ["sim_time_total_s"] / 3600.0, summ["wall_span_h"])
    log.info("Episodios %s, exitos %s (%.1f%%, Wilson %.1f-%.1f)", e["total"], e["successes"],
             100 * e["rate"], 100 * e["lo"], 100 * e["hi"])
    log.info("Por nivel: %s", {t: (b["successes"], b["n"]) for t, b in e["by_tier"].items()})
    log.info("KL mediana %.4f (objetivo %s), early stop %.1f%%", summ["kl"]["median_mean_post_warmup"],
             summ["kl"]["target_kl"], 100 * summ["kl"]["frac_iters_kl_early_stop"])
    log.info("Salidas en %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
