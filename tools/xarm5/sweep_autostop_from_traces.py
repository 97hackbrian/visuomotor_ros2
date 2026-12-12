#!/usr/bin/env python3
"""Barrido offline de umbral x paciencia del auto-stop neuronal a partir de replay_traces.npz (sin GPU ni ROS).

Replica de manera exacta la lógica de parada de ``tools/xarm5/replay_policy_offline.py``, verifica cada carpeta contra
su ``replay_report.json`` (tanto en ``0.60 x 5`` episodio por episodio como en los 16 puntos de ``autostop_sweep``) y
evalúa la selección de ``(umbral, patience)`` con ``patience >= 3`` mediante validación cruzada Leave-One-Out (LOO) por
demostración:
  a) Nivel por época: elige ``(umbral, patience)`` en cada ``(modelo, época)``.
  b) Nivel por modelo: elige conjuntamente ``(época, umbral, patience)`` en cada ``modelo``.

Dependencias: únicamente librería estándar de Python, ``numpy`` y ``matplotlib`` (lee ``.zattrs`` JSON del dataset Zarr
directamente sin requerir ``zarr`` ni ``torch``).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(11)]
PATIENCES = [1, 2, 3, 5, 8, 10]
MIN_ELIGIBLE_PATIENCE = 3
FPS_HZ = 20.0


def normalize_source(raw: str) -> str:
    s = (raw or "").strip()
    if s == "fd" or s.startswith("freedrive"):
        return "fd"
    if s in ("v8", "v9"):
        return s
    return s or "unknown"


def load_episode_sources(dataset_path: Path, episodes: list[str]) -> dict[str, str]:
    sources: dict[str, str] = {}
    for ep in episodes:
        zattrs = dataset_path / ep / ".zattrs"
        if not zattrs.exists():
            raise FileNotFoundError(f"No se encontró {zattrs} para leer el atributo 'source'")
        attrs = json.loads(zattrs.read_text(encoding="utf-8"))
        sources[ep] = normalize_source(str(attrs.get("source", "")))
    return sources


def parse_trace_arg(spec: str) -> tuple[str, int, int, Path]:
    if "=" not in spec:
        raise ValueError(f"--trace inválido '{spec}': formato esperado MODELO:EPOCA:SEMILLA=carpeta")
    lhs, rhs = spec.split("=", 1)
    parts = lhs.split(":")
    if len(parts) != 3:
        raise ValueError(f"--trace inválido '{spec}': lado izquierdo debe ser MODELO:EPOCA:SEMILLA")
    model, ep_s, seed_s = parts[0].strip(), parts[1].strip(), parts[2].strip()
    return model, int(ep_s), int(seed_s), Path(rhs).expanduser()


def compute_stop_step(done_preds: np.ndarray, thr: float, pat: int) -> int | None:
    above = done_preds >= thr
    run = 0
    for t, ab in enumerate(above):
        run = run + 1 if ab else 0
        if run >= pat:
            return t
    return None


def evaluate_trace_grid(trace_dir: Path) -> tuple[list[str], dict]:
    npz_path = trace_dir / "replay_traces.npz"
    rep_path = trace_dir / "replay_report.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"Falta {npz_path}")
    if not rep_path.exists():
        raise FileNotFoundError(f"Falta {rep_path}")

    report = json.loads(rep_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as data:
        episodes = [str(e) for e in data["episodes"].tolist()]
        cmds_by_ep = {e: np.asarray(data[f"{e}__cmds"]) for e in episodes}
        demo_by_ep = {e: np.asarray(data[f"{e}__demo"]) for e in episodes}

    n_ep = len(episodes)
    n_thr = len(THRESHOLDS)
    n_pat = len(PATIENCES)

    stop_step = np.full((n_ep, n_thr, n_pat), -1, dtype=np.int32)
    no_stop = np.zeros((n_ep, n_thr, n_pat), dtype=bool)
    early = np.zeros((n_ep, n_thr, n_pat), dtype=bool)
    late = np.zeros((n_ep, n_thr, n_pat), dtype=bool)
    fail = np.zeros((n_ep, n_thr, n_pat), dtype=bool)
    stop_err_mm = np.zeros((n_ep, n_thr, n_pat), dtype=np.float64)
    delay_s = np.full((n_ep, n_thr, n_pat), np.nan, dtype=np.float64)
    t_done_list: list[int | None] = []

    for ei, ep in enumerate(episodes):
        cmds = cmds_by_ep[ep]
        demo = demo_by_ep[ep]
        done_gt = demo[:, 8] >= 0.5
        t_done = int(np.argmax(done_gt)) if done_gt.any() else None
        t_done_list.append(t_done)
        end_gt = demo[-1, :3]
        done_col = cmds[:, 8]

        for ti, thr in enumerate(THRESHOLDS):
            for pi, pat in enumerate(PATIENCES):
                ts = compute_stop_step(done_col, thr, pat)
                if ts is None:
                    no_stop[ei, ti, pi] = True
                    pos = cmds[-1, :3]
                else:
                    stop_step[ei, ti, pi] = ts
                    pos = cmds[ts, :3]
                    if t_done is not None:
                        d_s = (ts - t_done) / FPS_HZ
                        delay_s[ei, ti, pi] = d_s
                        if d_s < -1.0:
                            early[ei, ti, pi] = True
                        elif d_s > 1.0:
                            late[ei, ti, pi] = True
                fail[ei, ti, pi] = no_stop[ei, ti, pi] or early[ei, ti, pi]
                stop_err_mm[ei, ti, pi] = float(np.linalg.norm(pos - end_gt) * 1000.0)

    # --- Verificación obligatoria 2a contra replay_report.json ---
    ti_06 = THRESHOLDS.index(0.60)
    pi_5 = PATIENCES.index(5)
    rep_eps = report["episodes"]
    if [r["episode"] for r in rep_eps] != episodes:
        raise RuntimeError(f"{trace_dir}: lista de episodios en npz no coincide con replay_report.json")

    for ei, r in enumerate(rep_eps):
        calc_step = None if no_stop[ei, ti_06, pi_5] else int(stop_step[ei, ti_06, pi_5])
        if calc_step != r["autostop_step"]:
            raise RuntimeError(
                f"{trace_dir} ({r['episode']}): autostop_step 0.60x5 calculado={calc_step} != report={r['autostop_step']}"
            )
        if t_done_list[ei] != r["demo_done_step"]:
            raise RuntimeError(
                f"{trace_dir} ({r['episode']}): demo_done_step calculado={t_done_list[ei]} != report={r['demo_done_step']}"
            )

    calc_rate = float(np.mean(~no_stop[:, ti_06, pi_5]))
    rep_rate = float(report["summary"]["autostop_rate"])
    if abs(calc_rate - rep_rate) > 1e-12:
        raise RuntimeError(f"{trace_dir}: autostop_rate 0.60x5 calculado={calc_rate} != report={rep_rate}")

    calc_prem = int(np.sum(early[:, ti_06, pi_5]))
    rep_prem = int(report["summary"]["premature_stops"])
    if calc_prem != rep_prem:
        raise RuntimeError(f"{trace_dir}: premature_stops 0.60x5 calculado={calc_prem} != report={rep_prem}")

    # 16 puntos de autostop_sweep (0.5..0.8 x 1, 3, 5, 10)
    sweep_map = {(round(float(s["threshold"]), 2), int(s["patience"])): s for s in report["autostop_sweep"]}
    if len(sweep_map) != 16:
        raise RuntimeError(f"{trace_dir}: se esperaban 16 puntos en autostop_sweep, hay {len(sweep_map)}")
    for thr_chk in (0.50, 0.60, 0.70, 0.80):
        ti = THRESHOLDS.index(thr_chk)
        for pat_chk in (1, 3, 5, 10):
            pi = PATIENCES.index(pat_chk)
            ref = sweep_map[(thr_chk, pat_chk)]
            sr = float(np.mean(~no_stop[:, ti, pi]))
            pr = int(np.sum(early[:, ti, pi]))
            d2g_med_all = float(np.median(stop_err_mm[:, ti, pi]))
            if abs(sr - float(ref["stop_rate"])) > 1e-12:
                raise RuntimeError(f"{trace_dir} ({thr_chk}x{pat_chk}): stop_rate {sr} != {ref['stop_rate']}")
            if pr != int(ref["premature_gt_1s"]):
                raise RuntimeError(f"{trace_dir} ({thr_chk}x{pat_chk}): premature_gt_1s {pr} != {ref['premature_gt_1s']}")
            if abs(d2g_med_all - float(ref["stop_to_goal_mm_median"])) > 1e-4:
                raise RuntimeError(
                    f"{trace_dir} ({thr_chk}x{pat_chk}): stop_to_goal_mm_median {d2g_med_all} != {ref['stop_to_goal_mm_median']}"
                )

    return episodes, {
        "dir": str(trace_dir),
        "no_stop": no_stop,
        "early": early,
        "late": late,
        "fail": fail,
        "stop_err_mm": stop_err_mm,
    }


def grid_matrices_for_mask(tdict: dict, mask: np.ndarray) -> dict:
    n_thr, n_pat = len(THRESHOLDS), len(PATIENCES)
    no_stop = tdict["no_stop"][mask]
    early = tdict["early"][mask]
    late = tdict["late"][mask]
    fail = tdict["fail"][mask]
    err = tdict["stop_err_mm"][mask]

    med_stopped = np.full((n_thr, n_pat), np.nan, dtype=np.float64)
    p90_stopped = np.full((n_thr, n_pat), np.nan, dtype=np.float64)
    for ti in range(n_thr):
        for pi in range(n_pat):
            st_mask = ~no_stop[:, ti, pi]
            if np.any(st_mask):
                vals = err[st_mask, ti, pi]
                med_stopped[ti, pi] = float(np.median(vals))
                p90_stopped[ti, pi] = float(np.percentile(vals, 90))

    def _fmt_mat(m: np.ndarray) -> list[list[float | None]]:
        return [[None if np.isnan(v) else round(float(v), 2) for v in row] for row in m]

    return {
        "n": int(np.sum(mask)),
        "no_stop": no_stop.sum(axis=0).astype(int).tolist(),
        "early": early.sum(axis=0).astype(int).tolist(),
        "late": late.sum(axis=0).astype(int).tolist(),
        "failures": fail.sum(axis=0).astype(int).tolist(),
        "stop_err_stopped_median_mm": _fmt_mat(med_stopped),
        "stop_err_stopped_p90_mm": _fmt_mat(p90_stopped),
    }


def score_candidate_on_subset(seed_dicts: list[dict], demo_mask: np.ndarray, ti: int, pi: int) -> tuple:
    """Devuelve la tupla a minimizar: (fallas medias, mediana media donde para, p90 medio donde para, desempate nominal)."""
    fails = []
    meds = []
    p90s = []
    for sd in seed_dicts:
        fails.append(int(sd["fail"][demo_mask, ti, pi].sum()))
        st_mask = ~sd["no_stop"][demo_mask, ti, pi]
        if np.any(st_mask):
            vals = sd["stop_err_mm"][demo_mask, ti, pi][st_mask]
            meds.append(float(np.median(vals)))
            p90s.append(float(np.percentile(vals, 90)))
        else:
            meds.append(float("inf"))
            p90s.append(float("inf"))
    mean_fail = float(np.mean(fails))
    mean_med = float(np.mean(meds)) if all(np.isfinite(meds)) else float("inf")
    mean_p90 = float(np.mean(p90s)) if all(np.isfinite(p90s)) else float("inf")
    thr = THRESHOLDS[ti]
    pat = PATIENCES[pi]
    return (
        round(mean_fail, 9),
        round(mean_med, 6) if np.isfinite(mean_med) else float("inf"),
        round(mean_p90, 6) if np.isfinite(mean_p90) else float("inf"),
        abs(pat - 5),
        round(abs(thr - 0.60), 4),
        -pat,
        thr,
    )


def eval_fixed_point(seed_dicts: list[dict], seeds: list[int], ti: int, pi: int) -> dict:
    by_seed = {}
    fails = []
    meds = []
    p90s = []
    for s, sd in zip(seeds, seed_dicts):
        ns = int(sd["no_stop"][:, ti, pi].sum())
        ea = int(sd["early"][:, ti, pi].sum())
        la = int(sd["late"][:, ti, pi].sum())
        fa = int(sd["fail"][:, ti, pi].sum())
        st = ~sd["no_stop"][:, ti, pi]
        vals = sd["stop_err_mm"][st, ti, pi]
        med = round(float(np.median(vals)), 2) if vals.size else None
        p90 = round(float(np.percentile(vals, 90)), 2) if vals.size else None
        by_seed[str(s)] = {
            "failures": fa,
            "no_stop": ns,
            "early": ea,
            "late": la,
            "stop_err_stopped_median_mm": med,
            "stop_err_stopped_p90_mm": p90,
        }
        fails.append(fa)
        if med is not None:
            meds.append(med)
            p90s.append(p90)
    return {
        "threshold": THRESHOLDS[ti],
        "patience": PATIENCES[pi],
        "failures_mean": round(float(np.mean(fails)), 3),
        "failures_range": [int(min(fails)), int(max(fails))],
        "failures_by_seed": {str(s): by_seed[str(s)]["failures"] for s in seeds},
        "stop_err_stopped_median_mm_mean": round(float(np.mean(meds)), 2) if meds else None,
        "stop_err_stopped_p90_mm_mean": round(float(np.mean(p90s)), 2) if p90s else None,
        "by_seed": by_seed,
    }


def loo_per_epoch(seed_dicts: list[dict], seeds: list[int], n_ep: int) -> dict:
    eligible_pis = [pi for pi, p in enumerate(PATIENCES) if p >= MIN_ELIGIBLE_PATIENCE]
    n_seeds = len(seeds)
    loo_no_stop = np.zeros((n_seeds, n_ep), dtype=bool)
    loo_early = np.zeros((n_seeds, n_ep), dtype=bool)
    loo_late = np.zeros((n_seeds, n_ep), dtype=bool)
    loo_fail = np.zeros((n_seeds, n_ep), dtype=bool)
    loo_err = np.zeros((n_seeds, n_ep), dtype=np.float64)
    chosen_counts: Counter[str] = Counter()

    for hold_i in range(n_ep):
        mask = np.ones(n_ep, dtype=bool)
        mask[hold_i] = False
        best_key = None
        best_pair = (0, eligible_pis[0])
        for ti in range(len(THRESHOLDS)):
            for pi in eligible_pis:
                key = score_candidate_on_subset(seed_dicts, mask, ti, pi)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (ti, pi)
        b_ti, b_pi = best_pair
        chosen_counts[f"{THRESHOLDS[b_ti]:.2f}x{PATIENCES[b_pi]}"] += 1
        for si, sd in enumerate(seed_dicts):
            loo_no_stop[si, hold_i] = sd["no_stop"][hold_i, b_ti, b_pi]
            loo_early[si, hold_i] = sd["early"][hold_i, b_ti, b_pi]
            loo_late[si, hold_i] = sd["late"][hold_i, b_ti, b_pi]
            loo_fail[si, hold_i] = sd["fail"][hold_i, b_ti, b_pi]
            loo_err[si, hold_i] = sd["stop_err_mm"][hold_i, b_ti, b_pi]

    by_seed = {}
    fails, meds, p90s = [], [], []
    for si, s in enumerate(seeds):
        fa = int(loo_fail[si].sum())
        ns = int(loo_no_stop[si].sum())
        ea = int(loo_early[si].sum())
        la = int(loo_late[si].sum())
        st = ~loo_no_stop[si]
        vals = loo_err[si, st]
        med = round(float(np.median(vals)), 2) if vals.size else None
        p90 = round(float(np.percentile(vals, 90)), 2) if vals.size else None
        by_seed[str(s)] = {
            "failures": fa,
            "no_stop": ns,
            "early": ea,
            "late": la,
            "stop_err_stopped_median_mm": med,
            "stop_err_stopped_p90_mm": p90,
        }
        fails.append(fa)
        if med is not None:
            meds.append(med)
            p90s.append(p90)

    # Elección en las 48 demos completas (recomendación para robot; desempeño in-sample optimista)
    full_mask = np.ones(n_ep, dtype=bool)
    best_full_key = None
    best_full_pair = (0, eligible_pis[0])
    for ti in range(len(THRESHOLDS)):
        for pi in eligible_pis:
            key = score_candidate_on_subset(seed_dicts, full_mask, ti, pi)
            if best_full_key is None or key < best_full_key:
                best_full_key = key
                best_full_pair = (ti, pi)

    return {
        "loo_honest": {
            "failures_mean": round(float(np.mean(fails)), 3),
            "failures_range": [int(min(fails)), int(max(fails))],
            "failures_by_seed": {str(s): by_seed[str(s)]["failures"] for s in seeds},
            "stop_err_stopped_median_mm_mean": round(float(np.mean(meds)), 2) if meds else None,
            "stop_err_stopped_p90_mm_mean": round(float(np.mean(p90s)), 2) if p90s else None,
            "fold_choices": dict(chosen_counts.most_common()),
            "by_seed": by_seed,
        },
        "full_48_optimistic": eval_fixed_point(seed_dicts, seeds, best_full_pair[0], best_full_pair[1]),
        "nominal_060x5": eval_fixed_point(seed_dicts, seeds, THRESHOLDS.index(0.60), PATIENCES.index(5)),
    }


def loo_per_model(epoch_map: dict[int, tuple[list[int], list[dict]]], n_ep: int) -> dict:
    """Elige conjuntamente (época, umbral, patience>=3) en cada pliegue de 47 demos."""
    epochs_sorted = sorted(epoch_map.keys())
    common_seeds = sorted(set.intersection(*(set(epoch_map[ep][0]) for ep in epochs_sorted)))
    if not common_seeds:
        raise RuntimeError("No hay semillas comunes entre las épocas del modelo para LOO conjunto")

    aligned: dict[int, list[dict]] = {}
    for ep in epochs_sorted:
        ep_seeds, ep_dicts = epoch_map[ep]
        idx_map = {s: i for i, s in enumerate(ep_seeds)}
        aligned[ep] = [ep_dicts[idx_map[s]] for s in common_seeds]

    eligible_pis = [pi for pi, p in enumerate(PATIENCES) if p >= MIN_ELIGIBLE_PATIENCE]
    n_seeds = len(common_seeds)
    loo_no_stop = np.zeros((n_seeds, n_ep), dtype=bool)
    loo_early = np.zeros((n_seeds, n_ep), dtype=bool)
    loo_late = np.zeros((n_seeds, n_ep), dtype=bool)
    loo_fail = np.zeros((n_seeds, n_ep), dtype=bool)
    loo_err = np.zeros((n_seeds, n_ep), dtype=np.float64)
    chosen_counts: Counter[str] = Counter()

    for hold_i in range(n_ep):
        mask = np.ones(n_ep, dtype=bool)
        mask[hold_i] = False
        best_key = None
        best_triple = (epochs_sorted[0], 0, eligible_pis[0])
        for ep in epochs_sorted:
            sdicts = aligned[ep]
            for ti in range(len(THRESHOLDS)):
                for pi in eligible_pis:
                    key = score_candidate_on_subset(sdicts, mask, ti, pi) + (ep,)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_triple = (ep, ti, pi)
        b_ep, b_ti, b_pi = best_triple
        chosen_counts[f"e{b_ep}:{THRESHOLDS[b_ti]:.2f}x{PATIENCES[b_pi]}"] += 1
        for si, sd in enumerate(aligned[b_ep]):
            loo_no_stop[si, hold_i] = sd["no_stop"][hold_i, b_ti, b_pi]
            loo_early[si, hold_i] = sd["early"][hold_i, b_ti, b_pi]
            loo_late[si, hold_i] = sd["late"][hold_i, b_ti, b_pi]
            loo_fail[si, hold_i] = sd["fail"][hold_i, b_ti, b_pi]
            loo_err[si, hold_i] = sd["stop_err_mm"][hold_i, b_ti, b_pi]

    by_seed = {}
    fails, meds, p90s = [], [], []
    for si, s in enumerate(common_seeds):
        fa = int(loo_fail[si].sum())
        ns = int(loo_no_stop[si].sum())
        ea = int(loo_early[si].sum())
        la = int(loo_late[si].sum())
        st = ~loo_no_stop[si]
        vals = loo_err[si, st]
        med = round(float(np.median(vals)), 2) if vals.size else None
        p90 = round(float(np.percentile(vals, 90)), 2) if vals.size else None
        by_seed[str(s)] = {
            "failures": fa,
            "no_stop": ns,
            "early": ea,
            "late": la,
            "stop_err_stopped_median_mm": med,
            "stop_err_stopped_p90_mm": p90,
        }
        fails.append(fa)
        if med is not None:
            meds.append(med)
            p90s.append(p90)

    full_mask = np.ones(n_ep, dtype=bool)
    best_full_key = None
    best_full_triple = (epochs_sorted[0], 0, eligible_pis[0])
    for ep in epochs_sorted:
        sdicts = aligned[ep]
        for ti in range(len(THRESHOLDS)):
            for pi in eligible_pis:
                key = score_candidate_on_subset(sdicts, full_mask, ti, pi) + (ep,)
                if best_full_key is None or key < best_full_key:
                    best_full_key = key
                    best_full_triple = (ep, ti, pi)
    f_ep, f_ti, f_pi = best_full_triple
    opt = eval_fixed_point(aligned[f_ep], common_seeds, f_ti, f_pi)
    opt["epoch"] = f_ep

    return {
        "seeds": common_seeds,
        "loo_honest": {
            "failures_mean": round(float(np.mean(fails)), 3),
            "failures_range": [int(min(fails)), int(max(fails))],
            "failures_by_seed": {str(s): by_seed[str(s)]["failures"] for s in common_seeds},
            "stop_err_stopped_median_mm_mean": round(float(np.mean(meds)), 2) if meds else None,
            "stop_err_stopped_p90_mm_mean": round(float(np.mean(p90s)), 2) if p90s else None,
            "fold_choices": dict(chosen_counts.most_common()),
            "by_seed": by_seed,
        },
        "full_48_optimistic": opt,
    }


def plot_heatmaps(mean_fail_grids: dict[str, dict[int, np.ndarray]],
                  per_epoch_res: dict[str, dict[int, dict]],
                  out_png: Path) -> None:
    models = list(mean_fail_grids.keys())
    all_epochs = sorted({ep for m in models for ep in mean_fail_grids[m].keys()})
    nrows = len(models)
    ncols = len(all_epochs)

    all_vals = np.concatenate([g.ravel() for m in models for g in mean_fail_grids[m].values()])
    vmin = float(np.min(all_vals))
    vmax = float(min(48.0, max(np.percentile(all_vals, 92), vmin + 6.0)))

    fig, axs = plt.subplots(nrows, ncols, figsize=(4.6 * ncols + 0.8, 4.3 * nrows), squeeze=False)
    fig.suptitle(
        "Offline Auto-Stop Failure Heatmaps (no-stop + premature > 1 s, mean across seeds, 48 val demos)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )

    ti_nom = THRESHOLDS.index(0.60)
    pi_nom = PATIENCES.index(5)
    split_x = next((i - 0.5 for i, p in enumerate(PATIENCES) if p >= MIN_ELIGIBLE_PATIENCE), None)
    last_im = None

    for ri, model in enumerate(models):
        for ci, ep in enumerate(all_epochs):
            ax = axs[ri, ci]
            if ep not in mean_fail_grids[model]:
                ax.axis("off")
                continue
            grid = mean_fail_grids[model][ep]
            im = ax.imshow(grid, cmap="YlOrRd", vmin=vmin, vmax=vmax, aspect="auto")
            last_im = im

            for ti in range(len(THRESHOLDS)):
                for pi in range(len(PATIENCES)):
                    val = grid[ti, pi]
                    norm_v = (val - vmin) / max(1e-6, vmax - vmin)
                    txt_color = "white" if norm_v > 0.62 else "#222222"
                    ax.text(pi, ti, f"{val:.1f}", ha="center", va="center", fontsize=8, color=txt_color)

            if split_x is not None and split_x > 0:
                ax.axvline(split_x, color="#222222", linestyle=":", linewidth=1.3)

            # Celda nominal 0.60 x 5 (marco azul discontinuo)
            ax.add_patch(Rectangle((pi_nom - 0.5, ti_nom - 0.5), 1.0, 1.0,
                                   fill=False, edgecolor="#1d5fa7", linewidth=1.8, linestyle="--"))

            # Óptimo elegible (patience >= 3) en las 48 demos (marco verde sólido)
            opt = per_epoch_res[model][ep]["full_48_optimistic"]
            ti_opt = THRESHOLDS.index(opt["threshold"])
            pi_opt = PATIENCES.index(opt["patience"])
            ax.add_patch(Rectangle((pi_opt - 0.5, ti_opt - 0.5), 1.0, 1.0,
                                   fill=False, edgecolor="#0f8a4b", linewidth=2.3))

            nom_f = per_epoch_res[model][ep]["nominal_060x5"]["failures_mean"]
            loo_f = per_epoch_res[model][ep]["loo_honest"]["failures_mean"]
            ax.set_title(
                f"{model} e{ep}  |  0.60×5: {nom_f:.1f}  ·  LOO(p≥3): {loo_f:.1f}\n"
                f"48-demo opt: {opt['threshold']:.2f}×{opt['patience']} ({opt['failures_mean']:.1f})",
                fontsize=9.5,
                fontweight="bold",
            )
            ax.set_xticks(range(len(PATIENCES)))
            ax.set_xticklabels([str(p) for p in PATIENCES], fontsize=8.5)
            ax.set_yticks(range(len(THRESHOLDS)))
            ax.set_yticklabels([f"{t:.2f}" for t in THRESHOLDS], fontsize=8.5)
            if ri == nrows - 1:
                ax.set_xlabel("Patience (consecutive steps; dotted line: p ≥ 3)", fontsize=9)
            if ci == 0:
                ax.set_ylabel("Done threshold", fontsize=9)

    fig.subplots_adjust(left=0.07, right=0.90, top=0.91, bottom=0.07, wspace=0.22, hspace=0.34)
    if last_im is not None:
        cax = fig.add_axes([0.92, 0.15, 0.018, 0.70])
        cb = fig.colorbar(last_im, cax=cax)
        cb.set_label("Mean failures across seeds (out of 48 demos)", fontsize=9.5)

    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", action="append", required=True,
                    help="MODELO:EPOCA:SEMILLA=carpeta_del_replay (repetible)")
    ap.add_argument("--dataset", required=True,
                    help="Ruta al dataset .zarr para leer el atributo 'source' de cada episodio")
    ap.add_argument("--out-dir", required=True,
                    help="Directorio de salida para summary.json y la figura PNG")
    ap.add_argument("--fig-name", default="autostop_sweep_heatmaps.png",
                    help="Nombre del archivo PNG de mapas de calor")
    args = ap.parse_args(argv)

    dataset_path = Path(args.dataset).expanduser()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    parsed = [parse_trace_arg(t) for t in args.trace]
    ref_episodes: list[str] | None = None
    traces: dict[str, dict[int, dict[int, dict]]] = {}
    model_order: list[str] = []

    for model, epoch, seed, folder in parsed:
        if model not in model_order:
            model_order.append(model)
        eps, tdict = evaluate_trace_grid(folder)
        if ref_episodes is None:
            ref_episodes = eps
        elif eps != ref_episodes:
            raise RuntimeError(f"{folder}: episodios distintos a la primera traza")
        traces.setdefault(model, {}).setdefault(epoch, {})[seed] = tdict

    assert ref_episodes is not None
    print(f"[VERIFY OK] {len(parsed)}/{len(parsed)} trazas coinciden exacto con replay_report.json "
          f"(0.60x5 en {len(ref_episodes)} demos + 16 puntos de autostop_sweep).")

    ep_sources = load_episode_sources(dataset_path, ref_episodes)
    src_names = sorted(set(ep_sources.values()))
    n_ep = len(ref_episodes)
    all_mask = np.ones(n_ep, dtype=bool)
    src_masks = {src: np.array([ep_sources[e] == src for e in ref_episodes], dtype=bool) for src in src_names}

    grid_summary: dict = {}
    per_epoch_selection: dict[str, dict[int, dict]] = {}
    per_model_selection: dict[str, dict] = {}
    mean_fail_grids: dict[str, dict[int, np.ndarray]] = {}

    for model in model_order:
        grid_summary[model] = {}
        per_epoch_selection[model] = {}
        mean_fail_grids[model] = {}
        epoch_map_for_model: dict[int, tuple[list[int], list[dict]]] = {}

        for epoch in sorted(traces[model].keys()):
            seeds = sorted(traces[model][epoch].keys())
            sdicts = [traces[model][epoch][s] for s in seeds]
            epoch_map_for_model[epoch] = (seeds, sdicts)

            by_seed_out = {}
            fail_stack = []
            for s, sd in zip(seeds, sdicts):
                fail_stack.append(sd["fail"].sum(axis=0).astype(np.float64))
                by_seed_out[str(s)] = {
                    "all": grid_matrices_for_mask(sd, all_mask),
                    "by_source": {src: grid_matrices_for_mask(sd, smask) for src, smask in src_masks.items()},
                }

            mean_fail = np.mean(np.stack(fail_stack, axis=0), axis=0)
            mean_fail_grids[model][epoch] = mean_fail
            grid_summary[model][str(epoch)] = {
                "seeds": seeds,
                "mean_failures_grid": [[round(float(v), 3) for v in row] for row in mean_fail],
                "by_seed": by_seed_out,
            }
            per_epoch_selection[model][epoch] = loo_per_epoch(sdicts, seeds, n_ep)

        per_model_selection[model] = loo_per_model(epoch_map_for_model, n_ep)

    fig_path = out_dir / args.fig_name
    plot_heatmaps(mean_fail_grids, per_epoch_selection, fig_path)

    summary_payload = {
        "episodes": ref_episodes,
        "episode_sources": ep_sources,
        "source_counts": {src: int(smask.sum()) for src, smask in src_masks.items()},
        "grid": {
            "thresholds": THRESHOLDS,
            "patiences": PATIENCES,
            "min_eligible_patience": MIN_ELIGIBLE_PATIENCE,
        },
        "verification": {
            "checked_traces": len(parsed),
            "exact_match_060x5_all_demos": True,
            "exact_match_16pt_autostop_sweep": True,
        },
        "selection_per_epoch": {
            m: {str(ep): per_epoch_selection[m][ep] for ep in sorted(per_epoch_selection[m].keys())}
            for m in model_order
        },
        "selection_per_model": per_model_selection,
        "grid_metrics": grid_summary,
    }

    summary_path = out_dir / "summary.json"
    summary_text = json.dumps(summary_payload, indent=None, separators=(",", ":"))
    # Si con indent=2 cabe holgadamente en < 900 KB usamos formato legible con listas compactas
    pretty_lines = json.dumps(summary_payload, indent=2)
    if len(pretty_lines.encode("utf-8")) <= 950_000:
        summary_path.write_text(pretty_lines, encoding="utf-8")
    else:
        summary_path.write_text(summary_text, encoding="utf-8")

    size_kb = summary_path.stat().st_size / 1024.0
    print(f"[OK] summary.json escrito en {summary_path} ({size_kb:.1f} KB)")
    print(f"[OK] figura PNG escrita en {fig_path} ({fig_path.stat().st_size / 1024.0:.1f} KB)")

    for m in model_order:
        pm = per_model_selection[m]
        print(
            f"MODELO {m}: LOO conjunto (época, thr, pat>=3) -> fallas={pm['loo_honest']['failures_mean']:.2f} "
            f"rango={pm['loo_honest']['failures_range']} elecciones={pm['loo_honest']['fold_choices']} | "
            f"48-demo opt -> e{pm['full_48_optimistic']['epoch']} "
            f"{pm['full_48_optimistic']['threshold']:.2f}x{pm['full_48_optimistic']['patience']} "
            f"(fallas={pm['full_48_optimistic']['failures_mean']:.2f})"
        )
        for ep in sorted(per_epoch_selection[m].keys()):
            pe = per_epoch_selection[m][ep]
            nom = pe["nominal_060x5"]
            loo = pe["loo_honest"]
            opt = pe["full_48_optimistic"]
            print(
                f"  {m} e{ep:3d}: 0.60x5={nom['failures_mean']:.2f} {nom['failures_range']} | "
                f"LOO(p>=3)={loo['failures_mean']:.2f} {loo['failures_range']} ({loo['fold_choices']}) | "
                f"48-opt={opt['threshold']:.2f}x{opt['patience']} -> {opt['failures_mean']:.2f} {opt['failures_range']}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
