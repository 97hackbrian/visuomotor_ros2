#!/usr/bin/env python3
"""Figura del informe final: distancia mínima entre el TCP y el objeto por episodio (descriptiva, no prevista).

Solo lee los CSV de la evaluación final (base y DPPO con la repetición de d42); escribe la figura y un JSON en --out-dir.
  (a) distribución acumulada de min_dist_tcp_obj_m por nivel y modelo;
  (b) pares ID: distancia mínima con la base frente a DPPO en la misma pose, coloreados por resultado pareado.

Uso (en el contenedor): python3 experiments/rl_sim_v2/eval_v1/report_figures/make_min_dist_figure.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
EV = ROOT / "experiments/rl_sim_v2/eval_v1"
BAD = {"sim_timeout", "spawn_invalid"}


def load(p):
    d = pd.read_csv(p)
    d = d[~d.outcome.isin(BAD)].drop_duplicates("pose_id", keep="last")
    return d.set_index("pose_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(EV / "base_test/eval_episodes.csv"))
    ap.add_argument("--rl", default=str(EV / "rl_test_derived/eval_episodes_d42_rerun_merged.csv"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()
    out = Path(a.out_dir)
    b, r = load(a.base), load(a.rl)
    ids = b.index.intersection(r.index)
    b, r = b.loc[ids], r.loc[ids]
    tiers = [("id", "ID"), ("ood_near", "OOD-cerca"), ("ood_far", "OOD-lejos")]
    tcol = {"id": "#1b9e77", "ood_near": "#d95f02", "ood_far": "#7570b3"}

    stats = {"n_pairs": {}, "median_mm": {}, "paired_id": {}}
    for t, _ in tiers:
        m = b.tier == t
        stats["n_pairs"][t] = int(m.sum())
        stats["median_mm"][t] = {"base": float(b[m].min_dist_tcp_obj_m.median() * 1e3),
                                 "rl": float(r[m].min_dist_tcp_obj_m.median() * 1e3)}
    m = b.tier == "id"
    db, dr = b[m].min_dist_tcp_obj_m.to_numpy(), r[m].min_dist_tcp_obj_m.to_numpy()
    stats["paired_id"] = {"rl_closer": int((dr < db).sum()), "base_closer": int((db < dr).sum()),
                          "ties": int((db == dr).sum()),
                          "median_paired_diff_mm_rl_minus_base": float(np.median(dr - db) * 1e3)}
    sb, sr = b[m].success.astype(bool).to_numpy(), r[m].success.astype(bool).to_numpy()
    cat = np.select([sb & sr, sr & ~sb, sb & ~sr], ["both", "rl", "base"], "none")
    (out / "min_dist_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.4})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"wspace": 0.32})
    for t, lab in tiers:
        mm = b.tier == t
        for d, ls, who in [(b[mm].min_dist_tcp_obj_m, "--", "base"), (r[mm].min_dist_tcp_obj_m, "-", "DPPO")]:
            xs = np.sort(d.to_numpy()) * 1e3
            ax0.step(np.r_[xs[0], xs], np.r_[0, np.arange(1, len(xs) + 1) / len(xs)], where="post",
                     color=tcol[t], ls=ls, lw=1.3)
    ax0.set_xscale("log")
    ax0.set_xlim(0.3, 300)
    ax0.set_ylim(0, 1)
    ax0.set_xlabel("Distancia mínima TCP-objeto en el episodio [mm]")
    ax0.set_ylabel("Fracción acumulada de episodios")
    ax0.grid(alpha=0.25, lw=0.5, which="both")
    h = [Line2D([], [], color=tcol[t], lw=1.6, label=lab) for t, lab in tiers]
    h += [Line2D([], [], color="0.3", ls="-", label="DPPO"), Line2D([], [], color="0.3", ls="--", label="Base")]
    ax0.legend(handles=h, loc="upper left", framealpha=0.92)
    ax0.set_title("(a) Por nivel y modelo")

    style = {"both": ("#1b9e77", "Éxito en ambos"), "rl": ("#d95f02", "Solo DPPO"),
             "base": ("#386cb0", "Solo base"), "none": ("white", "Ninguno")}
    for c in ["none", "both", "rl", "base"]:
        k = cat == c
        ax1.scatter(db[k] * 1e3, dr[k] * 1e3, s=18, c=style[c][0], edgecolors="0.2", linewidths=0.45,
                    label=f"{style[c][1]} ({k.sum()})", zorder=3)
    lim = (0.3, 300)
    ax1.plot(lim, lim, color="0.4", lw=0.8, ls=":", zorder=1)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(*lim)
    ax1.set_ylim(*lim)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Base [mm]")
    ax1.set_ylabel("DPPO [mm]")
    ax1.grid(alpha=0.25, lw=0.5, which="both")
    ax1.legend(loc="upper left", framealpha=0.92)
    p = stats["paired_id"]
    ax1.text(0.97, 0.04, f"DPPO más cerca en {p['rl_closer']} de {len(db)}", transform=ax1.transAxes,
             ha="right", va="bottom", fontsize=7.4)
    ax1.set_title("(b) Pares ID: la misma pose con cada modelo")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_min_dist_tcp_obj.{ext}", dpi=300, bbox_inches="tight")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
