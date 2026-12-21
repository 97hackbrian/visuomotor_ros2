#!/usr/bin/env python3
"""Figuras de la presentación grabada (una idea por figura, letra grande, español, coma decimal).

Lee solo datos versionados: eval_poses.json, rl_episodes.csv y los CSV de la evaluación final. No reutiliza las figuras
del informe: cada una está dibujada para el video, con un solo mensaje.

Uso (en el contenedor): python3 presentacion_cd2026/make_deck_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/rl_sim_v2"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, RED, GREY = "#003e7e", "#d95f02", "#7b3294", "#888888"
plt.rcParams.update({"font.size": 12, "axes.labelsize": 12.5, "legend.fontsize": 11.5, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 1.1})
comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---- 1. Los tres niveles de poses de prueba
doc = json.load(open(EXP / "eval_poses/v1/eval_poses.json"))
poly = np.array(doc["polygon_link_base"])
poses = pd.DataFrame(doc["poses"])
poses = poses[poses.split == "test"]
fig, ax = plt.subplots(figsize=(3.4, 3.7))
ax.fill(poly[:, 1], poly[:, 0], color=BLUE, alpha=0.10, lw=0)
ax.plot(np.r_[poly[:, 1], poly[0, 1]], np.r_[poly[:, 0], poly[0, 0]], color=BLUE, lw=1.8)
for tier, col, lab in [("id", BLUE, "ID"), ("ood_near", ORANGE, "OOD-cerca"), ("ood_far", RED, "OOD-lejos")]:
    s = poses[poses.tier == tier]
    ax.scatter(s.y_lb, s.x_lb, s=11, color=col, label=f"{lab} ({len(s)})", edgecolor="white", linewidth=0.3)
ax.annotate("zona de las\ndemostraciones", xy=(-0.04, 0.03), ha="center", va="center", color=BLUE, fontsize=11.5)
ax.set_xlabel("y (m)")
ax.set_ylabel("x (m)")
ax.invert_xaxis()
ax.set_aspect("equal")
ax.xaxis.set_major_formatter(comma)
ax.yaxis.set_major_formatter(comma)
ax.legend(loc="lower left", frameon=False, handletextpad=0.1, borderaxespad=0.1, markerscale=1.6, fontsize=10.5)
save(fig, "niveles")

# ---- 2. Éxito en entrenamiento dentro de la caja de las demostraciones (descriptivo, con ruido de exploración)
tr = pd.read_csv(EXP / "train_dppo_v7_sim_v2/train_logs/rl_episodes.csv")
box = tr[tr.spawn_region == "id"].sort_values("iteration_end").reset_index(drop=True)
k = 5
edges = np.linspace(0, len(box), k + 1).astype(int)
rate, lo, hi, n_ = [], [], [], []
z = 1.959964
for a, b in zip(edges[:-1], edges[1:]):
    seg = box.iloc[a:b]
    n, x = len(seg), int(seg.success.sum())
    p = x / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    rate.append(100 * p); lo.append(100 * (cen - h)); hi.append(100 * (cen + h)); n_.append((x, n))
fig, ax = plt.subplots(figsize=(3.9, 2.9))
xs = np.arange(1, k + 1)
ax.bar(xs, rate, color=ORANGE, width=0.7)
ax.errorbar(xs, rate, yerr=[np.array(rate) - np.array(lo), np.array(hi) - np.array(rate)], fmt="none", ecolor="black",
            capsize=4, lw=1.4)
for xv, r_, (xx, nn) in zip(xs, rate, n_):
    ax.text(xv, 2.5, f"{xx}/{nn}", ha="center", color="white", fontsize=9.5, fontweight="bold")
ax.set_ylim(0, 75)
ax.set_xticks(xs)
ax.set_xticklabels(["1º", "2º", "3º", "4º", "5º"])
ax.set_xlabel("quinto del entrenamiento")
ax.set_ylabel("episodios con éxito (%)")
save(fig, "entrenamiento")
json.dump({"quintos": n_, "tasa": rate, "ic_lo": lo, "ic_hi": hi, "n_total": len(box)},
          open(OUT / "entrenamiento.json", "w"), indent=1)

# ---- 3. Distancia mínima pinza-objeto en ID: distribución acumulada
BAD = {"sim_timeout", "spawn_invalid"}


def load(p):
    d = pd.read_csv(p)
    return d[~d.outcome.isin(BAD)].drop_duplicates("pose_id", keep="last").set_index("pose_id")


b = load(EXP / "eval_v1/base_test/eval_episodes.csv")
r = load(EXP / "eval_v1/rl_test_derived/eval_episodes_d42_rerun_merged.csv")
ids = [i for i in b.index.intersection(r.index) if i.startswith("id_")]
db = 1000 * b.loc[ids, "min_dist_tcp_obj_m"].to_numpy()
dr = 1000 * r.loc[ids, "min_dist_tcp_obj_m"].to_numpy()
fig, ax = plt.subplots(figsize=(3.9, 3.0))
for d, col, lab in [(db, BLUE, "Base"), (dr, ORANGE, "DPPO")]:
    xs_ = np.sort(d)
    ax.step(xs_, 100 * np.arange(1, len(xs_) + 1) / len(xs_), where="post", color=col, lw=2.4, label=lab)
ax.axvline(30, color="black", ls="--", lw=1.2)
fb, fr = int((db < 30).sum()), int((dr < 30).sum())
ax.annotate(f"a menos de 3 cm\nBase {fb} de {len(db)}\nDPPO {fr} de {len(dr)}", xy=(30, 50), xytext=(45, 8),
            fontsize=10.5, arrowprops=dict(arrowstyle="-|>", lw=1.2))
ax.set_xscale("log")
ax.set_xlim(1, 400)
ax.set_xticks([1, 3, 10, 30, 100, 300])
ax.set_xticklabels(["1", "3", "10", "30", "100", "300"])
ax.set_xlabel("distancia mínima (mm)")
ax.set_ylabel("episodios (%)")
ax.set_ylim(0, 100)
ax.legend(loc="upper left", frameon=False)
save(fig, "precision")
json.dump({"n": len(db), "menos_3cm_base": fb, "menos_3cm_dppo": fr, "mediana_base_mm": float(np.median(db)),
           "mediana_dppo_mm": float(np.median(dr))}, open(OUT / "precision.json", "w"), indent=1)
print("ok", fb, fr, n_)
