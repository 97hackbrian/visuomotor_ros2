#!/usr/bin/env python3
"""Figuras de la presentación grabada (una idea por figura, letra grande, español, coma decimal).

Lee datos versionados: eval_poses.json, rl_episodes.csv, los CSV de la evaluación final y la figura de escena del
informe. Los cuadros de la tarea salen del video de validación id_val_004 (experiments/rl_sim_v2/videos/2026-12-18/,
fuera de git); sin el video se conserva figs/tarea.*. Cada figura está dibujada para el video, con un solo mensaje.
Los niveles de los episodios de entrenamiento se asignan como en tools/sim/summarize_rl_training.py (envolvente de v7 y
caja de acciones), igual que en el informe.

Uso (en el contenedor): python3 presentacion_cd2026/make_deck_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/sim"))
from summarize_rl_training import assign_tiers, load_episodes  # noqa: E402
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


# ---- 1. Los tres niveles de poses de prueba: envolvente de v7 (zona de las demostraciones) y caja de acciones de la base
doc = json.load(open(EXP / "eval_poses/v1/eval_poses.json"))
hull = np.array(doc["hull_xy_link_base"])          # [x, y] en link_base
bx, by = doc["action_box_base_link_base"]["x"], doc["action_box_base_link_base"]["y"]
poses = pd.DataFrame(doc["poses"])
poses = poses[poses.split == "test"]
fig, ax = plt.subplots(figsize=(4.1, 3.0))
ax.fill(hull[:, 1], hull[:, 0], color=BLUE, alpha=0.13, lw=0)
ax.plot(np.r_[hull[:, 1], hull[0, 1]], np.r_[hull[:, 0], hull[0, 0]], color=BLUE, lw=1.8,
        label="zona de las demostraciones")
ax.plot([by[0], by[1], by[1], by[0], by[0]], [bx[0], bx[0], bx[1], bx[1], bx[0]], color="black", lw=1.3, ls="--",
        label="alcance de las acciones de la base")
lab_x = {"id": 0.265, "ood_near": 0.188, "ood_far": 0.145}
for tier, col, lab in [("id", BLUE, "ID"), ("ood_near", ORANGE, "OOD-cerca"), ("ood_far", RED, "OOD-lejos")]:
    s_ = poses[poses.tier == tier]
    ax.scatter(s_.y_lb, s_.x_lb, s=13, color=col, edgecolor="white", linewidth=0.3)
    ax.text(-0.275, lab_x[tier], f"{lab} ({len(s_)})", color=col, fontsize=12, fontweight="bold", va="center")
ax.set_xlabel("y (m)")
ax.set_ylabel("x (m)")
ax.set_xlim(0.31, -0.52)
ax.set_ylim(0.10, 0.36)
ax.set_xticks([0.2, 0.0, -0.2])
ax.xaxis.set_major_formatter(comma)
ax.yaxis.set_major_formatter(comma)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, handletextpad=0.4, fontsize=11)
save(fig, "niveles")

# ---- 2. Éxito en entrenamiento en el nivel ID (descriptivo, con ruido de exploración). Mismo nivel que el informe:
# primer y último bloque de ceil(0,2 n) episodios (14 de 49 y 22 de 49); los 3 bloques centrales reparten el resto.
eps = load_episodes(EXP / "train_dppo_v7_sim_v2/train_logs")
assign_tiers(eps, doc)
box = [e for e in eps if e["tier"] == "id"]
k = 5
m = int(np.ceil(0.2 * len(box)))
mid = np.linspace(m, len(box) - m, k - 1).round().astype(int)
edges = np.r_[0, mid, len(box)]
rate, lo, hi, n_ = [], [], [], []
z = 1.959964
for a, b in zip(edges[:-1], edges[1:]):
    seg = box[a:b]
    n, x = len(seg), int(sum(e["success"] for e in seg))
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
ax.set_xticklabels(["1.º", "2.º", "3.º", "4.º", "5.º"])
ax.set_xlabel("bloque de episodios ID, en orden")
ax.set_ylabel("episodios con éxito (%)")
save(fig, "entrenamiento")
json.dump({"bloques": n_, "tasa": rate, "ic_lo": lo, "ic_hi": hi, "n_total": len(box)},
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

# ---- 4. La tarea: vista externa del episodio de validación id_val_004 (inicio, toma, objeto arriba y de vuelta)
VID = EXP / "videos/2026-12-18/id_val_004_success.mp4"
if VID.exists():
    import cv2  # noqa: E402
    cap = cv2.VideoCapture(str(VID))
    frames = []
    for t in (14.0, 25.5, 30.5):
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * t)
        ok, bgr = cap.read()
        assert ok, f"sin cuadro en {t} s"
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        frames.append(im.crop((150, 112, 640, 452)))      # vista externa, sin el texto superpuesto ni la etiqueta
    cap.release()
    fig, axs = plt.subplots(1, 3, figsize=(6.0, 1.75))
    for a_, im, lab in zip(axs, frames, ["1. inicio en HOME", "2. toma la tijera", "3. la sube y vuelve"]):
        a_.imshow(im)
        a_.set_title(lab, fontsize=13, loc="left")
        a_.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.85, bottom=0.01, wspace=0.04)
    save(fig, "tarea")

# ---- 5. La escena: primer cuadro de la cámara de muñeca en una demostración de v7, en la escena actual y en la
# reconstruida (mismas fuentes que la Figura 2 del informe; el cuadro de v7 se recorta de esa figura)
D = EXP / "diagnostics"
v7 = Image.open(D / "2026-12-18_scene_v7layout/fig_scene_rebuilt.png").convert("RGB").crop((30, 159, 709, 837))
now = Image.open(D / "2026-12-17/render_gui_home/oct1.png").convert("RGB")
reb = Image.open(D / "2026-12-18_scene_v7layout/home_frames/oct1.png").convert("RGB")
fig, axs = plt.subplots(1, 3, figsize=(6.0, 2.25))
for a_, im, lab in zip(axs, [v7, now, reb], ["demostraciones (v7)", "escena actual", "escena reconstruida"]):
    a_.imshow(im.resize((512, 512), Image.LANCZOS))
    a_.set_title(lab, fontsize=13.5)
    a_.axis("off")
fig.subplots_adjust(left=0.005, right=0.995, top=0.86, bottom=0.01, wspace=0.05)
save(fig, "escena")
print("ok", fb, fr, n_)
