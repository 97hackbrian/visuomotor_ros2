#!/usr/bin/env python3
"""Figura que explica los dos expertos con un intento real del banco (misma posición de la herramienta y mismo ambiente).

    python3 explicacion.py CARPETA_TRAZAS INTENTO SALIDA.png        (trazas: run_experts.py)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/sim/celda_xarm5"))
import experts as E  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = (("campo", "Propuesto", "#257de0"), ("pid", "PID actual", "#f47230"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(13.5, 6.4), dpi=150)
gs = fig.add_gridspec(2, 2, width_ratios=(1.12, 1), hspace=0.52, wspace=0.20, left=0.055, right=0.985, top=0.84, bottom=0.09)
side, row, speed = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
for name, label, color in SERIES:
    L = np.load(f"{sys.argv[1]}/{int(sys.argv[2]):03d}_{name}.npz")["L"]
    L = L[L[:, 1] == 0]
    t, q, p = L[:, 0] - L[0, 0], L[:, 7:12], L[:, 12:15]
    phi = np.arctan2(q[:, 1], q[:, 0])
    tip = q[:, :3] + 0.175 * np.c_[np.sin(q[:, 3]) * np.cos(phi), np.sin(q[:, 3]) * np.sin(phi), -np.cos(q[:, 3])]
    d, h = 100 * np.linalg.norm(tip[:, :2] - p[:, :2], axis=1), 100 * (tip[:, 2] - p[:, 2])
    seen = E.visible(q, p)
    v_img = E.view(q, p)[1]
    side.plot(d, h, color=color, lw=1.6, ls=(0, (1.2, 2.2)), zorder=2)
    side.plot(np.where(seen, d, np.nan), np.where(seen, h, np.nan), color=color, lw=3.2, solid_capstyle="round", zorder=3, label=f"{label}: la ve el {100 * seen.mean():.0f} % del camino")
    row.plot(t, v_img, color=color, lw=2)
    u = np.arange(0, t[-1], 0.05)                                                             # paso parejo: hay sellos de tiempo repetidos
    s = np.linalg.norm(np.gradient(np.stack([np.interp(u, t, q[:, i]) for i in range(3)], 1), 0.05, axis=0), axis=1) * 100
    speed.plot(u, np.convolve(np.pad(s, 2, "edge"), np.ones(5) / 5, "valid"), color=color, lw=2)
    k = int(np.argmin(np.abs(t - (2.4 if name == "pid" else 1.2))))
    side.annotate(label, (d[k], h[k]), xytext=(-14, -10) if name == "pid" else (0, 9), textcoords="offset points", ha="right" if name == "pid" else "center", color=INK, weight="bold")
side.plot(0, 0, marker="o", ms=11, mfc=INK, mec="white", mew=2, zorder=5)
side.annotate("herramienta", (0, 0), xytext=(-12, -3), textcoords="offset points", ha="right", color=INK)
side.set(xlabel="distancia horizontal a la herramienta (cm)", ylabel="altura sobre el punto de sujeción (cm)")
side.invert_xaxis()
side.set_title("Recorrido de la punta de la garra, visto de lado", loc="left", color=INK, fontsize=12, weight="bold")
side.set_ylim(-3, 60)
side.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.03), fontsize=10.5, title="línea punteada: la cámara no ve la herramienta", title_fontsize=9.5, alignment="left")
row.set_ylim(560, -170)
for a, b in ((-170, 0), (480, 560)):
    row.axhspan(a, b, color="#f0f0f0", zorder=0)
for v in (0, 480):
    row.axhline(v, color=MUTED, lw=1)
row.text(7.95, -85, "fuera de la imagen", ha="right", va="center", color=MUTED, fontsize=10)
row.set(ylabel="fila de la imagen", yticks=(0, 240, 480))
row.set_title("Dónde ve la cámara la herramienta", loc="left", color=INK, fontsize=12, weight="bold")
speed.set(xlabel="tiempo (s)", ylabel="velocidad (cm/s)", ylim=(0, None))
speed.set_title("Velocidad del brazo", loc="left", color=INK, fontsize=12, weight="bold")
for ax in (side, row, speed):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
fig.suptitle("El mismo intento con los dos controladores", x=0.055, y=0.965, ha="left", fontsize=15, weight="bold", color=INK)
fig.text(0.055, 0.905, "Celda simulada con el driver y el puente reales. Misma posición de la herramienta, mismo ambiente.", color=MUTED, fontsize=11)
fig.savefig(sys.argv[3], facecolor="white")
