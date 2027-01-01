#!/usr/bin/env python3
"""Where each tool appears in the demonstrations of a plan, seen from above: one panel per catalogue, with the grasp point and which way the gripper's camera looks when it closes. It only reads the plan.

    python3 tools/sim/celda_xarm5/plot_places.py experiments/celda_xarm5/catalogs_v1/plan.json experiments/celda_xarm5/catalogs_v1/places.png
"""
import json
import math
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ONE, ALL, INK, SOFT = "#2a78d6", "#eb6834", "#0b0b0b", "#898781"
NAMES = {"pruning_shears": "pruning shears", "fruit_shears": "fruit shears", "sickle": "sickle", "fruit_picker": "fruit picker", "sprayer": "sprayer"}
plan = json.load(open(sys.argv[1]))
fig, axes = plt.subplots(1, 5, figsize=(15.5, 5.0), sharex=True, sharey=True, facecolor="#fcfcfb")
for ax, (t, name) in zip(axes, NAMES.items()):
    R = plan["catalogs"][t]
    ax.set_facecolor("#fcfcfb")
    cx, cy, w, h = -0.02, 0.75, 0.747, 0.70                                    # the table in its nominal place: y across, x ahead of the robot
    ax.add_patch(plt.Rectangle((-(cx + w / 2), cy - h / 2), w, h, fc="#f1f0ec", ec=SOFT, lw=1, zorder=0))
    for many, color in (("one", ONE), ("all", ALL)):
        q = [d for d in R if d["tools_on_table"] == many]
        p = np.array([d["grasp_xyz_m"][:2] for d in q])
        a = np.array([math.atan2(y, x) - math.radians(d["last_joint_deg"]) for d, (x, y) in zip(q, p)])      # the yaw of the wrist: towards the blades
        ax.quiver(-p[:, 1], p[:, 0], -np.sin(a), np.cos(a), color=color, angles="xy", scale=26, width=0.0045, headwidth=4, headlength=5, alpha=0.75, zorder=3)
    ax.plot(0, 0, marker="s", ms=13, color=INK, zorder=4)
    ax.text(0, -0.075, "robot", ha="center", va="top", fontsize=9, color=INK)
    for r in (0.5, 0.7):
        b = np.radians(np.linspace(-42, 42, 60))
        ax.plot(r * np.sin(b), r * np.cos(b), color=SOFT, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(r * math.sin(math.radians(43)), r * math.cos(math.radians(43)), f"{r:.1f} m", fontsize=7.5, color=SOFT, va="center")
    d = np.hypot(*np.array([x["grasp_xyz_m"][:2] for x in R]).T)
    ax.set_title(f"{name}\n{d.min():.2f} to {d.max():.2f} m from the robot", fontsize=10.5, color=INK)
    ax.set_aspect("equal")
    ax.set_xlim(-0.56, 0.60)
    ax.set_ylim(-0.16, 1.14)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
fig.legend([plt.Line2D([], [], color=c, lw=3) for c in (ONE, ALL)], ["only this tool on the table", "the five tools on the table"], loc="lower center", ncol=2, frameon=False, fontsize=10.5)
fig.suptitle("Where each tool is when the robot goes to it (arrow: towards its blades or its front, as the camera sees it at the end)", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0.05, 1, 0.97))
fig.savefig(sys.argv[2], dpi=170)
print("written", sys.argv[2])
