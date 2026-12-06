#!/usr/bin/env python3
"""Evaluación del dataset de entrenamiento único (v8 + v9 + Free-Drive): tablas, ``summary.json`` y figuras.

Solo lectura. Escribe en ``--out-dir``: ``README.md`` (comandos y tablas), ``summary.json`` y las figuras (inglés académico,
backend Agg, PNG a 300 DPI y PDF):

1. composición por fuente, tipo y clase de altura;
2. distribución de ``tool_height_m`` (medida con la profundidad) por fuente y clase: la clave del objetivo «otras alturas»;
3. vista superior de las posiciones finales de la cámara, con el alcance del puente y el relajado y las celdas de v8;
4. altura final de la cámara frente a ``tool_height_m`` (consistencia de la distancia de parada);
5. perfiles de velocidad y duraciones;
6. hojas de contacto con la vista final por fuente y altura, y con la profundidad superpuesta;
7. cuadros fuera de alcance por fuente (límites del puente y relajados);
8. detección de mesa elevada (plataforma);
9. trayectorias del TCP en ``link_base`` (X–Z, Y–Z, X–Y) por fuente, con los planos de la mesa y la plataforma.

Los límites de alcance salen de YAML (``--bridge-params`` = puente; ``--relaxed-limits`` = auditoría relajada, que NO es el
del puente). Compara con ``datasets/evaluations_real_v8_xarm5/`` (v8 solo).

    python3 tools/xarm5/analyze_combined_dataset.py --dataset datasets/<dataset>.zarr --out-dir datasets/evaluations_<dataset>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
import zarr  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import combined_dataset_lib as L  # noqa: E402

C1, C2, C3, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#52514e"
SRC_COLOR = {"v8": C1, "v9": C3, "fd": C2}
SRC_LABEL = {"v8": "v8 (table, DROID)", "v9": "v9 (free, DROID)", "fd": "Free-Drive (encoders)"}
plt.rcParams.update({"axes.edgecolor": INK, "axes.labelcolor": "#0b0b0b", "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#d9d8d4", "grid.linewidth": 0.6,
                     "legend.frameon": False, "font.size": 10})


def save(fig, base: Path):
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def pct(v, qs=(5, 50, 95)):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    return [round(float(np.percentile(v, q)), 4) for q in qs] if len(v) else None


def resample(x: np.ndarray, n: int = 50) -> np.ndarray:
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(x)), x)


# --------------------------------------------------------------------------- métricas por episodio
def episode_metrics(root, key: str, lim_bridge: L.AuditLimits, lim_relaxed: L.AuditLimits, tol: float) -> dict:
    e = root[key]
    a = dict(e.attrs)
    st = np.asarray(e["state"], dtype=np.float64)
    act = np.asarray(e["action"], dtype=np.float64)
    home = np.asarray(a.get("home_xyz_m", [0, 0, 0]), dtype=np.float64)
    rate = float(a.get("sampling_rate_hz", 20.0))
    xyz = st[:, :3] + (home if a.get("relative_coordinates", True) else 0.0)
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    v = step * rate
    cam = np.asarray(e["cam_pose_base"][-1], dtype=np.float64)
    oc_b = L.out_of_reach(xyz, st[:, 3:7], lim_bridge, tol)
    oc_r = L.out_of_reach(xyz, st[:, 3:7], lim_relaxed, tol)
    t_len = len(st)
    return {
        "name": key, "source": a["source"], "kind": a["episode_kind"], "height_class": a["height_class"],
        "pose_source": a["pose_source"], "T": t_len, "duration_s": t_len / rate, "travel_m": float(step.sum()),
        "speed_mean": float(v.mean()), "speed_p95": float(np.percentile(v, 95)), "speed_max": float(v.max()),
        "done_frames": int((act[:, 8] > 0.5).sum()), "start_dev_mm": 1000 * float(np.linalg.norm(xyz[0] - home)),
        "final_cam_z": float(cam[2, 3]), "final_cam_xy": cam[:2, 3].tolist(), "final_tcp": xyz[-1].tolist(),
        "tool_height_m": a.get("tool_height_m"), "cam_to_tool_m": a.get("final_cam_to_tool_m"),
        "tool_height_plane_m": a.get("tool_height_plane_m"), "tool_height_method": a.get("tool_height_method"),
        "nominal_cm": (a.get("schedule") or {}).get("tool_height_cm"),
        "support_raised": a.get("support_raised"), "support_raise_m": a.get("support_raise_m"),
        "tool_height_above_base_m": a.get("tool_height_above_base_table_m"), "edge_m": a.get("support_raise_edge_m"),
        "z_table_start_m": a.get("z_table_start_m"),
        "z_table_start_corrected_m": (None if a.get("z_table_start_m") is None
                                      else a["z_table_start_m"] + (a.get("pose_z_correction_m") or 0.0)),
        "edge_z_base_m": a.get("support_edge_z_base_m"), "edge_z_base_corrected_m": a.get("support_edge_z_base_corrected_m"),
        "pose_z_correction_m": a.get("pose_z_correction_m"), "support_method": a.get("support_raise_method"),
        "frac_box_bridge": float(oc_b["box"].mean()), "frac_reach_bridge": float(oc_b["reach"].mean()),
        "frac_any_bridge": float(oc_b["any"].mean()), "frac_any_relaxed": float(oc_r["any"].mean()),
        "frac_elbow": float(oc_b["elbow"].mean()), "end_out_bridge": bool(oc_b["any"][-1]),
        "end_out_relaxed": bool(oc_r["any"][-1]), "audit_flags": list(a.get("audit_flags", [])),
        "depth_valid": float(a.get("depth_valid_frame_fraction", np.nan)), "speed_profile": resample(v).tolist(),
        "frames_out_bridge": int(oc_b["any"].sum()), "frames_out_relaxed": int(oc_r["any"].sum()),
        "frames_elbow": int(oc_b["elbow"].sum())}


def group_table(ms: list[dict], keyfn) -> dict:
    groups = {}
    for m in ms:
        groups.setdefault(keyfn(m), []).append(m)
    out = {}
    for k, g in sorted(groups.items()):
        fr = sum(m["T"] for m in g)
        out[k] = {
            "episodes": len(g), "frames": fr, "duration_s_p5_50_95": pct([m["duration_s"] for m in g]),
            "travel_m_p50": pct([m["travel_m"] for m in g], (50,)),
            "speed_mean_p50_m_s": pct([m["speed_mean"] for m in g], (50,)),
            "speed_p95_p50_m_s": pct([m["speed_p95"] for m in g], (50,)),
            "speed_max_m_s_p50_max": [pct([m["speed_max"] for m in g], (50,))[0], round(max(m["speed_max"] for m in g), 4)],
            "done_frames_p5_50_95": pct([m["done_frames"] for m in g]),
            "start_dev_from_home3_mm_p50_p95": pct([m["start_dev_mm"] for m in g], (50, 95)),
            "final_cam_z_m_p5_50_95": pct([m["final_cam_z"] for m in g]),
            "final_cam_to_tool_m_p5_50_95": pct([m["cam_to_tool_m"] for m in g]),
            "tool_height_m_p5_50_95": pct([m["tool_height_m"] for m in g]),
            "tool_height_measured": int(sum(m["tool_height_m"] is not None for m in g)),
            "tool_height_plane_m_p5_50_95": pct([m["tool_height_plane_m"] for m in g]),
            "tool_height_nominal_cm_median": (pct([m["nominal_cm"] for m in g], (50,)) or [None])[0],
            "tool_height_above_base_table_m_p5_50_95": pct([m["tool_height_above_base_m"] for m in g]),
            "support_raised_episodes": int(sum(bool(m["support_raised"]) for m in g)),
            "support_raise_m_median": (pct([m["support_raise_m"] for m in g], (50,)) or [None])[0],
            "tool_height_methods": {k: sum(m["tool_height_method"] == k for m in g) for k in sorted({str(m["tool_height_method"]) for m in g})},
            "frames_out_bridge_frac": sum(m["frames_out_bridge"] for m in g) / fr,
            "frames_out_relaxed_frac": sum(m["frames_out_relaxed"] for m in g) / fr,
            "frames_beyond_elbow_frac": sum(m["frames_elbow"] for m in g) / fr,
            "demos_over_50pct_out_bridge": int(sum(m["frac_any_bridge"] > 0.5 for m in g)),
            "demos_over_50pct_out_relaxed": int(sum(m["frac_any_relaxed"] > 0.5 for m in g)),
            "final_out_bridge": int(sum(m["end_out_bridge"] for m in g)),
            "final_out_relaxed": int(sum(m["end_out_relaxed"] for m in g)),
            "demos_with_audit_flags": int(sum(bool(m["audit_flags"]) for m in g)),
            "depth_valid_frames_frac_mean": float(np.nanmean([m["depth_valid"] for m in g]))}
    return out


# --------------------------------------------------------------------------- figuras
def fig_composition(ms, out):
    keys = sorted({(m["source"], m["kind"], m["height_class"]) for m in ms})
    cnt = {k: sum((m["source"], m["kind"], m["height_class"]) == k for m in ms) for k in keys}
    fig, axs = plt.subplots(1, 2, figsize=(12, max(3.5, 0.32 * len(keys) + 1.5)), gridspec_kw={"width_ratios": [2.2, 1]})
    y = np.arange(len(keys))
    axs[0].barh(y, [cnt[k] for k in keys], color=[SRC_COLOR[k[0]] for k in keys])
    axs[0].set_yticks(y, [f"{k[0]} / {k[1]} / {k[2]}" for k in keys])
    axs[0].invert_yaxis()
    for i, k in enumerate(keys):
        axs[0].text(cnt[k], i, f" {cnt[k]}", va="center")
    axs[0].set(xlabel="Episodes", title="Episodes by source / type / height class")
    srcs = sorted({m["source"] for m in ms})
    fr = [sum(m["T"] for m in ms if m["source"] == s) for s in srcs]
    axs[1].bar([SRC_LABEL[s] for s in srcs], fr, color=[SRC_COLOR[s] for s in srcs])
    for i, f in enumerate(fr):
        axs[1].text(i, f, f"{f}", ha="center", va="bottom")
    axs[1].set(ylabel="Frames (20 Hz)", title="Frames by source")
    axs[1].tick_params(axis="x", labelrotation=15)
    fig.suptitle(f"{out.name}: composition ({len(ms)} episodes, {sum(m['T'] for m in ms)} frames)")
    save(fig, out / "fig1_composition")


def fig_tool_height(ms, out, name):
    keys = sorted({(m["source"], m["kind"], m["height_class"]) for m in ms})
    fig, axs = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    rng = np.random.default_rng(0)
    for ax, field, ttl in ((axs[0], "tool_height_m", "Above the VISIBLE table (differential)"),
                           (axs[1], "tool_height_above_base_m", "Above the base table (visible + platform)")):
        for i, k in enumerate(keys):
            sel = [m for m in ms if (m["source"], m["kind"], m["height_class"]) == k and m[field] is not None]
            v = np.array([m[field] for m in sel]) * 100
            if len(v):
                raised = np.array([bool(m["support_raised"]) for m in sel])
                x = i + rng.uniform(-0.18, 0.18, len(v))
                ax.scatter(x[~raised], v[~raised], s=9, color=SRC_COLOR[k[0]], alpha=0.6)
                ax.scatter(x[raised], v[raised], s=14, color=SRC_COLOR[k[0]], marker="^", edgecolor="k", linewidth=0.4)
                ax.hlines(np.median(v), i - 0.3, i + 0.3, color="k", lw=1.5)
        ax.set_xticks(range(len(keys)), [f"{k[0]}/{k[1]}/{k[2]}" for k in keys], rotation=60, ha="right", fontsize=7)
        ax.set(ylabel="Tool height (cm, from depth)", title=ttl + " (triangles: raised table)")
        ax.grid(axis="y")
    bins = np.linspace(0, max(50, 100 * max([m["tool_height_above_base_m"] or 0 for m in ms]) + 2), 40)
    for s_ in sorted({m["source"] for m in ms}):
        for field, ls, lab in (("tool_height_m", "-", "visible"), ("tool_height_above_base_m", "--", "above base")):
            v = np.array([m[field] for m in ms if m["source"] == s_ and m[field] is not None]) * 100
            if len(v):
                axs[2].hist(v, bins=bins, histtype="step", ls=ls, lw=1.8, color=SRC_COLOR[s_], label=f"{SRC_LABEL[s_]}, {lab} (n={len(v)})")
    axs[2].set(xlabel="Tool height (cm)", ylabel="Episodes", title="Per source")
    axs[2].legend(fontsize=7)
    n_none = sum(m["tool_height_m"] is None for m in ms)
    fig.suptitle(f"{name}: tool height measured with depth ({n_none} episodes without measurement)")
    save(fig, out / "fig2_tool_height")


def fig_support(ms, out, name):
    """Mesa elevada: borde amarillo de la base respecto del plano y su z en la base (antes y después de corregir)."""
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    allv = [m["edge_m"] for m in ms if m["edge_m"] is not None]
    bins = np.linspace(min(allv + [-0.2]) - 0.01, max(allv + [0.0]) + 0.01, 50)
    for s_ in sorted({m["source"] for m in ms}):
        for raised, hatch in ((False, None), (True, "//")):
            v = [m["edge_m"] * 100 for m in ms if m["source"] == s_ and bool(m["support_raised"]) == raised and m["edge_m"] is not None]
            if v:
                axs[0].hist(v, bins=bins * 100, alpha=0.6, color=SRC_COLOR[s_], hatch=hatch,
                            label=f"{SRC_LABEL[s_]} {'raised' if raised else 'not raised'} (n={len(v)})")
    axs[0].set(xlabel="Yellow panel top edge relative to the visible table plane (cm)", ylabel="Episodes",
               title="Detector input (pose-free)")
    axs[0].legend(fontsize=6)
    axs[0].grid()
    groups = sorted({(m["source"], bool(m["support_raised"])) for m in ms})
    for i, (s_, r_) in enumerate(groups):
        for field, off, col in (("edge_z_base_m", -0.2, GRAY), ("edge_z_base_corrected_m", 0.2, SRC_COLOR[s_])):
            v = np.array([m[field] for m in ms if m["source"] == s_ and bool(m["support_raised"]) == r_ and m[field] is not None]) * 100
            if len(v):
                axs[1].boxplot(v, positions=[i + off], widths=0.3, patch_artist=True, boxprops=dict(facecolor=col, alpha=0.6),
                               medianprops=dict(color="k"), showfliers=False)
    axs[1].set_xticks(range(len(groups)), [f"{g[0]}\n{'raised' if g[1] else 'not raised'}" for g in groups], fontsize=8)
    axs[1].set(ylabel="Yellow panel top edge z in link_base (cm)", title="Before (grey) and after the z correction")
    axs[1].grid(axis="y")
    for s_ in sorted({m["source"] for m in ms}):
        v = [m for m in ms if m["source"] == s_ and m["support_raised"] is not None]
        axs[2].bar(SRC_LABEL[s_], sum(bool(m["support_raised"]) for m in v), color=SRC_COLOR[s_], alpha=0.5, label="raised")
        axs[2].bar(SRC_LABEL[s_], len(v), color="none", edgecolor=SRC_COLOR[s_])
    axs[2].set(ylabel="Episodes", title="Raised (filled) of all (outline)")
    axs[2].tick_params(axis="x", labelrotation=12)
    fig.suptitle(f"{name}: raised-table (platform) detection and z correction")
    save(fig, out / "fig8_support_raise")


def fig_top_view(ms, out, name, lim_b, lim_r, cells):
    fig, ax = plt.subplots(figsize=(8.5, 8))
    for s in sorted({m["source"] for m in ms}):
        p = np.array([m["final_cam_xy"] for m in ms if m["source"] == s])
        ax.scatter(p[:, 0], p[:, 1], s=14, color=SRC_COLOR[s], alpha=0.7, label=f"{SRC_LABEL[s]} (n={len(p)})")
    for lim, c, ls in ((lim_b, "k", "--"), (lim_r, GRAY, ":")):
        ax.add_patch(Circle((0, 0), lim.max_radius_xy, fill=False, ec=c, ls=ls, lw=1.2,
                            label=f"{lim.name}: radius {lim.max_radius_xy:.2f} m"))
        ax.add_patch(Rectangle((lim.x[0], lim.y[0]), lim.x[1] - lim.x[0], lim.y[1] - lim.y[0], fill=False, ec=c, ls=ls,
                               lw=1.0))
    if cells:
        xe, ye = cells["x_edges_m"], cells["y_edges_m"]
        for x in xe:
            ax.plot([x, x], [ye[0], ye[-1]], color=C1, lw=0.6, alpha=0.5)
        for y in ye:
            ax.plot([xe[0], xe[-1]], [y, y], color=C1, lw=0.6, alpha=0.5)
        ax.plot([], [], color=C1, lw=0.6, label="v8 table cells")
    ax.plot(0, 0, "k^", ms=9, label="robot base")
    ax.set(xlim=(-0.05, 0.95), ylim=(-0.65, 0.65), aspect="equal", xlabel="x in link_base (m)", ylabel="y in link_base (m)",
           title=f"{name}: final camera position (top view)")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid()
    save(fig, out / "fig3_final_positions_top_view")


def fig_height_consistency(ms, out, name):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for s in sorted({m["source"] for m in ms}):
        sel = [m for m in ms if m["source"] == s and m["tool_height_m"] is not None]
        th = np.array([m["tool_height_m"] for m in sel]) * 100
        axs[0].scatter(th, [m["final_cam_z"] * 100 for m in sel], s=12, color=SRC_COLOR[s], alpha=0.7, label=SRC_LABEL[s])
        d = [m["cam_to_tool_m"] * 100 for m in sel if m["cam_to_tool_m"] is not None]
        axs[1].hist(d, bins=30, alpha=0.6, color=SRC_COLOR[s], label=f"{SRC_LABEL[s]} (median {np.median(d):.0f} cm)")
    axs[0].set(xlabel="Tool height above the table (cm, depth, differential)", ylabel="Final camera height in link_base (cm)",
               title="Final camera height vs tool height")
    axs[0].grid()
    axs[0].legend(fontsize=8)
    axs[1].set(xlabel="Final camera-to-tool distance (cm, along the optical axis)", ylabel="Episodes",
               title="Stopping distance")
    axs[1].legend(fontsize=8)
    fig.suptitle(f"{name}: consistency of the stopping distance")
    save(fig, out / "fig4_height_consistency")


def fig_speed_duration(ms, out, name):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    t = np.linspace(0, 100, 50)
    for s in sorted({m["source"] for m in ms}):
        P = np.array([m["speed_profile"] for m in ms if m["source"] == s])
        axs[0].plot(t, np.median(P, 0), color=SRC_COLOR[s], label=f"{SRC_LABEL[s]} (n={len(P)})")
        axs[0].fill_between(t, np.percentile(P, 25, 0), np.percentile(P, 75, 0), color=SRC_COLOR[s], alpha=0.2)
        axs[1].hist([m["duration_s"] for m in ms if m["source"] == s], bins=25, alpha=0.6, color=SRC_COLOR[s],
                    label=SRC_LABEL[s])
    axs[0].set(xlabel="Normalised episode time (%)", ylabel="TCP speed (m/s)", title="Speed profile (median and IQR)")
    axs[0].legend(fontsize=8)
    axs[0].grid()
    axs[1].set(xlabel="Episode duration (s)", ylabel="Episodes", title="Duration")
    axs[1].legend(fontsize=8)
    fig.suptitle(f"{name}: speed profiles and durations")
    save(fig, out / "fig5_speed_duration")


def pick_samples(ms, per_group: int):
    """Muestra determinista: ``per_group`` episodios espaciados por (fuente, clase de altura)."""
    groups = {}
    for m in ms:
        groups.setdefault((m["source"], m["height_class"]), []).append(m)
    sel = []
    for k, g in sorted(groups.items()):
        g = sorted(g, key=lambda m: (m["tool_height_m"] is None, m["tool_height_m"] or 0))
        idx = np.unique(np.linspace(0, len(g) - 1, min(per_group, len(g))).round().astype(int))
        sel += [(k, g[i]) for i in idx]
    return sel


def fig_contact(root, ms, out, name, per_group=3, overlay=False, max_n=60):
    sel = pick_samples(ms, per_group)[:max_n]
    cols = 8
    rows = int(np.ceil(len(sel) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.5 * rows))
    axs = np.atleast_2d(axs)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (k, m) in zip(axs.ravel(), sel):
        e = root[m["name"]]
        t = int(e["image"].shape[0]) - 1
        ax.imshow(np.asarray(e["image"][t]))
        if overlay:
            d = np.asarray(e["depth"][t]).astype(float)
            dm = np.ma.masked_where(d <= 0, d / 1000.0)
            ax.imshow(dm, cmap="turbo", alpha=0.5, vmin=0.1, vmax=1.0)
        th = m["tool_height_m"]
        ax.set_title(f"{m['name']} {k[0]}/{k[1]}\n{'-' if th is None else f'{100 * th:.0f}'} cm", fontsize=6)
    fig.suptitle(f"{name}: final view of a sample per source and height class" + (" with depth overlay (turbo, m)" if overlay else ""))
    save(fig, out / ("fig6b_final_views_depth_overlay" if overlay else "fig6a_final_views_contact_sheet"))


def fig_reach(ms, out, name, lim_b, lim_r):
    srcs = sorted({m["source"] for m in ms})
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(srcs))
    w = 0.38
    for j, (key, lim, c) in enumerate((("frames_out_bridge", lim_b, "k"), ("frames_out_relaxed", lim_r, GRAY))):
        f = [100 * sum(m[key] for m in ms if m["source"] == s) / sum(m["T"] for m in ms if m["source"] == s) for s in srcs]
        axs[0].bar(x + (j - 0.5) * w, f, w, color=c, label=f"{lim.name} (reach {lim.max_reach:.4f} m)")
        for xi, fi in zip(x, f):
            axs[0].text(xi + (j - 0.5) * w, fi, f"{fi:.1f}", ha="center", va="bottom", fontsize=8)
    axs[0].set_xticks(x, [SRC_LABEL[s] for s in srcs], fontsize=8)
    axs[0].set(ylabel="Frames beyond limits (%)", title="Frames outside the box or beyond the reach")
    axs[0].legend(fontsize=8)
    for j, (key, lim, c) in enumerate((("frac_any_bridge", lim_b, "k"), ("frac_any_relaxed", lim_r, GRAY))):
        n = [sum(m[key] > 0.5 for m in ms if m["source"] == s) for s in srcs]
        axs[1].bar(x + (j - 0.5) * w, n, w, color=c, label=lim.name)
        for xi, ni in zip(x, n):
            axs[1].text(xi + (j - 0.5) * w, ni, str(ni), ha="center", va="bottom", fontsize=8)
    axs[1].set_xticks(x, [SRC_LABEL[s] for s in srcs], fontsize=8)
    axs[1].set(ylabel="Episodes", title="Episodes with more than 50 % of the frames outside")
    axs[1].legend(fontsize=8)
    fig.suptitle(f"{name}: reach of the demonstrations (TCP) against the bridge limits and the relaxed audit limits")
    save(fig, out / "fig7_reach_by_source")


def table_planes(ms) -> dict:
    """Planos de la mesa en ``link_base`` (m).

    ``z_table_start_m`` es el plano de la mesa VISIBLE medido por episodio (método diferencial) ANTES de corregir la z de
    los v9 elevados (``apply_support_correction`` sube +dz ``state``, ``action`` y ``cam_pose_base`` pero no actualiza ese
    atributo). Por eso se usa ``z_table_start_corrected_m`` = ``z_table_start_m + pose_z_correction_m``, que queda en el
    mismo marco que las trayectorias. Mesa base = mediana sobre los episodios NO elevados; la elevación sale de
    ``support_raise_m`` (mediana sobre los elevados), no del código; la mediana medida (corregida) en los elevados queda
    como control, también por fuente (Free-Drive usa encoders, ``pose_z_correction_m`` = 0: control independiente)."""
    zt = lambda sel: [m["z_table_start_corrected_m"] for m in sel if m["z_table_start_corrected_m"] is not None]  # noqa: E731
    flat = [m for m in ms if not m["support_raised"]]
    up = [m for m in ms if m["support_raised"]]
    zb = float(np.median(zt(flat))) if zt(flat) else None
    rs = [m["support_raise_m"] for m in up if m["support_raise_m"] is not None]
    raise_m = float(np.median(rs)) if rs else None
    srcs = sorted({m["source"] for m in up})
    return {"base_table_z_m": zb, "platform_raise_m": raise_m,
            "platform_z_m": None if zb is None or raise_m is None else zb + raise_m,
            "platform_measured_z_m": float(np.median(zt(up))) if zt(up) else None,
            "platform_measured_z_by_source_m": {k: float(np.median(zt([m for m in up if m["source"] == k])))
                                                for k in srcs if zt([m for m in up if m["source"] == k])},
            "n_base": len(zt(flat)), "n_raised": len(zt(up)),
            "n_raised_by_source": {k: len(zt([m for m in up if m["source"] == k])) for k in srcs}}


def fig_trajectories(root, ms, out, name, planes):
    """TCP en ``link_base`` (``state[:, :3]`` + ``home_xyz_m`` cuando el dataset es relativo, como en las métricas).

    Tres paneles: costado X-Z, costado Y-Z y vista superior X-Y. Una ``LineCollection`` por fuente (v8, v9 y Free-Drive
    encima), el último cuadro como marcador y los planos de la mesa base y de la plataforma como líneas en X-Z e Y-Z.
    """
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.2))
    views = ((0, 2, "x in link_base (m)", "z in link_base (m)", "(a) Side view X-Z"),
             (1, 2, "y in link_base (m)", "z in link_base (m)", "(b) Side view Y-Z"),
             (0, 1, "x in link_base (m)", "y in link_base (m)", "(c) Top view X-Y"))
    trajs = {}
    for m in ms:
        e = root[m["name"]]
        home = np.asarray(dict(e.attrs).get("home_xyz_m", [0, 0, 0]), dtype=np.float64)
        rel = dict(e.attrs).get("relative_coordinates", True)
        trajs.setdefault(m["source"], []).append(np.asarray(e["state"][:, :3], dtype=np.float64) + (home if rel else 0.0))
    srcs = [s for s in ("v8", "v9", "fd") if s in trajs] + sorted(set(trajs) - {"v8", "v9", "fd"})
    for ax, (i, j, xl, yl, ttl) in zip(axs, views):
        for s in srcs:
            col = SRC_COLOR.get(s, GRAY)
            ax.add_collection(LineCollection([t[:, [i, j]] for t in trajs[s]], colors=col, linewidths=0.6, alpha=0.25))
        for s in srcs:
            col = SRC_COLOR.get(s, GRAY)
            end = np.array([t[-1] for t in trajs[s]])
            ax.scatter(end[:, i], end[:, j], s=16, color=col, edgecolor="k", linewidth=0.5, zorder=4)
        ax.set(xlabel=xl, ylabel=yl, title=ttl)
        ax.grid()
        ax.autoscale_view()
    plane_defs = ((planes["base_table_z_m"], INK, "--", "base table"), (planes["platform_z_m"], "#b3261e", "-.", "platform"))
    for ax in axs[:2]:
        for z, c, ls, lab in plane_defs:
            if z is not None:
                ax.axhline(z, color=c, ls=ls, lw=1.2)
    zs = [z for z, *_ in plane_defs if z is not None]
    zlo = min([t[:, 2].min() for v in trajs.values() for t in v] + zs) - 0.02
    zhi = max(t[:, 2].max() for v in trajs.values() for t in v) + 0.02
    for ax in axs[:2]:
        ax.set_ylim(zlo, zhi)
    for ax in axs:
        ax.set_aspect("equal", adjustable="datalim")
    for z, c, ls, lab in plane_defs:
        if z is not None:
            axs[0].plot([], [], color=c, ls=ls, label=f"{lab} z = {z:.3f} m")
    mz = planes["platform_measured_z_by_source_m"]
    if mz:
        axs[0].plot([], [], color="none", label="platform measured (corrected): " + ", ".join(f"{k} {v:.3f} m" for k, v in mz.items()))
    for s in srcs:
        axs[0].plot([], [], color=SRC_COLOR.get(s, GRAY), lw=1.5, marker="o", mec="k", ms=5,
                    label=f"{SRC_LABEL.get(s, s)}, n={len(trajs[s])} (marker: last frame)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(f"{name}: TCP trajectories in the link_base frame ({len(ms)} episodes)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out / "fig9_tcp_trajectories_base_frame")


# --------------------------------------------------------------------------- README
def md_table(rows: list[list], header: list[str]) -> str:
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    return s + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, list):
        return " / ".join("-" if x is None else f"{x:.{nd}g}" for x in v)
    return f"{v:.{nd}g}" if isinstance(v, float) else str(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dataset-name", default="", help="nombre mostrado en títulos y comandos (defecto: el del dataset)")
    ap.add_argument("--geom", default="", help="lote geométrico (solo se cita en el README)")
    ap.add_argument("--bridge-params", default=str(L.DEFAULT_BRIDGE))
    ap.add_argument("--relaxed-limits", default=str(L.DEFAULT_RELAXED))
    ap.add_argument("--cells", default=str(REPO / "visuomotor_bringup/config/realsense/v8_cells.yaml"))
    ap.add_argument("--v8-reference-dir", default=str(REPO / "datasets/evaluations_real_v8_xarm5"))
    ap.add_argument("--tolerance-m", type=float, default=0.03, help="recortes de la caja menores que esto no cuentan (= conversor)")
    ap.add_argument("--sample-per-group", type=int, default=3)
    ap.add_argument("--limit-episodes", type=int, default=0, help="solo los primeros N (pruebas)")
    a = ap.parse_args(argv)
    t0 = time.time()
    root = zarr.open_group(a.dataset, mode="r")
    name = a.dataset_name or Path(a.dataset).stem
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lim_b = L.load_limits(a.bridge_params, "bridge")
    lim_r = L.load_limits(a.relaxed_limits, "relaxed")
    cells = {}
    if Path(a.cells).is_file():
        cells = yaml.safe_load(Path(a.cells).read_text()).get("v8_cells", {})
    keys = sorted((k for k in root.group_keys() if k.startswith("episode_")), key=L._nat_key)
    if a.limit_episodes > 0:
        keys = keys[:a.limit_episodes]
    ms = [episode_metrics(root, k, lim_b, lim_r, a.tolerance_m) for k in keys]
    by_src = group_table(ms, lambda m: m["source"])
    by_grp = group_table(ms, lambda m: f"{m['source']} / {m['kind']} / {m['height_class']}")
    allm = group_table(ms, lambda m: "all")["all"]
    cdata = dict(root.attrs).get("combined_dataset", {})

    out_fig = out
    fig_composition(ms, out_fig)
    fig_tool_height(ms, out_fig, name)
    fig_top_view(ms, out_fig, name, lim_b, lim_r, cells)
    fig_height_consistency(ms, out_fig, name)
    fig_speed_duration(ms, out_fig, name)
    fig_contact(root, ms, out_fig, name, a.sample_per_group, overlay=False)
    fig_contact(root, ms, out_fig, name, a.sample_per_group, overlay=True)
    fig_reach(ms, out_fig, name, lim_b, lim_r)
    fig_support(ms, out_fig, name)
    planes = table_planes(ms)
    fig_trajectories(root, ms, out_fig, name, planes)

    # comparación con v8 solo (cifras de referencia ya publicadas)
    ref = {}
    rd = Path(a.v8_reference_dir)
    try:
        qs = json.loads((rd / "quality_summary.json").read_text())
        ws = json.loads((rd / "workspace_summary.json").read_text())["demos"]
        ref = {"episodes": qs["demonstrations_in_training"], "frames": qs["frames_in_training"],
               "duration_s_median": qs["duration_s_median"], "speed_median_droid_filtered_m_s": qs["speed_median_m_s"]["droid_filtered"],
               "frames_outside_bridge_box_frac": ws["frames_outside_bridge_box_fraction"],
               "frames_beyond_bridge_reach_frac": ws["frames_beyond_bridge_reach_fraction"],
               "frames_beyond_straight_elbow_frac": ws["frames_beyond_straight_elbow_fraction"],
               "endpoint_z_median_m": ws["endpoint_z_median_m"]}
    except (OSError, KeyError, ValueError):
        pass
    v8 = by_src.get("v8")
    v8m = [m for m in ms if m["source"] == "v8"]
    cmp_rows = []
    if ref and v8:
        cmp_rows = [
            ["Episodes", ref["episodes"], v8["episodes"]], ["Frames", ref["frames"], v8["frames"]],
            ["Duration median (s)", ref["duration_s_median"], v8["duration_s_p5_50_95"][1]],
            ["Frames outside the bridge box (> %.0f cm)" % (100 * a.tolerance_m), f"{100 * ref['frames_outside_bridge_box_frac']:.2f} %",
             f"{100 * sum(m['frac_box_bridge'] * m['T'] for m in v8m) / v8['frames']:.2f} %"],
            ["Frames beyond the bridge reach (97 %)", f"{100 * ref['frames_beyond_bridge_reach_frac']:.2f} %",
             f"{100 * sum(m['frac_reach_bridge'] * m['T'] for m in v8m) / v8['frames']:.2f} %"],
            ["Frames beyond the straight elbow", f"{100 * ref['frames_beyond_straight_elbow_frac']:.2f} %",
             f"{100 * v8['frames_beyond_elbow_frac']:.2f} %"]]
    summary = {"dataset": a.dataset, "name": name, "episodes": len(ms), "frames": int(sum(m["T"] for m in ms)),
               "limits": {"bridge": lim_b.as_dict(), "relaxed": lim_r.as_dict(), "tolerance_m": a.tolerance_m},
               "planes": planes, "all": allm, "by_source": by_src, "by_source_kind_height_class": by_grp, "v8_reference": ref,
               "combined_dataset_attrs": {k: cdata.get(k) for k in ("composition", "sizes", "val_split", "check", "support_raise")},
               "episodes_table": [{k: v for k, v in m.items() if k not in ("speed_profile",)} for m in ms],
               "seconds": time.time() - t0}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))

    # README
    hdr = ["Group", "Episodes", "Frames", "Duration s p5/50/95", "Path m (p50)", "Speed mean / p95 m/s (p50)", "Speed max m/s (p50 / max)",
           "Done frames p5/50/95", "Start dev. from HOME3 mm (p50 / p95)"]
    rows1 = [[k, v["episodes"], v["frames"], fmt(v["duration_s_p5_50_95"]), fmt(v["travel_m_p50"]),
              f"{fmt(v['speed_mean_p50_m_s'])} / {fmt(v['speed_p95_p50_m_s'])}", fmt(v["speed_max_m_s_p50_max"]),
              fmt(v["done_frames_p5_50_95"]), fmt(v["start_dev_from_home3_mm_p50_p95"], 3)]
             for k, v in list(by_src.items()) + list(by_grp.items())]
    hdr2 = ["Group", "Final cam height m p5/50/95", "Cam-to-tool m p5/50/95", "Tool height m p5/50/95 (differential; measured)", "Nominal cm / plane-method m p5/50/95 (secondary)",
            "Out of reach, bridge / relaxed (% frames)", "Beyond straight elbow (%)", "Demos > 50 % out (bridge / relaxed)",
            "Final out (bridge / relaxed)", "Audit flags", "Depth coverage"]
    rows2 = [[k, fmt(v["final_cam_z_m_p5_50_95"]), fmt(v["final_cam_to_tool_m_p5_50_95"]),
              f"{fmt(v['tool_height_m_p5_50_95'])} ({v['tool_height_measured']}/{v['episodes']}) {v['tool_height_methods']}",
              f"{fmt(v['tool_height_nominal_cm_median'])} / {fmt(v['tool_height_plane_m_p5_50_95'])}",
              f"{100 * v['frames_out_bridge_frac']:.1f} / {100 * v['frames_out_relaxed_frac']:.1f}",
              f"{100 * v['frames_beyond_elbow_frac']:.1f}", f"{v['demos_over_50pct_out_bridge']} / {v['demos_over_50pct_out_relaxed']}",
              f"{v['final_out_bridge']} / {v['final_out_relaxed']}", v["demos_with_audit_flags"],
              f"{100 * v['depth_valid_frames_frac_mean']:.1f} %"]
             for k, v in list(by_src.items()) + list(by_grp.items())]
    sup = (cdata.get("support_raise") or {})
    sup_rows = [[k, v["episodes"], v["support_raised_episodes"], v["tool_height_methods"] if False else "",
                 fmt(v["support_raise_m_median"]), fmt(v["tool_height_m_p5_50_95"]),
                 fmt(v["tool_height_above_base_table_m_p5_50_95"])] for k, v in by_src.items()]
    for r_, (k, v) in zip(sup_rows, by_src.items()):
        r_[3] = str((sup.get(k) or {}).get("methods", ""))
    sup_text = ""
    for lab, v in sorted(sup.items()):
        if not isinstance(v, dict) or "blocks" not in v:
            continue
        sup_text += f"\n**{lab}**: {v['raised']} raised of {v['episodes']} (undecided {v['undecided']}); yellow detector vs encoders: {v.get('yellow_detector_vs_encoders', '-')}\n"
        for b in v["blocks"]:
            sup_text += f"- {b['first']} .. {b['last']} ({b['n']} episodes; source episodes {b['first_source_episode']} .. {b['last_source_episode']}; raw {b['first_raw_episode']} .. {b['last_raw_episode']}; bag {b['first_bag']} .. {b['last_bag']}; {b['first_time_utc']} .. {b['last_time_utc']})\n"
    if sup.get("edge_z_base_by_group_before_after"):
        sup_text += "\nYellow panel top edge z in `link_base` (median, m), before / after the z correction (sources corrected: " \
                    f"{sup.get('corrected_sources')}, delta z {sup.get('delta_z_m')} m):\n\n" + md_table(
            [[k, v['n'], f"{v['edge_z_base_before_m_median']:.4f}", f"{v['edge_z_base_after_m_median']:.4f}"]
             for k, v in sup["edge_z_base_by_group_before_after"].items()], ['Group', 'n', 'before', 'after'])
    (out / "support_raise_report.md").write_text("# Raised-table episodes (platform ~10 cm)\n\n" + (sup_text or "No data.\n"))
    ds_ref = f"datasets/{name}.zarr"
    md = f"""# Evaluation of the combined training dataset `{name}`

Generated by `tools/xarm5/analyze_combined_dataset.py` (read-only). {len(ms)} episodes, {summary['frames']} frames. Figures
(PNG at 300 DPI and PDF) are local; this `.md` and `summary.json` are versioned.

## Regenerate

```bash
docker exec -u 1000 -w /ros visuomotor_ros2 python3 tools/xarm5/analyze_combined_dataset.py --dataset {ds_ref} \\
    --dataset-name {name} --out-dir datasets/evaluations_{name.removeprefix('demonstrations_')}{f' --geom datasets/{name}_geom.zarr' if a.geom else ''}
```

Command of this run: `{' '.join(sys.argv)}`

Reach limits (TCP position and arm-plane pitch, as the bridge computes them; box clamp tolerance {a.tolerance_m} m):

{md_table([[lim.name, lim.x, lim.y, lim.z, lim.max_radius_xy, lim.max_reach, lim.straight_elbow] for lim in (lim_b, lim_r)],
          ['Limits', 'x (m)', 'y (m)', 'z (m)', 'max radius XY (m)', 'max shoulder-wrist reach (m)', 'straight elbow (m)'])}
`bridge` = `xarm5_real_params.yaml`; `relaxed` = `visuomotor_bringup/config/xarm5/xarm5_dataset_audit_relaxed.yaml` (audit only, never used by the bridge).

## Motion statistics

{md_table(rows1, hdr)}
## Geometry, reach and depth

{md_table(rows2, hdr2)}
## Raised table (platform of ~10 cm) by source

{md_table(sup_rows, ['Source', 'Episodes', 'Raised', 'Method counts', 'Raise (m)', 'Tool height visible p5/50/95 (m)', 'Tool height above base table p5/50/95 (m)'])}
{sup_text}

## Comparison with v8 alone (`datasets/evaluations_real_v8_xarm5/`)

{md_table([[r[0], r[1], r[2]] for r in cmp_rows], ['Metric', 'Published v8 reference', 'v8 rows of this dataset (recomputed)']) if cmp_rows else 'Reference not found.'}
The recomputed v8 figures must reproduce the published ones (same TCP positions and the same limits); a difference would be a bug in the audit.

## Figures

1. `fig1_composition`: episodes by source / type / height class and frames by source.
2. `fig2_tool_height`: tool height above the table measured with the depth, differential method in `link_base` (z of the tool minus z of the table plane seen in the first frames); the plane-relative RANSAC value is kept as `tool_height_plane_m`.
3. `fig3_final_positions_top_view`: final camera positions with the bridge and relaxed radii and boxes and the v8 cells.
4. `fig4_height_consistency`: final camera height vs tool height; camera-to-tool stopping distance.
5. `fig5_speed_duration`: normalised speed profiles and durations.
6. `fig6a_final_views_contact_sheet`, `fig6b_final_views_depth_overlay`: final view of a sample per source and height class.
7. `fig7_reach_by_source`: frames beyond the limits and demonstrations with more than half of the frames outside.
8. `fig8_support_raise`: raised-table detection (yellow panel edge) and the yellow-edge z in `link_base` before and after the correction; episode blocks in `support_raise_report.md`.
9. `fig9_tcp_trajectories_base_frame`: TCP trajectories in `link_base` (`state[0:3]` plus `home_xyz_m`; X-Z, Y-Z and X-Y), one colour per source, last frame marked; base-table plane z = {fmt(planes['base_table_z_m'], 4)} m (median of `z_table_start_m` + `pose_z_correction_m`, non-raised episodes) and platform z = {fmt(planes['platform_z_m'], 4)} m (table + `support_raise_m` median {fmt(planes['platform_raise_m'], 3)} m; measured (corrected) median in raised episodes {fmt(planes['platform_measured_z_m'], 4)} m, by source {planes['platform_measured_z_by_source_m']}; Free-Drive, from encoders, is the independent control).
"""
    (out / "README.md").write_text(md)
    print(f"OK: {out} ({len(ms)} episodios, {time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
