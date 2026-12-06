#!/usr/bin/env python3
"""Análisis a fondo del modelo elegido y figuras para divulgar (en inglés; PNG a 300 DPI + PDF).

Complementa a ``report_real_model.py`` (informe del modelo) con las figuras que un artículo necesita, en la línea de
las de ``bio/`` (UMI, DP3, Diffusion Policy):

  fig1_checkpoint_selection    pérdida de entrenamiento y de validación (memoriza), FDE de validación frente a las
                               líneas base y decisiones (F1 del done, dirección desde el reposo) por época.
  fig2_event_aligned_errors    error a 0,75 s por ventana, alineado al arranque y a la llegada de cada demo: dónde gana
                               la política y dónde gana la extrapolación cinemática.
  fig3_vision_and_termination  dirección desde el reposo con IC (política, imágenes de otra demo, modelo de referencia,
                               dirección media) y señal de término de la ruta de la Jetson alineada a la llegada.
  fig4_deployed_path_outcomes  ruta de la Jetson: trayectorias en la vista superior con las celdas, la caja y el
                               alcance del puente; auto-stop y error de orientación final por categoría.

Ventanas: todas las de los episodios de validación, con los pasos DDIM de la Jetson. IC del 95 %: bootstrap por
episodio (las ventanas de una demo no son independientes). Solo lectura sobre checkpoints y datasets.
``results.json`` guarda las cifras de las figuras; ``--replot`` rehace las figuras desde la caché, sin GPU.

El modelo de referencia (p. ej. el desplegado) se compara solo en decisiones (dirección desde el reposo, término):
si se entrenó con otra extrínseca cámara-TCP, sus errores de posición no son comparables con las etiquetas nuevas.

Uso (contenedor, GPU; ~3 min con dos modelos):
    python3 tools/xarm5/analyze_policy_results.py --run-dir visuomotor_core/outputs/<run> --epoch 125 \\
        --diagnostics <run>/baseline_diagnostics_e50 <run>/baseline_diagnostics_e100-400 \\
        --replay <run>/replay_e125 --replay-seeds <run>/replay_e125_s1 <run>/replay_e125_s2 \\
        --reference-checkpoint deploy/jetson/model_v7 --reference-replay <run>/replay_v7_on_v8val \\
        --reference-label "Deployed v7 model" --out-dir experiments/v8_policy_results
Las carpetas de reproducción salen de ``replay_policy_offline.py --save-traces``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml
import zarr

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "visuomotor_core"))
sys.path.insert(0, str(REPO / "tools"))

from diagnose_policy_baselines import onset_mean_direction  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# Paleta categórica validada (skill dataviz), con el mismo significado en todas las figuras: azul = modelo elegido,
# naranja = el mismo con imágenes de otra demo, verde = modelo de referencia. Neutros para las líneas base:
# gris = quedarse quieto / dirección media, tinta = velocidad constante / etiqueta de la demo.
C1, C2, C3, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#52514e"
plt.rcParams.update({"axes.edgecolor": INK, "axes.labelcolor": "#0b0b0b", "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "grid.color": "#d9d8d4",
                     "grid.linewidth": 0.6, "legend.frameon": False, "font.size": 10})
FS = 20.0
CV_LS = (0, (6, 3))
CATS = ["Within reach\n0° / ±45°", "Within reach\n±90°", "Within reach\n180°", "Beyond reach\n(audit flag)"]
OUTCOME_STYLE = {"stopped": ("o", "Stopped on time (≥ −1 s)"), "premature": ("D", "Stopped > 1 s early"),
                 "no stop": ("X", "Never stopped")}


# ---------------------------------------------------------------------------------------------------------------- util
def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def node_params(path, key):
    """``ros__parameters`` del primer nodo del YAML que tiene ``key``."""
    for node in (yaml.safe_load(open(path)) or {}).values():
        par = node.get("ros__parameters", {}) if isinstance(node, dict) else {}
        if key in par:
            return par
    return {}


def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def cosine(a, b):
    return np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def boot_ci(per, rng, n_boot):
    if len(per) == 0:
        return float("nan"), float("nan")
    bs = per[rng.integers(0, len(per), size=(n_boot, len(per)))].mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_prop(hits, eps, rng, n_boot):
    """Proporción agrupada de ventanas, con IC remuestreando episodios."""
    ue = np.unique(eps)
    h = np.array([hits[eps == e].sum() for e in ue], float)
    n = np.array([(eps == e).sum() for e in ue], float)
    idx = rng.integers(0, len(ue), size=(n_boot, len(ue)))
    bs = h[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return {"value": float(h.sum() / max(n.sum(), 1)), "ci95": [float(np.percentile(bs, 2.5)),
                                                                 float(np.percentile(bs, 97.5))],
            "n_windows": int(n.sum()), "n_episodes": int(len(ue))}


def boot_f1(pred, gt, eps, rng, n_boot):
    ue = np.unique(eps)
    tp = np.array([(pred & gt)[eps == e].sum() for e in ue], float)
    fp = np.array([(pred & ~gt)[eps == e].sum() for e in ue], float)
    fn = np.array([(~pred & gt)[eps == e].sum() for e in ue], float)
    idx = rng.integers(0, len(ue), size=(n_boot, len(ue)))

    def f1(a, b, c):
        return 2 * a / np.maximum(2 * a + b + c, 1)
    bs = f1(tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1))
    return {"value": float(f1(tp.sum(), fp.sum(), fn.sum())),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def aligned(values, rel, eps, edges, rng, n_boot, min_eps=5):
    """Media por bin de tiempo relativo (media de las medias por episodio) con IC bootstrap por episodio."""
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (rel >= a) & (rel < b)
        if not m.any():
            continue
        ue = np.unique(eps[m])
        if len(ue) < min_eps:
            continue
        per = np.array([values[m & (eps == e)].mean() for e in ue])
        lo, hi = boot_ci(per, rng, n_boot)
        rows.append(((a + b) / 2, float(per.mean()), lo, hi, len(ue)))
    return np.array(rows) if rows else np.zeros((0, 5))


def plot_band(ax, prof, color, ls, lw, label):
    if len(prof) == 0:
        return
    ax.plot(prof[:, 0], prof[:, 1], color=color, ls=ls, lw=lw, label=label)
    ax.fill_between(prof[:, 0], prof[:, 2], prof[:, 3], color=color, alpha=0.15, lw=0)


# ------------------------------------------------------------------------------------------------- datos por episodio
def episode_info(group, episodes, motion_speed):
    info = {}
    for e in episodes:
        g = group[e]
        a = g.attrs
        st = np.asarray(g["state"][:, :3], dtype=np.float64)
        done = np.asarray(g["action"][:, 8]) >= 0.5
        sp = np.r_[0.0, np.linalg.norm(np.diff(st, axis=0), axis=1) * FS]
        run3 = np.convolve((sp > motion_speed).astype(int), np.ones(3, int), mode="valid") >= 3
        info[e] = {"cell": a.get("object_cell"), "yaw": (a.get("schedule") or {}).get("yaw_deg"),
                   "beyond_reach": bool(a.get("audit_flags")),
                   "home": np.asarray(a.get("home_xyz_m", [0.15, 0.005, 0.75]), float),
                   "t_onset": int(np.argmax(run3)) if run3.any() else 0,
                   "t_arrival": int(np.argmax(done)) if done.any() else len(done) - 1, "frames": int(len(done))}
    return info


def category(inf):
    if inf["beyond_reach"]:
        return 3
    y = abs(inf["yaw"] or 0.0)
    return 0 if y <= 45 else (1 if y < 135 else 2)


def load_replay(d):
    d = Path(d)
    rep = json.load(open(d / "replay_report.json"))
    tr = np.load(d / "replay_traces.npz")
    rows = {r["episode"]: r for r in rep["episodes"]}
    traces = {str(e): (tr[f"{e}__cmds"], tr[f"{e}__demo"]) for e in tr["episodes"]}
    return rep, rows, traces


def outcome(row):
    if row["autostop_step"] is None:
        return "no stop"
    d = row["autostop_delay_s"]
    return "premature" if (d is not None and d < -1.0) else "stopped"


def mark_outcome(ax, x, y, oc, s=42, z=4):
    mk = OUTCOME_STYLE[oc][0]
    if mk == "X":
        ax.scatter(x, y, marker=mk, s=s, color=INK, linewidths=0.6, zorder=z)
    else:
        ax.scatter(x, y, marker=mk, s=s, facecolors=C1 if mk == "o" else "white", edgecolors=C1, linewidths=1.3,
                   zorder=z)


def final_rot_err_deg(cmds, demo, stop):
    i = stop if stop is not None else len(cmds) - 1
    q1 = cmds[i, 3:7] / np.linalg.norm(cmds[i, 3:7])
    q2 = demo[-1, 3:7] / np.linalg.norm(demo[-1, 3:7])
    return float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0))))


# ------------------------------------------------------------------------------------------------ ventanas (GPU)
def compute_windows(ckpts, dataset, episodes, train_eps, steps, args):
    """Predicciones por ventana de cada modelo sobre las mismas ventanas, el mismo ruido y las mismas imágenes
    cruzadas (como ``diagnose_policy_baselines.py``, pero guardando cada ventana)."""
    import torch
    from torch.utils.data import DataLoader, Subset
    from visuomotor_core.dataset.zarr_dataset import ZarrDataset
    from visuomotor_core.geometry.pointcloud import PointCloudParams
    from visuomotor_core.models.diffusion_policy import DiffusionPolicy
    from visuomotor_core.training.evaluation import constant_velocity_prediction, estimate_action_offset

    group = zarr.open_group(dataset, mode="r")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pols = []
    for name, path, swap in ckpts:
        p = DiffusionPolicy.from_pretrained(path).eval().to(dev)
        if steps:
            p.diffusion.num_inference_steps = int(steps)
        pols.append((name, p, swap))
    cfg = pols[0][1].config
    offset = estimate_action_offset(group, train_eps)
    md, n_md = onset_mean_direction(group, train_eps, cfg.horizon, FS, args.onset_speed, args.min_disp)
    ds = ZarrDataset(dataset, n_obs_steps=cfg.n_obs_steps, h_act=cfg.horizon, episodes=episodes,
                     action_representation="absolute", stats={}, proprio_dropout_prob=0.0, color_jitter=None,
                     point_cloud=PointCloudParams.from_config(cfg) if cfg.point_cloud_input else None)
    order = np.random.default_rng(args.seed).permutation(len(ds))
    frames = [ds.frames[i] for i in order]
    loader = DataLoader(Subset(ds, order.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=False)
    ep_all = np.array([f[0] for f in frames])
    acc = {k: [] for k in ("cv_fde", "hold_fde", "gt_disp", "speed", "gt_done", "swap_other")}
    for name, _, swap in pols:
        for k in ("fde", "ade_exec", "pd", "done") + (("swap_fde", "swap_pd") if swap else ()):
            acc[f"{name}__{k}"] = []
    k_exec = int(args.n_action_steps)
    with torch.no_grad():
        for b, batch in enumerate(loader):
            img = batch["observation.image"].to(dev)
            st = batch["observation.state"].to(dev)
            cloud = {k: batch[k].to(dev) for k in ("observation.points", "observation.points_valid") if k in batch}  # 5b
            act = batch["action"].to(dev).float()
            gt = act[:, 1:, :3]
            n = st.shape[0]
            shift = n // 2 if n > 1 else 0
            cur = st[:, -1, :3].float()
            h = gt.shape[1]
            for name, pol, swap in pols:
                for tag, im, cl in (("", img, cloud),) + (
                        (("swap_", img.roll(shift, dims=0), {k: v.roll(shift, dims=0) for k, v in cloud.items()}),)
                        if swap else ()):
                    torch.manual_seed(args.seed + b)
                    pred = pol.predict_chunk({"observation.image": im, "observation.state": st, **cl}).float()
                    h = min(h, pred.shape[1])
                    err = (pred[:, :h, :3] - gt[:, :h]).norm(dim=-1) * 1000.0
                    acc[f"{name}__{tag}fde"].append(err[:, h - 1].cpu().numpy())
                    acc[f"{name}__{tag}pd"].append((pred[:, h - 1, :3] - cur).cpu().numpy())
                    if not tag:
                        acc[f"{name}__ade_exec"].append(err[:, :k_exec].mean(1).cpu().numpy())
                        acc[f"{name}__done"].append(pred[:, 0, 8].cpu().numpy())
            g = gt[:, :h]
            cv = constant_velocity_prediction(st, h, offset)
            acc["cv_fde"].append(((cv[:, h - 1] - g[:, h - 1]).norm(dim=-1) * 1000.0).cpu().numpy())
            acc["hold_fde"].append(((cur - g[:, h - 1]).norm(dim=-1) * 1000.0).cpu().numpy())
            acc["gt_disp"].append((g[:, h - 1] - cur).cpu().numpy())
            acc["speed"].append(((st[:, -1, :3] - st[:, -2, :3]).norm(dim=-1) * FS).cpu().numpy())
            acc["gt_done"].append(act[:, 1, 8].cpu().numpy())
            eps_b = ep_all[b * args.batch_size: b * args.batch_size + n]
            acc["swap_other"].append(eps_b != np.roll(eps_b, shift))
    W = {k: np.concatenate(v) for k, v in acc.items()}
    W["ep"] = ep_all
    W["t"] = np.array([f[1] for f in frames], dtype=np.int32)
    W["train_mean_dir"] = np.zeros(3) if md is None else np.asarray(md, float)
    W["n_train_mean_dir"] = np.array(n_md)
    W["horizon_s"] = np.array(h / FS)
    W["ddim_steps"] = np.array(int(steps or pols[0][1].diffusion.num_inference_steps))
    return W


# --------------------------------------------------------------------------------------------------------- figuras
def fig_checkpoint_selection(run, epoch, diag_dirs, out, res, n_val):
    meta = json.load(open(run / "training_meta.json"))
    spe = int(meta["steps_per_epoch"])
    ep_rows = read_csv(run / "epoch_metrics.csv")
    ev = [r for r in read_csv(run / "eval_metrics.csv") if r["split"] == "val"]
    drows = {}
    for d in diag_dirs:
        for r in read_csv(Path(d) / "baseline_diagnostics.csv"):
            if r.get("epoch") not in (None, ""):
                drows[int(fnum(r["epoch"]))] = r
    dep = np.array(sorted(drows))
    fig, axs = plt.subplots(1, 3, figsize=(17.5, 4.9))

    ax = axs[0]
    e = np.array([fnum(r["epoch"]) for r in ep_rows])
    tl = np.array([fnum(r["avg_loss"]) for r in ep_rows])
    vl = np.array([fnum(r.get("val_loss")) for r in ep_rows])
    ax.plot(e * spe, tl, color=INK, lw=1.6, label="Training demonstrations (epoch mean)")
    ok = np.isfinite(vl)
    ax.plot(e[ok] * spe, vl[ok], color=C1, lw=1.8, label="Held-out demonstrations")
    ax.axvline(epoch * spe, color=GRAY, ls="--", lw=1.2, label=f"Selected checkpoint (epoch {epoch})")
    ax.set_yscale("log")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel("Denoising MSE (log scale)")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x / spe, lambda v: v * spe))
    sec.set_xlabel(f"Epoch (1 epoch = {spe} steps)", fontsize=9)
    ax.set_title("(a) Denoising loss", fontweight="bold", loc="left")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="center right")

    ax = axs[1]
    ee = np.array([fnum(r["epoch"]) for r in ev])
    ax.plot(ee, [fnum(r["fde_mm"]) for r in ev], color=C1, lw=1.8, label="Policy")
    if len(dep):
        ax.plot(dep, [fnum(drows[k]["swap_fde_mm"]) for k in dep], color=C2, lw=1.4, marker="s", ms=4,
                label="Policy, images from another demo")
    cv, hold = fnum(ev[-1].get("cv_fde_mm")), fnum(ev[-1].get("hold_fde_mm"))
    ax.axhline(cv, color=INK, ls=CV_LS, lw=1.3, label="Baseline: constant velocity")
    ax.axhline(hold, color=GRAY, ls=":", lw=1.8, label="Baseline: hold pose")
    ax.axvline(epoch, color=GRAY, ls="--", lw=1.2)
    ax.set_ylim(0, max(45.0, hold * 1.6))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Held-out final displacement error at 0.75 s (mm)")
    ax.set_title("(b) Trajectory error vs. baselines", fontweight="bold", loc="left")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="upper center", ncol=2)

    ax = axs[2]
    ax.plot(ee, [fnum(r["done_f1"]) for r in ev], color=C1, lw=1.8, label="Termination F1 (done flag)")
    if len(dep):
        ax.plot(dep, [fnum(drows[k]["dir_acc_onset"]) for k in dep], color=C1, lw=1.4, ls="--", marker="o", ms=4,
                label="Start direction correct (cos > 0.9)")
        ax.plot(dep, [fnum(drows[k]["dir_acc_onset_swap"]) for k in dep], color=C2, lw=1.2, ls="--", marker="s",
                ms=3.5, label="Start direction, images from another demo")
        ax.axhline(fnum(drows[dep[-1]]["dir_acc_onset_mean_dir"]), color=GRAY, ls=":", lw=1.8,
                   label="Start direction, mean training direction")
    ax.axvline(epoch, color=GRAY, ls="--", lw=1.2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score on held-out demonstrations")
    ax.set_title("(c) Decisions: where to go, when to stop", fontweight="bold", loc="left")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="upper center", ncol=2)
    fig.text(0.01, -0.02, f"{n_val} held-out demonstrations (split by episode). Offline sampling with the training "
             "evaluation settings (10 DDIM steps); start direction from rest every 25 epochs.", fontsize=8, color=INK)
    plt.tight_layout()
    save(fig, out, "fig1_checkpoint_selection")

    sel = [r for r in ev if int(fnum(r["epoch"])) == epoch]
    sel = sel[-1] if sel else {}
    best_fde = min(ev, key=lambda r: fnum(r["fde_mm"]))
    best_f1 = max(ev, key=lambda r: fnum(r["done_f1"]))
    res["fig1"] = {
        "selected_epoch": epoch,
        "selected": {k: fnum(sel.get(k)) for k in ("ade_mm", "ade_exec_mm", "fde_mm", "rot_deg", "done_f1",
                                                  "denoise_loss", "cv_fde_mm", "hold_fde_mm")},
        "best_fde_epoch": int(fnum(best_fde["epoch"])), "best_fde_mm": fnum(best_fde["fde_mm"]),
        "best_done_f1_epoch": int(fnum(best_f1["epoch"])), "best_done_f1": fnum(best_f1["done_f1"]),
        "last": {k: fnum(ev[-1].get(k)) for k in ("epoch", "fde_mm", "done_f1", "denoise_loss")},
        "start_direction_by_epoch": {int(k): fnum(drows[k]["dir_acc_onset"]) for k in dep},
    }


def fig_event_aligned(W, info, out, res, rng, n_boot):
    eps = W["ep"]
    t = W["t"].astype(float)
    rel_on = (t - np.array([info[e]["t_onset"] for e in eps])) / FS
    rel_arr = (t - np.array([info[e]["t_arrival"] for e in eps])) / FS
    series = [("policy", "Policy", W["selected__fde"], C1, "-", 2.0),
              ("swapped", "Policy, images from another demo", W["selected__swap_fde"], C2, "-", 1.3),
              ("cv", "Constant velocity", W["cv_fde"], INK, CV_LS, 1.4),
              ("hold", "Hold pose", W["hold_fde"], GRAY, ":", 1.9)]
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 4.9), sharey=True)
    res["fig2"] = {}
    for ax, rel, edges, key, xlabel, title in (
            (axs[0], rel_on, np.arange(-1.0, 3.001, 0.25), "onset", "Time from motion onset (s)",
             "(a) Starting to move: aligned to motion onset"),
            (axs[1], rel_arr, np.arange(-4.0, 2.001, 0.25), "arrival", "Time from arrival (s)",
             "(b) Arriving: aligned to the demonstrated arrival")):
        res["fig2"][key] = {}
        for sk, name, v, col, ls, lw in series:
            prof = aligned(v, rel, eps, edges, rng, n_boot)
            plot_band(ax, prof, col, ls, lw, name)
            res["fig2"][key][sk] = prof.round(3).tolist()
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontweight="bold", loc="left")
        ax.grid(True)
    axs[0].set_ylabel(f"Final displacement error at {float(W['horizon_s']):.2f} s (mm)")
    axs[1].legend(fontsize=8.5, loc="lower left")
    n_ep = len(np.unique(eps))
    fig.text(0.01, -0.02, f"Mean over {n_ep} held-out demonstrations ({len(eps)} windows) per 0.25-s bin; shaded: "
             f"95% CI, bootstrap over demonstrations. {int(W['ddim_steps'])} DDIM steps (deployment setting).",
             fontsize=8, color=INK)
    plt.tight_layout()
    save(fig, out, "fig2_event_aligned_errors")


def fig_vision_termination(W, info, rep_sel, rep_ref, ref_label, thr, out, res, rng, n_boot, args):
    eps = W["ep"]
    valid = np.linalg.norm(W["gt_disp"], axis=1) > args.min_disp
    onset = valid & (W["speed"] < args.onset_speed)
    gd = W["gt_disp"]
    series = [("policy", "Policy", W["selected__pd"], onset, C1),
              ("swapped", "Images from\nanother demo", W["selected__swap_pd"], onset & W["swap_other"], C2)]
    if "reference__pd" in W:
        series.append(("reference", ref_label.replace(" model", "\nmodel"), W["reference__pd"], onset, C3))
    md = np.broadcast_to(W["train_mean_dir"], gd.shape)
    series.append(("mean_direction", "Mean training\ndirection", md, onset, GRAY))
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 4.9), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axs[0]
    res["fig3"] = {"start_direction": {}}
    for i, (k, name, pdisp, m, col) in enumerate(series):
        r = boot_prop(cosine(pdisp[m], gd[m]) > 0.9, eps[m], rng, n_boot)
        res["fig3"]["start_direction"][k] = r
        ax.bar(i, r["value"], color=col, width=0.62)
        ax.errorbar(i, r["value"], yerr=[[r["value"] - r["ci95"][0]], [r["ci95"][1] - r["value"]]], color=INK,
                    capsize=4, lw=1.2)
        ax.text(i, r["ci95"][1] + 0.02, f"{r['value'] * 100:.0f}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([s[1] for s in series], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Start direction correct (cos > 0.9)")
    n_on = int(onset.sum())
    ax.set_title(f"(a) Where to go from rest ({n_on} windows)", fontweight="bold", loc="left")
    ax.grid(True, axis="y")

    ax = axs[1]
    edges = np.arange(-4.0, 2.001, 0.25)
    res["fig3"]["termination"] = {}

    def done_prof(rows_traces, sel_eps, col_done):
        vals, rels, ee = [], [], []
        for e in sel_eps:
            cmds, demo = rows_traces[e]
            arr = demo if col_done == "demo" else cmds
            T = len(arr)
            vals.append(arr[:, 8])
            rels.append((np.arange(T) - info[e]["t_arrival"]) / FS)
            ee.append(np.full(T, e))
        return aligned(np.concatenate(vals), np.concatenate(rels), np.concatenate(ee), edges, rng, n_boot, min_eps=3)

    _, _, tr_sel = rep_sel
    within = [e for e in tr_sel if not info[e]["beyond_reach"]]
    beyond = [e for e in tr_sel if info[e]["beyond_reach"]]
    p = done_prof(tr_sel, within, "demo")
    ax.plot(p[:, 0], p[:, 1], color=INK, lw=1.2, label="Demonstration label")
    for key, eps_k, ls, name in (("policy_within", within, "-", f"Policy, within reach (n = {len(within)})"),
                                 ("policy_beyond", beyond, "--", f"Policy, beyond reach (n = {len(beyond)})")):
        if eps_k:
            prof = done_prof(tr_sel, eps_k, "cmd")
            if ls == "-":
                plot_band(ax, prof, C1, ls, 2.0, name)
            elif len(prof):        # pocas demos: solo la media, sin banda (se confundiría con la de arriba)
                ax.plot(prof[:, 0], prof[:, 1], color=C1, ls=ls, lw=1.4, label=name)
            res["fig3"]["termination"][key] = prof.round(3).tolist()
    if rep_ref is not None:
        _, _, tr_ref = rep_ref
        w_ref = [e for e in tr_ref if not info[e]["beyond_reach"]]
        prof = done_prof(tr_ref, w_ref, "cmd")
        plot_band(ax, prof, C3, "-", 1.6, f"{ref_label}, within reach (n = {len(w_ref)})")
        res["fig3"]["termination"]["reference_within"] = prof.round(3).tolist()
    ax.axhline(thr, color=GRAY, ls="--", lw=1.2, label=f"Auto-stop threshold ({thr:.2f})")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Time from demonstrated arrival (s)")
    ax.set_ylabel("Predicted done flag (deployed inference path)")
    ax.set_title("(b) When to stop: termination signal aligned to arrival", fontweight="bold", loc="left")
    ax.grid(True)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.text(0.01, -0.02, "(a) Windows starting from rest (speed < 1 cm/s) with ≥ 1 cm demonstrated motion within "
             "the horizon; 95% CI: bootstrap over demonstrations. (b) Offline replay of the Jetson inference path "
             "(temporal ensemble, 3 executed steps per inference); mean and 95% CI over demonstrations.",
             fontsize=8, color=INK)
    plt.tight_layout()
    save(fig, out, "fig3_vision_and_termination")
    gt_done = W["gt_done"] >= 0.5
    res["fig3"]["window_done_f1"] = {"policy": boot_f1(W["selected__done"] >= 0.5, gt_done, eps, rng, n_boot)}
    if "reference__done" in W:
        res["fig3"]["window_done_f1"]["reference"] = boot_f1(W["reference__done"] >= 0.5, gt_done, eps, rng, n_boot)


def fig_deployed_outcomes(info, rep_sel, bridge, cells, out, res):
    rep, rows, traces = rep_sel
    fig, axs = plt.subplots(1, 3, figsize=(18.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axs[0]
    xe, ye = cells["x_edges_m"], cells["y_edges_m"]
    for i in range(3):
        for j in range(3):
            ax.add_patch(Rectangle((ye[j], xe[i]), ye[j + 1] - ye[j], xe[i + 1] - xe[i], fc="#f1f0ec", ec="#d9d8d4",
                                   lw=0.8, zorder=0))
            num = 1 + 3 * i + (2 - j)
            ax.text((ye[j] + ye[j + 1]) / 2, (xe[i] + xe[i + 1]) / 2, str(num), ha="center", va="center",
                    fontsize=14, color="#c4c3be", zorder=0)
    bx0, bx1 = bridge["workspace_x_min"], bridge["workspace_x_max"]
    by0, by1 = bridge["workspace_y_min"], bridge["workspace_y_max"]
    ax.add_patch(Rectangle((by0, bx0), by1 - by0, bx1 - bx0, fill=False, ec=INK, ls="--", lw=1.1, zorder=1))
    th = np.linspace(-np.pi / 2, np.pi / 2, 200)
    rr = bridge["workspace_max_radius_xy"]
    ax.plot(rr * np.sin(th), rr * np.cos(th), color=GRAY, ls=":", lw=1.4, zorder=1)
    for e, (cmds, demo) in traces.items():
        h = info[e]["home"]
        ls = "--" if info[e]["beyond_reach"] else "-"
        ax.plot(demo[:, 1] + h[1], demo[:, 0] + h[0], color=GRAY, lw=0.9, zorder=2)
        r = rows[e]
        stop = r["autostop_step"]
        end = stop if stop is not None else len(cmds) - 1
        ax.plot(cmds[:end + 1, 1] + h[1], cmds[:end + 1, 0] + h[0], color=C1, lw=1.1, ls=ls, alpha=0.9, zorder=3)
        mark_outcome(ax, cmds[end, 1] + h[1], cmds[end, 0] + h[0], outcome(r))
    home = next(iter(info.values()))["home"]
    ax.scatter([home[1]], [home[0]], marker="*", s=170, color=INK, zorder=5)
    ax.scatter([0], [0], marker="s", s=60, color=INK, zorder=5)
    ax.annotate("robot base", (0, 0), (0.02, 0.03), fontsize=8, color=INK)
    ax.annotate("HOME3", (home[1], home[0]), (home[1] - 0.10, home[0] + 0.03), fontsize=8, color=INK)
    ax.set_xlim(0.48, -0.48)
    ax.set_ylim(-0.03, 0.78)
    ax.set_aspect("equal")
    ax.set_xlabel("y in robot base frame (m)  (+y = robot's left)")
    ax.set_ylabel("x in robot base frame (m)")
    ax.set_title("(a) Commanded vs. demonstrated TCP paths (top view)", fontweight="bold", loc="left")
    ax.grid(True, alpha=0.5)
    hand = [Line2D([], [], color=GRAY, lw=1.2, label="Demonstration"),
            Line2D([], [], color=C1, lw=1.4, label="Policy command (until auto-stop)"),
            Line2D([], [], color=C1, lw=1.4, ls="--", label="… episode beyond reach"),
            Line2D([], [], color=INK, ls="--", lw=1.1, label="Bridge safety box"),
            Line2D([], [], color=GRAY, ls=":", lw=1.4, label=f"Radius {rr:.2f} m")]
    hand += [Line2D([], [], ls="", marker=m, color=C1 if m != "X" else INK,
                    mfc={"o": C1, "D": "white", "X": INK}[m], ms=7, label=lab) for m, lab in OUTCOME_STYLE.values()]
    ax.legend(handles=hand, fontsize=7.8, loc="lower left", ncol=1)

    cat_vals = {c: [] for c in range(4)}
    for e, (cmds, demo) in traces.items():
        r = rows[e]
        cat_vals[category(info[e])].append((e, outcome(r), r["stop_to_goal_mm"],
                                            final_rot_err_deg(cmds, demo, r["autostop_step"])))
    res["fig4"] = {}
    for ax, idx, ylabel, title in ((axs[1], 2, "Distance from stop to demonstrated goal (mm)",
                                    "(b) Where it stops"),
                                   (axs[2], 3, "Orientation error at the stop (deg)",
                                    "(c) How well the tool is aligned")):
        for c in range(4):
            vals = cat_vals[c]
            for k, v in enumerate(vals):
                x = c + (k - (len(vals) - 1) / 2) * min(0.08, 0.6 / max(len(vals), 1))
                mark_outcome(ax, x, v[idx], v[1], s=40, z=3)
            stopped_vals = [v[idx] for v in vals if v[1] != "no stop"]
            if stopped_vals:       # sin parada el valor es el del final de la demo: no entra en la mediana
                med = float(np.median(stopped_vals))
                ax.plot([c - 0.32, c + 0.32], [med, med], color=INK, lw=2.0, zorder=2)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{CATS[c]}\nn = {len(cat_vals[c])}" for c in range(4)], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.set_title(title, fontweight="bold", loc="left")
        ax.grid(True, axis="y")
    never = Line2D([], [], ls="", marker="X", color=INK, ms=7, label="Never stopped (value at the end of the demo)")
    axs[1].legend(handles=[Line2D([], [], color=INK, lw=2.0, label="Median of the episodes that stopped"), never],
                  fontsize=8.5, loc="upper left")
    axs[2].legend(handles=[never], fontsize=8.5, loc="upper left")
    for c in range(4):
        vals = cat_vals[c]
        st = [v for v in vals if v[1] != "no stop"]
        res["fig4"][CATS[c].replace("\n", " ")] = {
            "n": len(vals), "outcomes": {o: sum(v[1] == o for v in vals) for o in OUTCOME_STYLE},
            "stop_to_goal_mm_median": float(np.median([v[2] for v in st])) if st else None,
            "stop_to_goal_mm_max": float(np.max([v[2] for v in st])) if st else None,
            "rot_err_deg_median": float(np.median([v[3] for v in st])) if st else None,
            "rot_err_deg_max": float(np.max([v[3] for v in st])) if st else None,
            "episodes": {v[0]: {"outcome": v[1], "stop_to_goal_mm": round(v[2], 1), "rot_err_deg": round(v[3], 2)}
                         for v in vals}}
    fig.text(0.01, -0.03, "Offline replay of the Jetson inference path on held-out demonstrations (teacher-forced "
             f"observations; auto-stop threshold × patience from the deployment parameters). Cells: table grid of the "
             "data-collection schedule; TCP paths, while the camera looks at the tool from 25–30 cm above it.",
             fontsize=8, color=INK)
    plt.tight_layout()
    save(fig, out, "fig4_deployed_path_outcomes")


def replay_summary(rep, info):
    _, rows, traces = rep
    within = [e for e in rows if not info[e]["beyond_reach"]]
    oc = {e: outcome(rows[e]) for e in rows}
    w_stop = [rows[e]["stop_to_goal_mm"] for e in within if oc[e] != "no stop"]
    step = [np.linalg.norm(np.diff(traces[e][0][:, :3], axis=0), axis=1) * 1000.0 for e in within]
    dstep = [np.linalg.norm(np.diff(traces[e][1][:, :3], axis=0), axis=1) * 1000.0 for e in within]
    return {"within_reach": {"n": len(within), "stopped_on_time": sum(oc[e] == "stopped" for e in within),
                             "premature": sum(oc[e] == "premature" for e in within),
                             "no_stop": sum(oc[e] == "no stop" for e in within),
                             "stop_to_goal_mm": {"median": float(np.median(w_stop)) if w_stop else None,
                                                 "p90": float(np.percentile(w_stop, 90)) if w_stop else None,
                                                 "max": float(np.max(w_stop)) if w_stop else None}},
            "beyond_reach": {e: oc[e] for e in rows if info[e]["beyond_reach"]},
            "outcome_by_episode": oc,
            "command_step_mm_p95": float(np.percentile(np.concatenate(step), 95)) if step else None,
            "demo_step_mm_p95": float(np.percentile(np.concatenate(dstep), 95)) if dstep else None}


# ------------------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epoch", type=int, required=True, help="época elegida")
    ap.add_argument("--diagnostics", nargs="*", default=[], help="carpetas de diagnose_policy_baselines.py")
    ap.add_argument("--replay", required=True, help="replay_policy_offline.py --save-traces del modelo elegido")
    ap.add_argument("--replay-seeds", nargs="*", default=[], help="el mismo modelo con otras semillas")
    ap.add_argument("--reference-checkpoint", default=None, help="p. ej. deploy/jetson/model_v7 (modelo v7)")
    ap.add_argument("--reference-replay", default=None)
    ap.add_argument("--reference-label", default="Reference model")
    ap.add_argument("--params", default=str(REPO / "deploy/jetson/config/jetson_policy_params.yaml"))
    ap.add_argument("--bridge-params", default=str(REPO / "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml"))
    ap.add_argument("--cells", default=str(REPO / "visuomotor_bringup/config/realsense/v8_cells.yaml"))
    ap.add_argument("--cache", default=None, help="carpeta de la caché (por defecto <run>/analysis_e<epoch>)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--onset-speed", type=float, default=0.01, help="m/s: ventana 'desde el reposo' por debajo")
    ap.add_argument("--min-disp", type=float, default=0.01, help="m de desplazamiento demostrado en el horizonte")
    ap.add_argument("--motion-speed", type=float, default=0.03, help="m/s durante 3 cuadros: arranque de la demo")
    ap.add_argument("--replot", action="store_true", help="solo figuras, desde la caché")
    args = ap.parse_args(argv)

    run = Path(args.run_dir)
    meta = json.load(open(run / "training_meta.json"))
    dataset = meta["dataset_path"]
    episodes = list(meta["val_episodes"])
    train_eps = [e for e in meta["train_episodes"] if e not in set(episodes)]
    jp = node_params(args.params, "num_inference_steps")
    steps = int(jp.get("num_inference_steps", 0))
    args.n_action_steps = int(jp.get("n_action_steps", 3))
    thr = float(jp.get("neural_auto_stop_threshold", 0.6))
    bridge = node_params(args.bridge_params, "workspace_x_max")
    cells = yaml.safe_load(open(args.cells))["v8_cells"]
    cache = Path(args.cache) if args.cache else run / f"analysis_e{args.epoch}"
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    group = zarr.open_group(dataset, mode="r")
    info = episode_info(group, episodes, args.motion_speed)
    rng = np.random.default_rng(args.seed)

    wpath = cache / "windows.npz"
    if args.replot:
        W = dict(np.load(wpath))
    else:
        ckpts = [("selected", run / "checkpoints" / f"epoch_{args.epoch}", True)]
        if args.reference_checkpoint:
            ckpts.append(("reference", Path(args.reference_checkpoint), False))
        W = compute_windows(ckpts, dataset, episodes, train_eps, steps, args)
        np.savez_compressed(wpath, **W)

    rep_sel = load_replay(args.replay)
    rep_ref = load_replay(args.reference_replay) if args.reference_replay else None
    res = {"setup": {"run": run.name, "dataset": Path(dataset).stem, "selected_epoch": args.epoch,
                     "n_val_episodes": len(episodes), "n_windows": int(len(W["ep"])),
                     "ddim_steps_windows": int(W["ddim_steps"]), "autostop": [thr, int(jp.get(
                         "neural_auto_stop_patience_steps", 1))], "reference": args.reference_checkpoint,
                     "bootstrap": args.bootstrap}}
    fig_checkpoint_selection(run, args.epoch, args.diagnostics, out, res, len(episodes))
    fig_event_aligned(W, info, out, res, rng, args.bootstrap)
    fig_vision_termination(W, info, rep_sel, rep_ref, args.reference_label, thr, out, res, rng, args.bootstrap, args)
    fig_deployed_outcomes(info, rep_sel, bridge, cells, out, res)

    res["replay"] = {"selected_seed_0": replay_summary(rep_sel, info)}
    for d in args.replay_seeds:
        r = load_replay(d)
        res["replay"][f"selected_seed_{r[0].get('seed', Path(d).name)}"] = replay_summary(r, info)
    if rep_ref is not None:
        res["replay"]["reference"] = replay_summary(rep_ref, info)
    seeds = [v["outcome_by_episode"] for k, v in res["replay"].items() if k.startswith("selected_seed")]
    res["replay"]["outcome_changes_across_seeds"] = {
        e: [s[e] for s in seeds] for e in seeds[0] if len({s[e] for s in seeds}) > 1}
    res["episodes"] = {e: {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info[e].items()}
                       for e in episodes}
    (out / "results.json").write_text(json.dumps(res, indent=1))

    f3 = res["fig3"]
    print(json.dumps({"start_direction": {k: [round(v["value"], 3)] + [round(x, 3) for x in v["ci95"]]
                                          for k, v in f3["start_direction"].items()},
                      "window_done_f1": {k: [round(v["value"], 3)] + [round(x, 3) for x in v["ci95"]]
                                         for k, v in f3["window_done_f1"].items()},
                      "replay": {k: (v["within_reach"] if isinstance(v, dict) and "within_reach" in v else v)
                                 for k, v in res["replay"].items()},
                      "fig4": {k: {kk: vv for kk, vv in v.items() if kk != "episodes"}
                               for k, v in res["fig4"].items()}}, indent=1, ensure_ascii=False))
    print(f"Figuras y results.json en {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
