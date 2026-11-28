#!/usr/bin/env python3
"""Informe final de un modelo entrenado con demostraciones reales para el xArm5 (figura en inglés + MODEL_CARD.md).

Reúne, en solo lectura: curvas de entrenamiento (``training_metrics.csv``), métricas offline sobre episodios de
validación por checkpoint (``eval_metrics.csv``), la reproducción de la ruta de inferencia de la Jetson
(``replay_report.json`` de ``replay_policy_offline.py``, con el barrido umbral x paciencia del auto-stop) y la prueba
ROS 2 en lazo cerrado con el puente simulado (``closed_loop_check.json`` + ``tcp_trace.npy``).

Uso (contenedor):
    python3 tools/xarm5/report_real_model.py --run-dir visuomotor_core/outputs/<run> --epoch 150 \
        --replay <dir>/replay_report.json --closed-loop <dir> --out-dir <dir> [--model-card deploy/jetson/model/MODEL_CARD.md]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C1, C2, C3, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#52514e"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "grid.color": "#d9d8d4",
                     "grid.linewidth": 0.6, "legend.frameon": False, "font.size": 10, "axes.edgecolor": INK})


def read_csv(path: Path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def stop_cfg(rep) -> str:
    """Umbral x paciencia del auto-stop con que corrió la reproducción (del YAML de parámetros que nombra el informe)."""
    try:
        import yaml
        for node in (yaml.safe_load(open(rep["params"])) or {}).values():
            par = node.get("ros__parameters", {}) if isinstance(node, dict) else {}
            if "neural_auto_stop_threshold" in par:
                return f"threshold {par['neural_auto_stop_threshold']} x {par.get('neural_auto_stop_patience_steps', 1)} steps"
    except Exception:
        pass
    return "replay params"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epoch", type=int, required=True, help="época del checkpoint seleccionado")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--closed-loop", default=None, help="directorio de check_policy_closed_loop_sim.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-card", default=None)
    ap.add_argument("--autostop-threshold", type=float, default=None)
    ap.add_argument("--autostop-patience", type=int, default=None)
    ap.add_argument("--calibration-replay", default=None,
                    help="replay_report.json cuyo barrido umbral x paciencia va en el panel E (p. ej., solo los episodios "
                         "dentro del alcance); por defecto, el de --replay")
    args = ap.parse_args(argv)

    run = Path(args.run_dir)
    meta = json.load(open(run / "training_meta.json"))
    spe = int(meta["steps_per_epoch"])
    steps = read_csv(run / "training_metrics.csv")
    evals = read_csv(run / "eval_metrics.csv")
    rep = json.load(open(args.replay))
    cal = json.load(open(args.calibration_replay)) if args.calibration_replay else rep
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = meta.get("dataset_name", "")

    fig, axs = plt.subplots(2, 3, figsize=(18, 10.5))
    fig.suptitle(f"Real-robot model report — {run.name} (checkpoint epoch {args.epoch}, {ds})",
                 fontsize=14, fontweight="bold")

    # A) pérdida
    ax = axs[0, 0]
    s = np.array([fnum(r["step"]) for r in steps])
    ax.plot(s, [fnum(r["loss"]) for r in steps], color=C1, alpha=0.25, lw=0.8, label="Batch loss")
    ax.plot(s, [fnum(r["loss_ema"]) for r in steps], color=C2, lw=1.8, label="Loss EMA (α=0.05)")
    ax.axvline(args.epoch * spe, color=GRAY, ls="--", lw=1.2, label="Selected checkpoint")
    ax.set_yscale("log")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel("Denoising MSE (log)")
    ax.set_title("A) Training loss", fontweight="bold")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x / spe, lambda e: e * spe))
    sec.set_xlabel(f"Epoch (1 epoch = {spe} steps)", fontsize=9)
    ax.grid(True)
    ax.legend(fontsize=8.5)

    val = [r for r in evals if r["split"] == "val"]
    tr = [r for r in evals if r["split"] == "train"]
    ep_v = [fnum(r["epoch"]) for r in val]

    # B) ADE ejecutado y FDE (validación)
    ax = axs[0, 1]
    ax.plot([fnum(r["epoch"]) for r in tr], [fnum(r["ade_exec_mm"]) for r in tr], color=C3, ls="--", marker="^",
            ms=3.5, lw=1.4, label="Train-subset ADE (executed)")
    ax.plot(ep_v, [fnum(r["ade_exec_mm"]) for r in val], color=C1, marker="o", ms=3.5, label="Held-out ADE (executed steps)")
    ax.plot(ep_v, [fnum(r["fde_mm"]) for r in val], color=C2, marker="s", ms=3.5, label="Held-out FDE (horizon end)")
    hold = [fnum(r.get("hold_ade_exec_mm")) for r in val if r.get("hold_ade_exec_mm") not in (None, "")]
    if hold:
        ax.axhline(hold[-1], color=GRAY, ls=":", lw=1.4, label="Baseline: hold pose (executed)")
    # Línea base exigente (AGENTS §22): quedarse quieto es una vara baja; la velocidad constante no.
    for key, color, name in (("cv_ade_exec_mm", C1, "executed"), ("cv_fde_mm", C2, "horizon end")):
        cv = [fnum(r.get(key)) for r in val if r.get(key) not in (None, "")]
        if cv:
            ax.axhline(cv[-1], color=color, ls=(0, (6, 3)), lw=1.2, alpha=0.8,
                       label=f"Baseline: constant velocity ({name})")
    ax.axvline(args.epoch, color=GRAY, ls="--", lw=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mm")
    ax.set_title("B) Offline displacement errors", fontweight="bold")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # C) F1 del done y razón de progreso
    ax = axs[0, 2]
    ax.plot(ep_v, [fnum(r["done_f1"]) for r in val], color=C1, marker="o", ms=3.5, label="Held-out done-flag F1")
    ax.plot(ep_v, [fnum(r["progress_ratio"]) for r in val], color=C2, marker="s", ms=3.5, label="Held-out progress ratio")
    ax.axhline(1.0, color=GRAY, ls=":", lw=1.4, label="Ideal progress")
    ax.axvline(args.epoch, color=GRAY, ls="--", lw=1.2)
    ax.set_xlabel("Epoch")
    ax.set_title("C) Termination and progress", fontweight="bold")
    ax.grid(True)
    ax.legend(fontsize=8.5)

    # D) reproducción por episodio
    # Sin parada, la distancia se mide al final del episodio y parecería buena: esas barras van rayadas y rotuladas.
    # "†" marca los episodios que no están en el conjunto de calibración del panel E.
    ax = axs[1, 0]
    eps = rep["episodes"]
    x = np.arange(len(eps))
    stopped = np.array([e["autostop_step"] is not None for e in eps])
    d2g = np.array([np.nan if e["stop_to_goal_mm"] is None else e["stop_to_goal_mm"] for e in eps], dtype=float)
    cal_eps = {e["episode"] for e in cal["episodes"]}
    ax.bar(x - 0.2, [e["cmd_err_mm_mean"] for e in eps], width=0.4, color=C1, label="Command error, mean (mm)")
    ax.bar(x[stopped] + 0.2, d2g[stopped], width=0.4, color=C2, label=f"Auto-stop to goal (mm, {stop_cfg(rep)})")
    if (~stopped).any():
        ax.bar(x[~stopped] + 0.2, d2g[~stopped], width=0.4, color="white", edgecolor=C2, hatch="///",
               label="No auto-stop (distance at episode end)")
        for xi, di in zip(x[~stopped], d2g[~stopped]):
            ax.text(xi + 0.2, (0.0 if np.isnan(di) else di) + 1.0, "no stop", rotation=90, ha="center", va="bottom",
                    fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([e["episode"].replace("episode_", "ep") + ("†" if e["episode"] not in cal_eps else "")
                        for e in eps], rotation=90 if len(eps) > 12 else 0, fontsize=8 if len(eps) > 12 else None)
    if any(e["episode"] not in cal_eps for e in eps):
        ax.text(0.99, 0.98, "† not in the auto-stop calibration set (E)", transform=ax.transAxes, ha="right",
                va="top", fontsize=8, color=INK)
    ax.set_ylabel("mm")
    ax.set_ylim(0, 1.35 * float(np.nanmax(np.r_[d2g, [e["cmd_err_mm_mean"] for e in eps]])))
    ax.set_title(f"D) Replay of the deployed inference path ({len(eps)} held-out ep.)", fontweight="bold")
    ax.grid(True, axis="y")
    ax.legend(fontsize=8.5, loc="upper left")

    # E) barrido del auto-stop
    ax = axs[1, 1]
    sw = cal.get("autostop_sweep", [])
    thr = sorted({r["threshold"] for r in sw})
    pat = sorted({r["patience"] for r in sw})
    grid = np.full((len(thr), len(pat)), np.nan)
    rate = np.full_like(grid, np.nan)
    for r in sw:
        i, j = thr.index(r["threshold"]), pat.index(r["patience"])
        grid[i, j] = r["stop_to_goal_mm_median"]
        rate[i, j] = r["stop_rate"]
    # Solo son válidas las configuraciones que detienen el 100% de los episodios: en las demás la distancia se mide al
    # final del episodio (el robot nunca paró) y parecería engañosamente pequeña.
    valid = np.where(rate >= 1.0, grid, np.nan)
    ax.imshow(np.zeros_like(grid), cmap="Greys", vmin=0, vmax=8, aspect="auto")
    im = ax.imshow(np.ma.masked_invalid(valid), cmap="Blues", aspect="auto", vmin=0.0,
                   vmax=max(1.0, float(np.nanmax(grid)) if np.isfinite(grid).any() else 1.0))
    vmean = 0.5 * float(np.nanmax(grid)) if np.isfinite(grid).any() else 0.0
    for i in range(len(thr)):
        for j in range(len(pat)):
            if np.isfinite(valid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.0f} mm\n100% stop", ha="center", va="center", fontsize=8,
                        color="white" if valid[i, j] > vmean else INK)
            else:
                ax.text(j, i, f"stops only\n{rate[i, j] * 100:.0f}% of ep.", ha="center", va="center", fontsize=8,
                        color=INK)
            if args.autostop_threshold == thr[i] and args.autostop_patience == pat[j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=C2, lw=2.5))
    ax.set_xticks(range(len(pat)))
    ax.set_xticklabels(pat)
    ax.set_yticks(range(len(thr)))
    ax.set_yticklabels(thr)
    ax.set_xlabel("Patience (consecutive steps ≥ threshold)")
    ax.set_ylabel("Done threshold")
    ax.set_title(f"E) Auto-stop calibration ({len(cal['episodes'])} ep.): median stop-to-goal", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="mm")

    # F) lazo cerrado ROS 2
    ax = axs[1, 2]
    if args.closed_loop and (Path(args.closed_loop) / "tcp_trace.npy").exists():
        cl = json.load(open(Path(args.closed_loop) / "closed_loop_check.json"))
        tcp = np.load(Path(args.closed_loop) / "tcp_trace.npy")
        demo = np.array(cl["demo_displacement_m"])
        h = tcp[0, 1:4]
        ax.plot(tcp[:, 1], tcp[:, 3], color=C2, lw=2, label="Simulated robot TCP (ROS 2 chain)")
        ax.scatter([h[0]], [h[2]], marker="*", s=160, color=INK, label="HOME3")
        ax.plot([h[0], h[0] + demo[0]], [h[2], h[2] + demo[2]], color=C1, lw=2, ls="--",
                label="Demonstrated net displacement")
        ax.scatter([h[0] + demo[0]], [h[2] + demo[2]], marker="o", s=40, color=C1)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")
        ax.set_aspect("equal", adjustable="datalim")
        # La prueba reproduce el video de la demo a su velocidad: con el puente limitado, el robot puede quedarse corto
        # aunque la dirección sea la correcta. Es una prueba de integración, no de llegada: se dice en la figura.
        ratio = float(np.linalg.norm(cl["robot_displacement_m"]) / max(1e-9, float(np.linalg.norm(demo))))
        vmax = None
        try:
            import yaml
            for node in (yaml.safe_load(open(Path(args.closed_loop) / "xarm5_sim_params.yaml")) or {}).values():
                par = node.get("ros__parameters", {}) if isinstance(node, dict) else {}
                vmax = par.get("max_linear_speed_m_s", vmax)
        except Exception:
            pass
        ax.set_title("F) Closed-loop integration (ROS 2 chain, simulated bridge)", fontweight="bold")
        ax.text(0.98, 0.98, f"direction cos {cl['displacement_cosine_similarity']:.2f}\n"
                f"net displacement {ratio * 100:.0f}% of the demo\n"
                f"auto-stop {'yes' if cl['neural_autostop'] else 'no'}, {cl['bridge_rejections']} bridge rejections\n"
                "video replayed at demo speed" + (f"\nsim bridge ≤ {vmax} m/s" if vmax else ""),
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRAY, lw=0.6))
        ax.legend(fontsize=8.5, loc="lower left")
    else:
        ax.text(0.5, 0.5, "Closed-loop check not provided", ha="center", va="center")
    ax.grid(True)
    plt.tight_layout()
    fig.savefig(out / "final_model_report.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "final_model_report.pdf", bbox_inches="tight")
    plt.close(fig)

    sel = [r for r in val if int(fnum(r["epoch"])) == args.epoch]
    sel = sel[-1] if sel else (val[-1] if val else {})
    summ = rep["summary"]
    cvtxt = (f"; constant-velocity baseline {fnum(sel.get('cv_ade_mm')):.1f} / {fnum(sel.get('cv_ade_exec_mm')):.1f} / "
             f"{fnum(sel.get('cv_fde_mm')):.1f} mm" if sel.get("cv_fde_mm") not in (None, "") else "")
    if args.model_card:
        card = [
            f"# Model card — `{run.name}` (epoch {args.epoch})", "",
            "**Status: trained and verified offline / in ROS 2 simulation only. NOT yet evaluated on the physical xArm5.**", "",
            "| Item | Value |", "|---|---|",
            f"| Dataset | `{ds}` ({len(meta['train_episodes'])} train / {len(meta['val_episodes'])} held-out episodes) |",
            f"| Task | approach the pruning shears on the table from HOME3 (no grasp) |",
            f"| Action representation | `{meta['action_representation']}` (UMI-style, relative to the current EE pose) |",
            f"| Quaternion convention | `{meta['quaternion_hemisphere']}` (reference {np.round(meta['quaternion_reference'], 4).tolist() if meta.get('quaternion_reference') else '-'}) |",
            f"| Training | {meta['epochs']} epochs x {spe} steps, batch {meta['batch_size']}, lr {meta['lr']:.1e} warmup+cosine, EMA {meta['use_ema']}, ColorJitter {bool(meta.get('color_jitter'))} |",
            f"| Held-out ADE / ADE executed / FDE | {fnum(sel.get('ade_mm')):.1f} / {fnum(sel.get('ade_exec_mm')):.1f} / {fnum(sel.get('fde_mm')):.1f} mm (hold-pose baseline {fnum(sel.get('hold_ade_mm')):.1f} / {fnum(sel.get('hold_ade_exec_mm')):.1f} mm{cvtxt}) |",
            f"| Held-out orientation error | {fnum(sel.get('rot_deg')):.2f} deg |",
            f"| Held-out done F1 / progress ratio | {fnum(sel.get('done_f1')):.2f} / {fnum(sel.get('progress_ratio')):.2f} |",
            f"| Replay (Jetson path, {len(eps)} ep.) command error | {summ['cmd_err_mm_mean']:.1f} mm mean, {summ['cmd_err_mm_p95']:.1f} mm p95, {summ['rot_err_deg_mean']:.2f} deg |",
            f"| Auto-stop (replay, {stop_cfg(rep)}) | rate {summ['autostop_rate'] * 100:.0f}%, premature (> 1 s) {summ.get('premature_stops', '-')}, median delay {summ['autostop_delay_s_median']} s, stop-to-goal {summ['stop_to_goal_mm']:.1f} mm |",
        ]
        if cal is not rep:
            cs = cal["summary"]
            card.append(f"| Auto-stop on the calibration set ({len(cal['episodes'])} ep., {stop_cfg(cal)}) | rate {cs['autostop_rate'] * 100:.0f}%, "
                        f"premature (> 1 s) {cs.get('premature_stops', '-')}, median delay {cs['autostop_delay_s_median']} s, "
                        f"stop-to-goal {cs['stop_to_goal_mm']:.1f} mm |")
        if args.autostop_threshold is not None:
            card.append(f"| Recommended auto-stop | threshold {args.autostop_threshold}, patience {args.autostop_patience} steps |")
        if args.closed_loop and (Path(args.closed_loop) / "closed_loop_check.json").exists():
            cl = json.load(open(Path(args.closed_loop) / "closed_loop_check.json"))
            ratio = float(np.linalg.norm(cl["robot_displacement_m"])
                          / max(1e-9, float(np.linalg.norm(cl["demo_displacement_m"]))))
            card.append(f"| ROS 2 closed loop (simulated bridge) | direction cos sim {cl['displacement_cosine_similarity']:.2f}, "
                        f"net displacement {ratio * 100:.0f}% of the demo (video replayed at demo speed: an integration "
                        f"check, not arrival accuracy), auto-stop {cl['neural_autostop']}, "
                        f"bridge rejections {cl['bridge_rejections']} |")
        card += ["", "Files: `model.safetensors`, `config.json` (carries action representation and quaternion convention), "
                 "`training_meta.json`. Report figure: `final_model_report.png`.", ""]
        Path(args.model_card).write_text("\n".join(card))
    print(json.dumps({"selected_epoch": args.epoch, "val": {k: sel.get(k) for k in
                      ("ade_mm", "ade_exec_mm", "fde_mm", "rot_deg", "done_f1", "progress_ratio")}, "replay": summ},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
