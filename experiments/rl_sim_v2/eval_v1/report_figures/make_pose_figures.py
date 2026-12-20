#!/usr/bin/env python3
"""Figura del informe final: poses del objeto (Halton frente a i.i.d.) y resultado pareado por pose de prueba.

Solo lee: eval_poses.json (poses fijadas antes de entrenar), rl_episodes.csv (poses de entrenamiento) y los CSV de
la evaluación final (base y DPPO con la repetición de d42). Escribe la figura y un JSON con los números en --out-dir.

  (a) mapa: poses de entrenamiento (gris) y poses de prueba coloreadas por resultado pareado (ambos, solo DPPO,
      solo base, ninguno), con la envolvente de v7, la caja de acciones de la base y la placa alcanzable.
  (b) 100 puntos i.i.d. uniformes en la zona ID (misma regla d <= -1 cm) frente a las 100 poses ID de prueba.
  (c) distancia al vecino más cercano: poses ID de prueba, Halton sin filtrar y 2000 réplicas i.i.d. (banda 5-95 %).

Uso (en el contenedor): python3 experiments/rl_sim_v2/eval_v1/report_figures/make_pose_figures.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.stats import qmc  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
EXP = ROOT / "experiments/rl_sim_v2"


def signed_dist(pts, poly):
    """Distancia firmada [m] de pts [N,2] al polígono (negativa dentro), como d_hull de eval_poses.json."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    ap = pts[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(-1) / (ab ** 2).sum(-1)[None], 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(pts[:, None, :] - proj, axis=-1).min(1)
    inside = MplPath(poly).contains_points(pts)
    return np.where(inside, -d, d)


def nn_dist(pts):
    d, _ = cKDTree(pts).query(pts, k=2)
    return d[:, 1]


def sample_id_region(rng, n, hull, margin, sampler="iid", seed=0):
    lo, hi = hull.min(0), hull.max(0)
    out = []
    if sampler == "halton":
        h = qmc.Halton(d=2, scramble=True, seed=seed)
    while len(out) < n:
        u = h.random(256) if sampler == "halton" else rng.random((256, 2))
        p = lo + u * (hi - lo)
        ok = signed_dist(p, hull) <= -margin
        for q in p[ok]:
            out.append(q)
            if len(out) == n:
                break
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", default=str(EXP / "eval_poses/v1/eval_poses.json"))
    ap.add_argument("--train", default=str(EXP / "train_dppo_v7_sim_v2/train_logs/rl_episodes.csv"))
    ap.add_argument("--base", default=str(EXP / "eval_v1/base_test/eval_episodes.csv"))
    ap.add_argument("--rl", default=str(EXP / "eval_v1/rl_test_derived/eval_episodes_d42_rerun_merged.csv"))
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    P = json.load(open(a.poses))
    hull = np.array(P["hull_xy_link_base"], float)          # [x_lb, y_lb]
    poly = np.array(P["polygon_link_base"], float)
    box = P["action_box_base_link_base"]
    margin = -P["tiers"]["id"]["d_max_m"]                     # 0.01 m
    poses = pd.DataFrame(P["poses"])
    test = poses[poses.split == "test"].copy()

    # Resultado pareado (se excluyen sim_timeout / spawn_invalid, como en analyze_rl_eval.py)
    bad = {"sim_timeout", "spawn_invalid"}
    b = pd.read_csv(a.base)
    r = pd.read_csv(a.rl)
    b = b[~b.outcome.isin(bad)].drop_duplicates("pose_id", keep="last").set_index("pose_id")
    r = r[~r.outcome.isin(bad)].drop_duplicates("pose_id", keep="last").set_index("pose_id")
    test = test[test.pose_id.isin(b.index) & test.pose_id.isin(r.index)].copy()
    sb = b.loc[test.pose_id, "success"].to_numpy().astype(bool)
    sr = r.loc[test.pose_id, "success"].to_numpy().astype(bool)
    test["cat"] = np.select([sb & sr, sr & ~sb, sb & ~sr], ["both", "rl", "base"], "none")

    tr = pd.read_csv(a.train)

    # Halton frente a i.i.d. en la zona ID
    rng = np.random.default_rng(0)
    id_test = test[test.tier == "id"][["x_lb", "y_lb"]].to_numpy()
    id_all = poses[(poses.tier == "id") & (poses.split == "test")][["x_lb", "y_lb"]].to_numpy()
    n = len(id_all)
    nn_test = nn_dist(id_all)
    halton_raw = sample_id_region(rng, n, hull, margin, "halton", seed=0)
    nn_halton = nn_dist(halton_raw)
    grid = np.linspace(0, 0.06, 241)
    ecdf_iid = np.empty((a.reps, grid.size))
    iid_min, iid_med = [], []
    iid_example = None
    for k in range(a.reps):
        s = sample_id_region(rng, n, hull, margin, "iid")
        d = nn_dist(s)
        if k == 0:
            iid_example = s
        iid_min.append(d.min())
        iid_med.append(np.median(d))
        ecdf_iid[k] = (d[:, None] <= grid[None]).mean(0)
    lo5, med50, hi95 = np.percentile(ecdf_iid, [5, 50, 95], axis=0)
    nn_ex = nn_dist(iid_example)

    stats = {
        "n_id_test": int(n),
        "nn_median_mm": {"id_test": float(np.median(nn_test) * 1e3), "halton_raw": float(np.median(nn_halton) * 1e3),
                         "iid_median_of_medians": float(np.median(iid_med) * 1e3),
                         "iid_p5_p95_of_medians": [float(np.percentile(iid_med, 5) * 1e3),
                                                   float(np.percentile(iid_med, 95) * 1e3)]},
        "nn_min_mm": {"id_test": float(nn_test.min() * 1e3), "halton_raw": float(nn_halton.min() * 1e3),
                      "iid_median_of_mins": float(np.median(iid_min) * 1e3),
                      "iid_p5_p95_of_mins": [float(np.percentile(iid_min, 5) * 1e3),
                                             float(np.percentile(iid_min, 95) * 1e3)]},
        "frac_nn_below_10mm": {"id_test": float((nn_test < 0.01).mean()), "halton_raw": float((nn_halton < 0.01).mean()),
                               "iid_median": float(np.median((ecdf_iid[:, np.searchsorted(grid, 0.01)])))},
        "iid_example_nn_min_mm": float(nn_ex.min() * 1e3),
        "paired_counts_by_tier": {t: test[test.tier == t].cat.value_counts().to_dict() for t in ["id", "ood_near", "ood_far"]},
        "reps": a.reps,
        "inputs": {"poses": a.poses, "train": a.train, "base": a.base, "rl": a.rl},
    }
    (out / "pose_figure_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    # ---------------- figura ----------------
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.4})
    fig = plt.figure(figsize=(7.4, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.45, 1.0], hspace=0.80, wspace=0.40)
    ax0 = fig.add_subplot(gs[0, :])
    gsb = gs[1, 0].subgridspec(2, 1, hspace=0.55)
    ax1a, ax1b = fig.add_subplot(gsb[0]), fig.add_subplot(gsb[1])
    ax2 = fig.add_subplot(gs[1, 1])

    def frame(ax, full=True, xlabel=True):
        hp = np.vstack([hull, hull[:1]])
        ax.fill(hp[:, 1], hp[:, 0], color="#cfe3f1", alpha=0.6, lw=0, zorder=0, label="Envolvente de v7")
        ax.plot(hp[:, 1], hp[:, 0], color="#6a9fc8", lw=0.8, zorder=1)
        if full:
            pp = np.vstack([poly, poly[:1]])
            ax.plot(pp[:, 1], pp[:, 0], color="0.25", lw=0.9, zorder=1, label="Placa alcanzable")
            bx, by = box["x"], box["y"]
            ax.plot([by[0], by[1], by[1], by[0], by[0]], [bx[0], bx[0], bx[1], bx[1], bx[0]], ls="--",
                    color="#7b3294", lw=1.0, zorder=1, label="Caja de acciones de la base")
        if xlabel:
            ax.set_xlabel("$y$ en link_base [m]")
        ax.set_ylabel("$x$ [m]")
        ax.set_aspect("equal")
        ax.grid(alpha=0.25, lw=0.5)

    # (a)
    frame(ax0)
    ax0.scatter(tr.obj_init_y, tr.obj_init_x, s=5, c="0.55", alpha=0.55, lw=0, zorder=2,
                label=f"Entrenamiento DPPO ({len(tr)} episodios)")
    style = {"both": ("#1b9e77", "Éxito en ambos"), "rl": ("#d95f02", "Solo DPPO"),
             "base": ("#386cb0", "Solo base"), "none": ("white", "Ninguno")}
    marker = {"id": "o", "ood_near": "s", "ood_far": "^"}
    for cat in ["none", "both", "rl", "base"]:
        c, lab = style[cat]
        for t, m in marker.items():
            sel = test[(test.cat == cat) & (test.tier == t)]
            ax0.scatter(sel.y_lb, sel.x_lb, s=19 if cat != "none" else 12, marker=m, c=c, edgecolors="0.2",
                        linewidths=0.45, zorder=4 if cat != "none" else 3)
    h = [Line2D([], [], ls="", marker="o", mfc=style[c][0], mec="0.2", ms=5, label=style[c][1])
         for c in ["both", "rl", "base", "none"]]
    h += [Line2D([], [], ls="", marker=marker[t], mfc="white", mec="0.2", ms=5, label=lab)
          for t, lab in [("id", "ID"), ("ood_near", "OOD-cerca"), ("ood_far", "OOD-lejos")]]
    h0, _ = ax0.get_legend_handles_labels()
    ax0.legend(handles=h0 + h, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False,
               columnspacing=1.0, handletextpad=0.3)
    ax0.set_xlim(0.30, -0.26)
    ax0.set_ylim(0.12, 0.345)
    ax0.set_title("(a) Poses de entrenamiento y resultado pareado en las 298 poses de prueba")

    # (b) Halton arriba, i.i.d. abajo
    for ax, pts, col, mk, lab, nn in [(ax1a, id_all, "#1b9e77", "o", f"(b) Prueba ID (Halton)", nn_test),
                                      (ax1b, iid_example, "#e7298a", "x", f"Uniforme i.i.d., misma zona", nn_ex)]:
        frame(ax, full=False, xlabel=(ax is ax1b))
        kw = dict(edgecolors="0.2", linewidths=0.4) if mk == "o" else dict(lw=0.9)
        ax.scatter(pts[:, 1], pts[:, 0], s=12, marker=mk, c=col, zorder=3, **kw)
        close = nn < 0.01
        ax.scatter(pts[close, 1], pts[close, 0], s=55, facecolors="none", edgecolors="#c51b7d", lw=0.7, zorder=2)
        ax.set_xlim(0.29, -0.25)
        ax.set_ylim(0.185, 0.325)
        ax.set_title(f"{lab}: {close.sum()}/{len(pts)} con vecino a < 1 cm", fontsize=7.8, loc="left")
        if ax is ax1a:
            ax.tick_params(labelbottom=False)

    # (c)
    g = grid * 1e3
    ax2.fill_between(g, lo5, hi95, color="#e7298a", alpha=0.18, lw=0, label="i.i.d., 5–95 %")
    ax2.plot(g, med50, color="#e7298a", lw=1.0, label="i.i.d., mediana")
    for d, c, lab, ls in [(nn_halton, "#66a61e", "Halton sin validar", "--"),
                          (nn_test, "#1b9e77", "Prueba ID", "-")]:
        xs = np.sort(d) * 1e3
        ax2.step(np.r_[0, xs], np.r_[0, np.arange(1, len(xs) + 1) / len(xs)], where="post", color=c, lw=1.4,
                 ls=ls, label=lab)
    ax2.set_xlim(0, 40)
    ax2.set_ylim(0, 1.0)
    ax2.set_xlabel("Distancia al vecino más cercano [mm]")
    ax2.set_ylabel("Fracción acumulada")
    ax2.grid(alpha=0.25, lw=0.5)
    ax2.legend(loc="lower right", framealpha=0.92, fontsize=6.6, handlelength=1.6)
    ax2.set_title("(c) Separación entre poses ID", fontsize=7.8)

    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_poses_halton_outcomes.{ext}", dpi=300, bbox_inches="tight")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
