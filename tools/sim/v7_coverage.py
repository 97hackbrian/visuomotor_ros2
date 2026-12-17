#!/usr/bin/env python3
"""Cobertura de los agarres de las demostraciones v7 (sin ROS).

Lee un zarr de demostraciones (grupos ``episode_N`` con ``state`` [T,8] y ``action`` [T,9]) donde solo existen
los trozos de cada ``--stride`` cuadros y el último (copia parcial). Por episodio toma el primer cuadro leído con
``action[7] <= --close-thresh`` (cierre de pinza) y registra la pose de la brida en link_base, el yaw de la garra,
la posición inicial y final y el largo. Con la garra vertical el TCP queda ``--tcp-offset`` bajo la brida.

Uso:
    python3 tools/sim/v7_coverage.py [--zarr datasets/_tmp_v7_done_fixed_stride10.zarr]
        [--source-name demonstrations_v7_done_fixed.zarr] [--out-dir experiments/rl_sim_v2/v7_coverage]
"""
import argparse
import csv
import json
import os
import re
import sys
from typing import Dict, List, Optional

import numpy as np


def gripper_yaw_from_quat(q: np.ndarray) -> float:
    """Yaw de la garra: atan2 de la componente y y x del eje x de la garra (columna 0 de R) en link_base."""
    x, y, z, w = [float(v) for v in q]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    return float(np.arctan2(r10, r00))


def read_episode(grp, stride: int) -> Optional[Dict[str, np.ndarray]]:
    """Lee solo las filas existentes (cada ``stride`` y la última) de ``state`` y ``action`` de un episodio."""
    t = int(grp["state"].shape[0])
    if t == 0:
        return None
    idx = sorted(set(range(0, t, stride)) | {t - 1})
    st = np.asarray(grp["state"].get_orthogonal_selection((idx, slice(None))), dtype=np.float64)
    ac = np.asarray(grp["action"].get_orthogonal_selection((idx, slice(None))), dtype=np.float64)
    return {"idx": np.asarray(idx), "state": st, "action": ac, "length": t}


def episode_grasp_row(name: str, ep: Dict[str, np.ndarray], close_thresh: float, tcp_offset: float) -> Dict:
    """Fila de resumen de un episodio (cierre de pinza, inicio, fin). ``grasp_found`` False si nunca cierra."""
    st, ac, idx = ep["state"], ep["action"], ep["idx"]
    closed = np.where(ac[:, 7] <= close_thresh)[0]
    row = {"episode": name, "length": ep["length"], "n_read": len(idx),
           "start_x": st[0, 0], "start_y": st[0, 1], "start_z": st[0, 2],
           "end_x": st[-1, 0], "end_y": st[-1, 1], "end_z": st[-1, 2]}
    if len(closed) == 0:
        row.update(grasp_found=False)
        return row
    k = int(closed[0])
    q = st[k, 3:7]
    row.update(grasp_found=True, grasp_index=int(idx[k]),
               flange_x=st[k, 0], flange_y=st[k, 1], flange_z=st[k, 2],
               tcp_z=st[k, 2] - tcp_offset,
               qx=q[0], qy=q[1], qz=q[2], qw=q[3], yaw=gripper_yaw_from_quat(q))
    return row


def convex_hull_xy(points: np.ndarray) -> np.ndarray:
    """Vértices (antihorario) del casco convexo de puntos xy; vacío si hay menos de 3 puntos."""
    pts = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)
    if len(pts) < 3:
        return pts
    from scipy.spatial import ConvexHull, QhullError
    try:
        return pts[ConvexHull(pts).vertices]
    except QhullError:  # puntos colineales: no hay casco de área
        return pts


def summarize(rows: List[Dict], source_name: str, stride: int, close_thresh: float, tcp_offset: float,
              yaw_bins: int = 12) -> Dict:
    """Rangos, percentiles, casco convexo xy e histograma de yaw de los agarres."""
    g = [r for r in rows if r.get("grasp_found")]
    out = {"source_dataset": source_name, "stride": stride, "close_threshold": close_thresh,
           "tcp_offset_m": tcp_offset, "n_episodes": len(rows), "n_with_grasp": len(g)}
    if not g:
        return out
    pct = (0, 5, 25, 50, 75, 95, 100)
    for key in ("flange_x", "flange_y", "flange_z", "tcp_z", "yaw", "start_x", "start_y", "start_z",
                "end_x", "end_y", "end_z", "length"):
        v = np.array([r[key] for r in g if key in r], dtype=float)
        out[key] = {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
                    "percentiles": {str(p): float(np.percentile(v, p)) for p in pct}}
    xy = np.array([[r["flange_x"], r["flange_y"]] for r in g])
    hull = convex_hull_xy(xy)
    out["hull_xy_link_base"] = hull.tolist()
    if len(hull) >= 3:
        x, y = hull[:, 0], hull[:, 1]
        out["hull_area_m2"] = float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    yaw = np.array([r["yaw"] for r in g])
    h, e = np.histogram(yaw, bins=yaw_bins, range=(-np.pi, np.pi))
    out["yaw_hist"] = {"counts": h.tolist(), "edges": e.tolist()}
    return out


def plot(rows: List[Dict], cov: Dict, path_base: str, title_name: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = [r for r in rows if r.get("grasp_found")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    xy = np.array([[r["flange_x"], r["flange_y"]] for r in g])
    yaw = np.array([r["yaw"] for r in g])
    sc = ax[0].scatter(xy[:, 0], xy[:, 1], c=yaw, cmap="twilight", s=14, vmin=-np.pi, vmax=np.pi)
    hull = np.array(cov.get("hull_xy_link_base", []))
    if len(hull) >= 3:
        hc = np.vstack([hull, hull[:1]])
        ax[0].plot(hc[:, 0], hc[:, 1], "k-", lw=1.2, label="Convex hull")
    ax[0].plot(0, 0, "r+", ms=10, label="link_base origin")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x in link_base [m]")
    ax[0].set_ylabel("y in link_base [m]")
    ax[0].set_title(f"Grasp points (gripper close), n={len(g)}\n{title_name}")
    ax[0].legend(loc="best", fontsize=8)
    fig.colorbar(sc, ax=ax[0], label="Gripper yaw [rad]")
    ax[1].hist(yaw, bins=cov["yaw_hist"]["edges"], color="tab:blue", edgecolor="k")
    ax[1].set_xlabel("Gripper yaw at close [rad]")
    ax[1].set_ylabel("Episodes")
    ax[1].set_title("Gripper yaw histogram")
    fig.tight_layout()
    fig.savefig(path_base + ".png", dpi=300)
    fig.savefig(path_base + ".pdf")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zarr", default="datasets/_tmp_v7_done_fixed_stride10.zarr")
    ap.add_argument("--source-name", default="demonstrations_v7_done_fixed.zarr",
                    help="Nombre del dataset fuente (títulos y JSON).")
    ap.add_argument("--out-dir", default="experiments/rl_sim_v2/v7_coverage")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--close-thresh", type=float, default=-0.005)
    ap.add_argument("--tcp-offset", type=float, default=0.079)
    a = ap.parse_args(argv)

    import zarr
    root = zarr.open(a.zarr, mode="r")
    names = sorted((k for k in root.group_keys() if re.fullmatch(r"episode_\d+", k)),
                   key=lambda s: int(s.split("_")[1]))
    rows = []
    for n in names:
        ep = read_episode(root[n], a.stride)
        if ep is not None:
            rows.append(episode_grasp_row(n, ep, a.close_thresh, a.tcp_offset))
    os.makedirs(a.out_dir, exist_ok=True)
    cols = ["episode", "length", "n_read", "grasp_found", "grasp_index", "flange_x", "flange_y", "flange_z",
            "tcp_z", "qx", "qy", "qz", "qw", "yaw", "start_x", "start_y", "start_z", "end_x", "end_y", "end_z"]
    with open(os.path.join(a.out_dir, "v7_grasp_points.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    cov = summarize(rows, a.source_name, a.stride, a.close_thresh, a.tcp_offset)
    with open(os.path.join(a.out_dir, "coverage.json"), "w") as f:
        json.dump(cov, f, indent=2)
    if cov.get("n_with_grasp"):
        plot(rows, cov, os.path.join(a.out_dir, "v7_coverage"), a.source_name)
    print(f"episodios={cov['n_episodes']} con_agarre={cov['n_with_grasp']} -> {a.out_dir}")
    if cov.get("n_with_grasp"):
        for k in ("flange_x", "flange_y", "flange_z", "tcp_z"):
            print(f"  {k}: min {cov[k]['min']:.3f} p50 {cov[k]['percentiles']['50']:.3f} max {cov[k]['max']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
