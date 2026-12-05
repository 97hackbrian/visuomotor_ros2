#!/usr/bin/env python3
"""Desfase profundidad-color en los marcadores ArUco de la mesa, SIN poses de DROID ni del robot (marco óptico).

Para cada cuadro de la caché a 640x480 (``datasets/vio_frames/<crudo>/<episode>/``) donde se vean los ArUco de la mesa
(``table_markers.yaml``):

1. ``solvePnP`` (``SOLVEPNP_IPPE_SQUARE``) por marcador con el lado medido y K de ``calib.json`` (D = 0): ``d_pnp`` = z
   del centro del marcador en el marco óptico del color, normal del marcador y error de reproyección (> 1 px se descarta).
2. Plano ajustado a la profundidad alineada al color sobre el cuadrilátero reducido al 60 % (píxeles con profundidad
   válida), con factor de escala 1.0 y ``depth_scale_correction`` por separado. ``d_depth`` = z de ese plano en el rayo
   del centro del marcador; ``ang`` = ángulo entre la normal del plano de profundidad y la del PnP.
3. Sensibilidad: el mismo PnP con la K escalada a 256 sobre la imagen del zarr, comparado con el de 640.

Salida: ``qc_depth_vs_pnp.png/.pdf`` y ``qc_depth_vs_pnp.json`` en ``--qc-dir``. Solo CPU y solo lectura.

    python3 tools/xarm5/diagnose_depth_vs_pnp.py --dataset datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "xarm5"))
import build_geometry_targets as G  # noqa: E402

BINS = [(0.2, 0.3), (0.3, 0.45), (0.45, 0.6), (0.6, 9.0)]
_CFG: dict = {}


def _detector():
    import cv2
    p = cv2.aruco.DetectorParameters_create()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50), p


def pnp_markers(gray, K, sides, dictionary, params, max_reproj_px):
    """{id: dict(d_pnp, n (normal hacia la cámara), t, quad, uc, vc)} de los marcadores con error de reproyección bajo."""
    import cv2
    corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    out = {}
    if ids is None:
        return out
    for c, mid in zip(corners, ids.ravel()):
        mid = int(mid)
        if mid not in sides:
            continue
        h = sides[mid] / 2.0
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
        quad = c.reshape(4, 2).astype(np.float64)
        ok, rv, tv = cv2.solvePnP(obj, quad, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj, rv, tv, K, None)
        err = float(np.linalg.norm(proj.reshape(4, 2) - quad, axis=1).max())
        if err > max_reproj_px:
            continue
        R, _ = cv2.Rodrigues(rv)
        n = R[:, 2]
        if n @ tv.ravel() > 0:                       # normal hacia la cámara
            n = -n
        cen, _ = cv2.projectPoints(np.zeros((1, 3)), rv, tv, K, None)
        out[mid] = {"d_pnp": float(tv[2, 0]), "n": n, "t": tv.ravel(), "quad": quad, "reproj_px": err,
                    "uc": float(cen[0, 0, 0]), "vc": float(cen[0, 0, 1])}
    return out


def depth_plane(depth_m, K, quad, shrink=0.6, cmin=0.12, cmax=1.0):
    """Plano (n, h) con n·x = h, n hacia la cámara, ajustado a la profundidad en el cuadrilátero reducido; o None."""
    import cv2
    hh, ww = depth_m.shape
    cen = quad.mean(0)
    mask = np.zeros((hh, ww), np.uint8)
    cv2.fillConvexPoly(mask, (cen + shrink * (quad - cen)).round().astype(np.int32), 1)
    vv, uu = np.nonzero(mask & (depth_m >= cmin) & (depth_m <= cmax))
    if len(uu) < 100:
        return None
    z = depth_m[vv, uu].astype(np.float64)
    p = np.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], 1)
    for _ in range(3):                                # ajuste con recorte de atípicos (5 mm)
        c = p.mean(0)
        n = np.linalg.svd(p - c, full_matrices=False)[2][2]
        res = (p - c) @ n
        keep = np.abs(res) < 0.005
        if keep.sum() < 100 or keep.all():
            break
        p = p[keep]
    c = p.mean(0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][2]
    if n @ c > 0:
        n = -n
    return n, float(n @ c), int(len(p))


def z_on_ray(n, h, K, uc, vc):
    """z del punto del plano ``n·x = h`` sobre el rayo por el píxel (uc, vc)."""
    d = np.array([(uc - K[0, 2]) / K[0, 0], (vc - K[1, 2]) / K[1, 1], 1.0])
    return float(h / (n @ d))


def process_episode(job):
    import cv2
    cv2.setNumThreads(1)
    raw, zkey, sens = job
    cfg = _CFG
    folder = Path(cfg["cache"]) / raw
    calib = json.loads((folder / "calib.json").read_text())
    K = np.array(calib["K"], np.float64).reshape(3, 3)
    scale = float(calib["depth_scale"])
    dictionary, params = _detector()
    assoc = G.read_list(folder / "associations.txt")
    rows, by_stamp = [], {}
    for line in assoc:
        gray = cv2.imread(str(folder / line[1]), cv2.IMREAD_GRAYSCALE)
        det = pnp_markers(gray, K, cfg["sides"], dictionary, params, cfg["max_reproj_px"])
        if not det:
            continue
        depth = cv2.imread(str(folder / line[3]), cv2.IMREAD_UNCHANGED).astype(np.float64) / scale
        for mid, m in det.items():
            row = {"episode": raw, "id": mid, "d_pnp": m["d_pnp"], "reproj_px": m["reproj_px"],
                   "t_rgb": float(line[0])}
            for f in cfg["factors"]:
                pl = depth_plane(depth * f, K, m["quad"])
                if pl is None:
                    row[f"d_depth_{f}"] = np.nan
                    row[f"ang_{f}"] = np.nan
                    continue
                n, h, npx = pl
                row[f"d_depth_{f}"] = z_on_ray(n, h, K, m["uc"], m["vc"])
                row[f"ang_{f}"] = float(np.degrees(np.arccos(min(1.0, abs(n @ m["n"])))))
                row["n_px"] = npx
            rows.append(row)
            by_stamp[(float(line[0]), mid)] = m["d_pnp"]
    sens_rows = []
    if sens:                                          # mismo PnP con la K de 256 sobre la imagen del zarr
        import zarr
        e = zarr.open_group(cfg["dataset"], mode="r")[zkey]
        size = int(cfg["size"])
        K256 = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 1.0]])
        fx, fy, cx, cy = G.scaled_intrinsics(calib["K"], int(calib["width"]), int(calib["height"]), size)
        K256[0, 0], K256[1, 1], K256[0, 2], K256[1, 2] = fx, fy, cx, cy
        stamps = np.asarray(e["image_stamp"], np.float64)
        for i in range(0, len(stamps), 5):
            gray = cv2.cvtColor(np.asarray(e["image"][i]), cv2.COLOR_RGB2GRAY)
            det = pnp_markers(gray, K256, cfg["sides"], dictionary, params, cfg["max_reproj_px"] * 2)
            for mid, m in det.items():
                ref = by_stamp.get((float(stamps[i]), mid))
                if ref is None:                       # el sello del zarr coincide con rgb.txt a ~1e-7 s
                    near = [v for (t, k), v in by_stamp.items() if k == mid and abs(t - stamps[i]) < 1e-4]
                    ref = near[0] if near else None
                if ref is not None:
                    sens_rows.append({"episode": raw, "id": mid, "d256_minus_d640_mm": (m["d_pnp"] - ref) * 1000,
                                      "d_pnp": ref})
    return rows, sens_rows


def stats_mm(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {"median": float(np.median(x)), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)),
            "n": int(len(x))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--frames-cache", default=str(G.DEFAULT_CACHE))
    ap.add_argument("--table-markers", default=str(G.DEFAULT_MARKERS))
    ap.add_argument("--fraction", type=float, default=0.4, help="fracción de episodios (repartidos) a recorrer")
    ap.add_argument("--n-sens-episodes", type=int, default=10)
    ap.add_argument("--max-reproj-px", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--qc-dir", default=str(G.DEFAULT_QC))
    a = ap.parse_args(argv)
    t0 = time.time()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import zarr
    mk = yaml.safe_load(Path(a.table_markers).read_text())["table_markers"]
    corr = float(mk["depth_scale_correction"])
    src = zarr.open_group(a.dataset, mode="r")
    keys = sorted(src.group_keys(), key=lambda k: int(k.split("_")[1]))
    n = max(1, int(round(a.fraction * len(keys))))
    sel = [keys[i] for i in np.unique(np.linspace(0, len(keys) - 1, n).round().astype(int))]
    sens_set = set(sel[:: max(1, len(sel) // a.n_sens_episodes)][: a.n_sens_episodes])
    _CFG.update({"cache": str(Path(a.frames_cache).resolve()), "sides": {int(k): float(v) for k, v in
                                                                         mk["side_length_m"].items()},
                 "max_reproj_px": a.max_reproj_px, "factors": [1.0, corr], "dataset": str(Path(a.dataset).resolve()),
                 "size": 256})
    jobs = [(src[k].attrs["raw_episode"], k, k in sens_set) for k in sel]
    rows, sens = [], []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (r, s) in enumerate(ex.map(process_episode, jobs), 1):
            rows += r
            sens += s
            print(f"[{i}/{len(jobs)}] {jobs[i - 1][0]} detecciones acumuladas {len(rows)} ({time.time() - t0:.0f} s)",
                  flush=True)
    dpnp = np.array([r["d_pnp"] for r in rows])
    out = {"command": " ".join(sys.argv), "episodes_scanned": len(sel), "episodes_with_detections":
           len({r["episode"] for r in rows}), "detections": len(rows), "max_reproj_px": a.max_reproj_px,
           "factors": [1.0, corr]}
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for f, col in ((1.0, "tab:orange"), (corr, "tab:blue")):
        diff = (np.array([r[f"d_depth_{f}"] for r in rows]) - dpnp) * 1000
        ang = np.array([r[f"ang_{f}"] for r in rows])
        ok = np.isfinite(diff)
        entry = {"d_depth_minus_d_pnp_mm": stats_mm(diff), "angle_between_normals_deg": stats_mm(ang), "by_distance": {}}
        for lo, hi in BINS:
            m = (dpnp >= lo) & (dpnp < hi)
            entry["by_distance"][f"{lo}-{hi if hi < 9 else 'inf'}"] = {"diff_mm": stats_mm(diff[m]),
                                                                       "angle_deg": stats_mm(ang[m])}
        if ok.sum() > 2:
            b, a0 = np.polyfit(dpnp[ok], np.array([r[f"d_depth_{f}"] for r in rows])[ok], 1)
            entry["fit_d_depth_vs_d_pnp"] = {"slope": float(b), "intercept_mm": float(a0 * 1000)}
        out[f"factor_{f:g}"] = entry
        ax[0].scatter(dpnp[ok], diff[ok], s=1, alpha=0.08, color=col)
        edges = np.arange(0.2, dpnp.max() + 0.05, 0.05)
        c, m50, p10, p90 = [], [], [], []
        for e0, e1 in zip(edges[:-1], edges[1:]):
            m = ok & (dpnp >= e0) & (dpnp < e1)
            if m.sum() >= 15:
                c.append((e0 + e1) / 2)
                m50.append(np.median(diff[m]))
                p10.append(np.percentile(diff[m], 10))
                p90.append(np.percentile(diff[m], 90))
        ax[0].plot(c, m50, "-o", color=col, label=f"depth x {f:g}: median")
        ax[0].fill_between(c, p10, p90, color=col, alpha=0.2)
        ax[1].plot(c, [0] * len(c), alpha=0)
    ax[0].axhline(0, color="g", lw=1)
    ax[0].set(title=f"{Path(a.dataset).stem}: d_depth - d_pnp on table ArUco ({len(rows)} detections)",
              xlabel="d_pnp (m)", ylabel="d_depth - d_pnp (mm)", ylim=(-60, 60))
    ax[0].legend()
    ang1 = np.array([r["ang_1.0"] for r in rows])
    ax[1].hist(ang1[np.isfinite(ang1)], bins=60, color="tab:gray")
    ax[1].set(title="angle between depth-plane and PnP normals", xlabel="deg", ylabel="detections")
    Path(a.qc_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(a.qc_dir) / "qc_depth_vs_pnp.png", dpi=300, bbox_inches="tight")
    fig.savefig(Path(a.qc_dir) / "qc_depth_vs_pnp.pdf", bbox_inches="tight")
    plt.close(fig)
    sm = np.array([s["d256_minus_d640_mm"] for s in sens])
    out["sensitivity_k256_vs_k640"] = {"episodes": len(sens_set), "d256_minus_d640_mm": stats_mm(sm),
                                       "abs_p90_mm": float(np.percentile(np.abs(sm), 90)) if len(sm) else None}
    out["elapsed_s"] = time.time() - t0
    Path(a.qc_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.qc_dir) / "qc_depth_vs_pnp.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
