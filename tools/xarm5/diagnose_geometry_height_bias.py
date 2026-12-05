#!/usr/bin/env python3
"""Diagnóstico del sesgo de altura del plano de la mesa en los objetivos geométricos (solo lectura: no escribe el sidecar).

``build_geometry_targets.py`` mide el plano de la mesa en ``link_base`` y su altura frente a ``table_z`` sale ~+23 mm. Este
script separa las causas con datos:

1. Altura del plano (RANSAC sobre la nube recortada, con ``cam_pose_base`` del sidecar) cada ``--every`` cuadros en
   ``--n-episodes`` episodios repartidos, frente a (a) la fracción del episodio y (b) la distancia cámara-plano.
2. Lo mismo en ``--n-scale-episodes`` episodios con la profundidad SIN el factor ``depth_scale_correction`` (factor 1.0).
3. Marcadores ArUco de la mesa (``DICT_4X4_50``) vistos en los cuadros finales: altura de sus píxeles (profundidad)
   contra la z de sus esquinas en ``table_markers.yaml``.
4. Escala de la trayectoria: ``depth_scale`` de los atributos de la copia congelada y comparación de la longitud del
   recorrido DROID (sin escala) con la de la odometría en vivo del crudo.

Salida: ``qc_height_bias.png/.pdf`` y ``qc_height_bias.json`` en ``--qc-dir``.

    python3 tools/xarm5/diagnose_geometry_height_bias.py --dataset datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr \\
        --sidecar datasets/demonstrations_real_v8_xarm5_2026-11-27_geom.zarr.tmp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "xarm5"))
import build_geometry_targets as G  # noqa: E402


def frame_pairs(ctx, folder: Path, stamps: np.ndarray):
    """Cuadro del zarr -> (ruta de profundidad o None). Mismo emparejado que ``process_episode``."""
    rgb = G.read_list(folder / "rgb.txt")
    rgb_t = np.array([float(r[0]) for r in rgb])
    assoc = G.read_list(folder / "associations.txt")
    assoc_t = np.array([float(r[0]) for r in assoc])
    j = np.clip(np.searchsorted(rgb_t, stamps), 1, len(rgb_t) - 1)
    j = np.where(np.abs(rgb_t[j - 1] - stamps) <= np.abs(rgb_t[j] - stamps), j - 1, j)
    k = np.clip(np.searchsorted(assoc_t, rgb_t[j]), 1, len(assoc_t) - 1)
    k = np.where(np.abs(assoc_t[k - 1] - rgb_t[j]) <= np.abs(assoc_t[k] - rgb_t[j]), k - 1, k)
    ok = np.abs(assoc_t[k] - rgb_t[j]) <= 1e-4
    return [folder / assoc[k[i]][3] if ok[i] else None for i in range(len(stamps))]


def load_depth_batch(paths, size, factor, scale):
    import cv2
    import torch
    d = np.stack([np.zeros((size, size), np.uint16) if p is None else
                  G.depth_to_grid(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), size) for p in paths]).astype(np.float32)
    return torch.as_tensor(d) * (factor / scale)


def plane_series(ctx, src, sc, key, ep_idx, factor, every, device):
    """Altura del plano y distancia cámara-plano por cuadro (cada ``every``). Devuelve dict de arrays."""
    import torch
    g = ctx.g
    size = int(g["image_size"])
    e = src[key]
    raw = e.attrs["raw_episode"]
    folder = Path(ctx.cache) / raw
    calib = json.loads((folder / "calib.json").read_text())
    intr = G.scaled_intrinsics(calib["K"], int(calib["width"]), int(calib["height"]), size)
    t_len = e["state"].shape[0]
    idx = np.arange(0, t_len, every)
    paths = frame_pairs(ctx, folder, np.asarray(e["image_stamp"], dtype=np.float64)[idx])
    poses = np.asarray(sc[key]["cam_pose_base"], dtype=np.float64)[idx]
    h, dist, inl, fr = [], [], [], []
    bs = int(g["gpu_batch_frames"])
    for s0 in range(0, len(idx), bs):
        sl = slice(s0, s0 + bs)
        depth = load_depth_batch(paths[sl], size, factor, float(calib["depth_scale"])).to(device)
        r = G.compute_targets(depth, poses[sl], intr, g, ctx.box, ep_idx, int(idx[s0]), device)
        c, n = r["plane_centroid_base"], r["plane_normal_base"]
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        cam = poses[sl][:, :3, 3]
        ok = r["plane_found"] & (r["plane_inliers"] >= 300) & (np.array([p is not None for p in paths[sl]]))
        h.append(np.where(ok, c[:, 2] - ctx.table_z, np.nan))
        dist.append(np.where(ok, np.abs(np.einsum("bi,bi->b", n, cam - c)), np.nan))
        inl.append(r["plane_inliers"])
        fr.append(idx[sl] / max(1, t_len - 1))
    return {"h": np.concatenate(h), "dist": np.concatenate(dist), "frac": np.concatenate(fr),
            "inliers": np.concatenate(inl)}


def marker_heights(ctx, src, sc, key, device):
    """Altura (depth) de los píxeles de cada ArUco visto en el último 40 % del episodio vs su z en table_markers.yaml."""
    import cv2
    import torch
    size = int(ctx.g["image_size"])
    e = src[key]
    folder = Path(ctx.cache) / e.attrs["raw_episode"]
    calib = json.loads((folder / "calib.json").read_text())
    intr = G.scaled_intrinsics(calib["K"], int(calib["width"]), int(calib["height"]), size)
    t_len = e["state"].shape[0]
    idx = np.arange(int(0.6 * t_len), t_len, 5)
    paths = frame_pairs(ctx, folder, np.asarray(e["image_stamp"], dtype=np.float64)[idx])
    poses = np.asarray(sc[key]["cam_pose_base"], dtype=np.float64)
    d_ = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
    out = []
    z_yaml = {int(k): float(np.mean([c[2] for c in v])) for k, v in ctx.markers["corners_base_m"].items()}
    for i, p in zip(idx, paths):
        if p is None:
            continue
        gray = cv2.cvtColor(np.asarray(e["image"][i]), cv2.COLOR_RGB2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, d_)
        if ids is None:
            continue
        depth = load_depth_batch([p], size, ctx.depth_corr, float(calib["depth_scale"]))
        pts, valid = G.backproject(depth, intr)
        pts = pts[0].numpy()
        T = poses[i]
        zb = (pts @ T[:3, :3].T + T[:3, 3])[:, 2]
        for c, mid in zip(corners, ids.ravel()):
            if int(mid) not in z_yaml:
                continue
            quad = c.reshape(4, 2)
            cen = quad.mean(0)
            mask = np.zeros((size, size), np.uint8)
            cv2.fillConvexPoly(mask, (cen + 0.6 * (quad - cen)).astype(np.int32), 1)
            sel = mask.ravel().astype(bool) & valid[0].numpy()
            if sel.sum() < 20:
                continue
            out.append({"episode": key, "frame": int(i), "id": int(mid), "n_px": int(sel.sum()),
                        "dz_mm": float((np.median(zb[sel]) - z_yaml[int(mid)]) * 1000),
                        "cam_dist_m": float(np.median(pts[sel][:, 2]))})
    return out


def summarize(h, frac, dist):
    ok = np.isfinite(h)
    out = {}
    for name, lo, hi in (("start", 0.0, 0.1), ("middle", 0.45, 0.55), ("end", 0.9, 1.01)):
        m = ok & (frac >= lo) & (frac < hi)
        out[name] = {"median_mm": float(np.median(h[m]) * 1000) if m.any() else None, "n": int(m.sum()),
                     "median_dist_m": float(np.median(dist[m])) if m.any() else None}
    if ok.sum() > 2:
        b, a = np.polyfit(dist[ok], h[ok] * 1000, 1)
        out["fit_height_mm_vs_dist_m"] = {"slope_mm_per_m": float(b), "intercept_mm": float(a)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--sidecar", required=True, help="sidecar con cam_pose_base (solo lectura)")
    ap.add_argument("--frames-cache", default=str(G.DEFAULT_CACHE))
    ap.add_argument("--params", default=str(G.DEFAULT_PARAMS))
    ap.add_argument("--alignment", default=str(G.DEFAULT_ALIGNMENT))
    ap.add_argument("--table-markers", default=str(G.DEFAULT_MARKERS))
    ap.add_argument("--home-params", default=str(G.DEFAULT_HOME))
    ap.add_argument("--bridge-params", default=str(REPO / "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml"))
    ap.add_argument("--raw-dataset", default="")
    ap.add_argument("--droid-dir", default=str(REPO / "experiments/v8_validation/demonstrations_real_v8/droid"))
    ap.add_argument("--start-poses",
                    default=str(REPO / "experiments/v8_validation/demonstrations_real_v8/start_poses.json"))
    ap.add_argument("--n-episodes", type=int, default=40)
    ap.add_argument("--n-scale-episodes", type=int, default=5)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--qc-dir", default=str(G.DEFAULT_QC))
    a = ap.parse_args(argv)
    a.out = a.sidecar.rstrip("/").removesuffix(".tmp")           # solo para Context (ruta .tmp = sidecar)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import zarr
    ctx = G.Context(a)
    src = zarr.open_group(ctx.dataset, mode="r")
    sc = zarr.open_group(a.sidecar, mode="r")
    keys = sorted(src.group_keys(), key=lambda k: int(k.split("_")[1]))
    sel = [keys[i] for i in np.unique(np.linspace(0, len(keys) - 1, a.n_episodes).round().astype(int))]
    scale_sel = sel[:: max(1, len(sel) // a.n_scale_episodes)][: a.n_scale_episodes]
    stem = Path(a.dataset).stem
    res = {}
    for factor, eps in ((ctx.depth_corr, sel), (1.0, scale_sel)):
        ser = [plane_series(ctx, src, sc, k, int(k.split("_")[1]), factor, a.every, a.device) for k in eps]
        res[factor] = {"eps": eps, "ser": ser}
        print(f"factor {factor}: {len(eps)} episodios", flush=True)

    def cat(ser, key):
        return np.concatenate([s[key] for s in ser])
    out = {"episodes": sel, "scale_episodes": scale_sel, "table_z_m": ctx.table_z, "depth_corr": ctx.depth_corr}
    s_main = res[ctx.depth_corr]["ser"]
    out["depth_factor_%g" % ctx.depth_corr] = summarize(cat(s_main, "h"), cat(s_main, "frac"), cat(s_main, "dist"))
    per_ep = [summarize(s["h"], s["frac"], s["dist"]) for s in s_main]
    out["per_episode_start_median_mm"] = float(np.nanmedian([p["start"]["median_mm"] for p in per_ep
                                                              if p["start"]["median_mm"] is not None]))
    out["per_episode_end_median_mm"] = float(np.nanmedian([p["end"]["median_mm"] for p in per_ep
                                                            if p["end"]["median_mm"] is not None]))
    out["per_episode_slope_mm_per_m_median"] = float(np.nanmedian([p["fit_height_mm_vs_dist_m"]["slope_mm_per_m"]
                                                                    for p in per_ep if "fit_height_mm_vs_dist_m" in p]))
    # los mismos episodios con y sin el factor
    sc_ser = res[1.0]["ser"]
    base_same = [s_main[sel.index(k)] for k in scale_sel]
    out["same_episodes_factor_%g" % ctx.depth_corr] = summarize(cat(base_same, "h"), cat(base_same, "frac"),
                                                                 cat(base_same, "dist"))
    out["same_episodes_factor_1"] = summarize(cat(sc_ser, "h"), cat(sc_ser, "frac"), cat(sc_ser, "dist"))
    # marcadores
    mk = []
    for k in sel:
        mk += marker_heights(ctx, src, sc, k, a.device)
    dz = np.array([m["dz_mm"] for m in mk])
    out["markers"] = {"n_detections": len(mk), "episodes_with_marker": len({m["episode"] for m in mk}),
                      "dz_mm_median": float(np.median(dz)) if len(dz) else None,
                      "dz_mm_p10_p90": [float(np.percentile(dz, 10)), float(np.percentile(dz, 90))] if len(dz) else None,
                      "cam_dist_median_m": float(np.median([m["cam_dist_m"] for m in mk])) if mk else None}
    # escala de la trayectoria
    raw = zarr.open_group(str(REPO / src[sel[0]].attrs["raw_dataset"]), mode="r")
    import build_dataset_from_bags as B
    ratios, scales = [], set()
    for k in sel:
        at = dict(src[k].attrs)
        scales.add(float(at["depth_scale"]))
        rk = at["raw_episode"]
        ts = np.asarray(raw[rk]["timestamp"], dtype=np.float64)
        t_d, p_d, q_d = B.load_tum(Path(ctx.droid_dir) / f"{rk}.tum")
        calib = json.loads((Path(ctx.cache) / rk / "calib.json").read_text())
        xyz, _, _ = B.build_episode(ts, t_d, p_d, q_d, np.asarray(calib["T_link_opt"]), 1.0, ctx.pr["init_s"],
                                    ctx.pr["ref_end_after_start_s"])
        live = np.asarray(raw[rk]["state"], dtype=np.float64)[:, :3]
        ld = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
        ll = np.linalg.norm(np.diff(live, axis=0), axis=1).sum()
        ratios.append(float(ld / ll) if ll > 0 else np.nan)
    out["trajectory_scale"] = {"depth_scale_attr_values": sorted(scales),
                               "droid_over_live_path_length_median": float(np.nanmedian(ratios)),
                               "droid_over_live_path_length_p10_p90": [float(np.nanpercentile(ratios, 10)),
                                                                        float(np.nanpercentile(ratios, 90))],
                               "note": "el crudo no guarda la escala de la trayectoria DROID; el factor es el de los "
                                       "atributos (build_dataset_from_bags --depth-scale)"}
    # figura
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    for s in s_main:
        axs[0, 0].plot(s["frac"], s["h"] * 1000, color="tab:blue", alpha=0.15, lw=0.8)
        axs[0, 1].scatter(s["dist"], s["h"] * 1000, s=2, color="tab:blue", alpha=0.25)
    fr, hh, dd = cat(s_main, "frac"), cat(s_main, "h") * 1000, cat(s_main, "dist")
    bins = np.linspace(0, 1, 21)
    med = [np.nanmedian(hh[(fr >= b0) & (fr < b1 + 1e-9)]) for b0, b1 in zip(bins[:-1], bins[1:])]
    axs[0, 0].plot((bins[:-1] + bins[1:]) / 2, med, "k-o", ms=4, label="median (all episodes)")
    axs[0, 0].axhline(0, color="g", lw=1)
    axs[0, 0].set(title=f"{stem}: table-plane height error vs episode fraction", xlabel="episode fraction",
                  ylabel="plane z - table_z (mm)", ylim=(-30, 90))
    axs[0, 0].legend()
    fit = out["depth_factor_%g" % ctx.depth_corr].get("fit_height_mm_vs_dist_m")
    if fit:
        x = np.linspace(np.nanmin(dd), np.nanmax(dd), 10)
        axs[0, 1].plot(x, fit["slope_mm_per_m"] * x + fit["intercept_mm"], "k-",
                       label=f"fit: {fit['slope_mm_per_m']:.1f} mm/m x + {fit['intercept_mm']:.1f} mm")
    axs[0, 1].axhline(0, color="g", lw=1)
    axs[0, 1].set(title="height error vs camera-plane distance", xlabel="camera-plane distance (m)",
                  ylabel="plane z - table_z (mm)", ylim=(-30, 90))
    axs[0, 1].legend()
    for lab, ser, c in ((f"factor {ctx.depth_corr:g}", base_same, "tab:blue"), ("factor 1.0", sc_ser, "tab:orange")):
        axs[1, 0].scatter(cat(ser, "dist"), cat(ser, "h") * 1000, s=3, alpha=0.4, color=c, label=lab)
    axs[1, 0].axhline(0, color="g", lw=1)
    axs[1, 0].set(title=f"depth scale factor ({len(scale_sel)} episodes)", xlabel="camera-plane distance (m)",
                  ylabel="plane z - table_z (mm)", ylim=(-30, 90))
    axs[1, 0].legend()
    if mk:
        axs[1, 1].scatter([m["cam_dist_m"] for m in mk], dz, s=8, color="tab:red")
        axs[1, 1].axhline(0, color="g", lw=1)
    axs[1, 1].set(title=f"ArUco height (depth) - table_markers.yaml z ({len(mk)} detections)",
                  xlabel="camera-marker distance (m)", ylabel="mm")
    qc = Path(a.qc_dir)
    qc.mkdir(parents=True, exist_ok=True)
    fig.savefig(qc / "qc_height_bias.png", dpi=300, bbox_inches="tight")
    fig.savefig(qc / "qc_height_bias.pdf", bbox_inches="tight")
    (qc / "qc_height_bias.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
