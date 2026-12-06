#!/usr/bin/env python3
"""Compara dos lotes geométricos (sidecars) sobre los mismos episodios, en el marco ``link_base``.

Sirve para cuantificar la diferencia entre el lote de v8 hecho desde la caché de cuadros (profundidad muestreada en el
centro del píxel) y el hecho desde el dataset único (``--from-dataset``, profundidad reducida con ``cv2.INTER_NEAREST``).
Como los píxeles elegidos por el FPS pueden diferir, se compara con la distancia de Chamfer entre las nubes de cada
cuadro (media de la distancia al vecino más cercano, en ambos sentidos), más las diferencias de conteos y del plano.

    python3 tools/xarm5/compare_geometry_sidecars.py --a <lote A>.zarr --b <lote B>.zarr --pairs episode_0:episode_0,...
"""
import argparse
import json

import numpy as np
import zarr
from scipy.spatial import cKDTree


def to_base(e, t, name, valid):
    T = np.asarray(e["cam_pose_base"][t], dtype=np.float64)
    return np.asarray(e[name][t])[np.asarray(e[valid][t])].astype(np.float64) @ T[:3, :3].T + T[:3, 3]


def chamfer(p, q):
    if len(p) == 0 or len(q) == 0:
        return float("nan")
    return 0.5 * (cKDTree(q).query(p)[0].mean() + cKDTree(p).query(q)[0].mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--pairs", required=True, help="episodio_A:episodio_B,... (mismos cuadros)")
    ap.add_argument("--stride", type=int, default=5, help="cada cuántos cuadros comparar")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    ga, gb = zarr.open_group(a.a, mode="r"), zarr.open_group(a.b, mode="r")
    res = {"pairs": {}}
    all_c, all_f, all_pose = [], [], []
    for pr in a.pairs.split(","):
        ka, kb = pr.split(":")
        ea, eb = ga[ka], gb[kb]
        t_len = ea["points"].shape[0]
        assert eb["points"].shape[0] == t_len, f"{pr}: T distinto"
        pose = float(np.abs(np.asarray(ea["cam_pose_base"]) - np.asarray(eb["cam_pose_base"])).max())
        cs, fs = [], []
        for t in range(0, t_len, a.stride):
            cs.append(chamfer(to_base(ea, t, "points", "points_valid"), to_base(eb, t, "points", "points_valid")))
            fs.append(chamfer(to_base(ea, t, "fg_points", "fg_valid"), to_base(eb, t, "fg_points", "fg_valid")))
        cs, fs = np.array(cs), np.array(fs)
        res["pairs"][pr] = {"frames": int(len(cs)), "cam_pose_max_abs_diff": pose,
                            "chamfer_full_mm_median_p95": [1000 * float(np.nanmedian(cs)), 1000 * float(np.nanpercentile(cs, 95))],
                            "chamfer_fg_mm_median_p95": [1000 * float(np.nanmedian(fs)), 1000 * float(np.nanpercentile(fs, 95))],
                            "n_valid_mean_a_b": [float(np.mean(ea["n_valid"])), float(np.mean(eb["n_valid"]))],
                            "fg_n_mean_a_b": [float(np.mean(ea["fg_n"])), float(np.mean(eb["fg_n"]))],
                            "table_height_err_mm_a_b": [1000 * ea.attrs["table_height_err_m"], 1000 * eb.attrs["table_height_err_m"]],
                            "table_normal_deg_a_b": [ea.attrs["table_normal_angle_deg"], eb.attrs["table_normal_angle_deg"]]}
        all_c.append(cs)
        all_f.append(fs)
        all_pose.append(pose)
    c, f = np.concatenate(all_c), np.concatenate(all_f)
    res["overall"] = {"chamfer_full_mm": {"median": 1000 * float(np.nanmedian(c)), "p95": 1000 * float(np.nanpercentile(c, 95)),
                                          "max": 1000 * float(np.nanmax(c))},
                      "chamfer_fg_mm": {"median": 1000 * float(np.nanmedian(f)), "p95": 1000 * float(np.nanpercentile(f, 95)),
                                        "max": 1000 * float(np.nanmax(f))},
                      "cam_pose_max_abs_diff": float(max(all_pose))}
    print(json.dumps(res, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
