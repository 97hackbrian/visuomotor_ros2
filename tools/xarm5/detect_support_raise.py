#!/usr/bin/env python3
"""Detecta en qué episodios la MESA estaba elevada (~10 cm) con una plataforma, SIN usar la pose.

El frente amarillo de la base Husky es fijo al robot y no sube con la plataforma: en los cuadros de inicio (vista tipo
HOME3) se ve abajo, y su borde superior respecto del plano de la mesa visible baja de ~-3 cm a ~-13 cm si la mesa sube.
Modos (solo lectura):

* ``--cache <vio_frames/crudo> --raw <crudo>.zarr``: v8/v9 desde la caché de cuadros (RGB + profundidad 640x480 de los
  primeros cuadros) y los atributos del crudo (bag y hora). Ordena por hora, completa los episodios sin amarillo con sus
  vecinos en el tiempo y lista los BLOQUES contiguos de elevados.
* ``--fd-dataset <ds>.zarr``: Free-Drive desde su derivado (imagen y profundidad de 256x256, pose de los encoders). Aquí hay
  VERDAD conocida: la z de la mesa al inicio (encoders) frente a la de los episodios sin elevar; sirve para calibrar el
  umbral del borde amarillo (matriz de confusión).

    python3 tools/xarm5/detect_support_raise.py --cache datasets/vio_frames/demonstrations_real_v9 \\
        --raw datasets/demonstrations_real_v9.zarr --out experiments/support_raise/v9.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "visuomotor_bringup"))
import build_geometry_targets as G  # noqa: E402
import combined_dataset_lib as L  # noqa: E402


def utc(ts: float) -> str:
    return dt.datetime.fromtimestamp(float(ts), dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def detect_cache(cache: Path, raw_root, g: dict, n_first: int | None = None) -> list[dict]:
    """Borde amarillo de cada episodio de la caché (primeros cuadros con profundidad). Saltea los descartados."""
    import cv2
    cfg = g["support_raise"]
    rows = []
    keys = sorted((k for k in raw_root.group_keys() if (cache / k / "calib.json").is_file()), key=L._nat_key)
    for k in keys:
        a = dict(raw_root[k].attrs)
        folder = cache / k
        calib = json.loads((folder / "calib.json").read_text())
        intr = L.intr_from_k9(calib["K"])
        unit = 1.0 / float(calib["depth_scale"])
        assoc = G.read_list(folder / "associations.txt")[: int(n_first or cfg["n_frames"]) * 3]
        rgbs, depths = [], []
        for r in assoc:
            im = cv2.imread(str(folder / r[1]), cv2.IMREAD_COLOR)
            dp = cv2.imread(str(folder / r[3]), cv2.IMREAD_UNCHANGED)
            if im is None or dp is None:
                continue
            rgbs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            depths.append(dp)
            if len(depths) >= int(cfg["n_frames"]) + 4:
                break
        e = L.support_edge_episode(rgbs, depths, intr, g, 0.986, unit)
        ts = a.get("timestamp")
        rows.append({"episode": k, "raw_bag": a.get("raw_bag"), "timestamp": ts, "time_utc": utc(ts) if ts else None,
                     "discarded": bool(a.get("discarded", False)), "edge_height_m": e["edge_height_m"],
                     "n_yellow": e["n_yellow"], "frames_used": e["frames_used"],
                     "raised_detector": L.classify_edge(e["edge_height_m"], cfg)})
    return rows


def resolve(rows: list[dict]) -> list[dict]:
    """Orden temporal, vecinos para los huecos y bloques de elevados."""
    rows.sort(key=lambda r: (r["timestamp"] is None, r["timestamp"] or 0, L._nat_key(r["episode"])))
    order = [r["episode"] for r in rows]
    flags, how = L.resolve_with_neighbors(order, {r["episode"]: r["raised_detector"] for r in rows})
    for r in rows:
        r["raised"], r["method"] = flags[r["episode"]], how[r["episode"]]
    return rows


def blocks_report(rows: list[dict]) -> list[dict]:
    order = [r["episode"] for r in rows]
    out = []
    for a, b in L.raised_blocks(order, {r["episode"]: r["raised"] for r in rows}):
        seg = rows[a:b + 1]
        out.append({"first_episode": seg[0]["episode"], "last_episode": seg[-1]["episode"], "n": len(seg),
                    "first_bag": seg[0]["raw_bag"], "last_bag": seg[-1]["raw_bag"],
                    "first_time_utc": seg[0]["time_utc"], "last_time_utc": seg[-1]["time_utc"],
                    "episodes": [r["episode"] for r in seg]})
    return out


def detect_freedrive(ds_path: str, g: dict, args) -> list[dict]:
    """Free-Drive: borde amarillo y verdad conocida (z de la mesa al inicio con la pose de los encoders)."""
    import zarr
    al = yaml.safe_load(Path(args.alignment).read_text())["xarm5_dataset_alignment"]
    from visuomotor_bringup.xarm5_interface import rpy_to_quat
    t_tcp_link = G.pose_matrix(al["tcp_to_camera_xyz_m"], rpy_to_quat(*al["tcp_to_camera_rpy_rad"]))
    t_link_opt = np.asarray(json.loads(Path(args.link_opt_calib).read_text())["T_link_opt"], dtype=np.float64)
    home = G.load_home_params(Path(args.home_params))
    home = [float(home["home_x"]), float(home["home_y"]), float(home["home_z"])]
    root = zarr.open_group(ds_path, mode="r")
    cfg = g["support_raise"]
    rows = []
    for k in sorted(root.group_keys(), key=L._nat_key):
        e = root[k]
        a = dict(e.attrs)
        st = np.asarray(e["state"][:30], dtype=np.float64)
        cam = np.stack([G.camera_pose_base(s, home, t_tcp_link, t_link_opt) for s in st])
        cal = a["camera"]
        k256 = L.k256_from_k640(cal["K"], int(cal["width"]), int(cal["height"]))
        intr = L.intr_from_k9(k256)
        depth = np.asarray(e["depth"][:30])
        zt = L.table_z_start(depth, cam, intr, g, 0.986, 0.001)
        edge = L.support_edge_episode(np.asarray(e["image"][:30]), depth, intr, g, 0.986, 0.001, cam)
        rows.append({"episode": k, "raw_episode": a["raw_episode"], "kind": a["episode_kind"], "height_class": a["height_class"],
                     "timestamp": a.get("raw_created_utc"), "time_utc": a.get("raw_created_utc"), "z_table_start_m": zt["z_table_m"],
                     "edge_height_m": edge["edge_height_m"], "edge_z_base_m": edge["edge_z_base_m"], "n_yellow": edge["n_yellow"],
                     "raised_detector": L.classify_edge(edge["edge_height_m"], cfg)})
    z = np.array([r["z_table_start_m"] for r in rows if r["z_table_start_m"] is not None])
    ref = float(np.median(z[z < z.min() + 0.05]))
    for r in rows:
        r["raise_encoders_m"] = None if r["z_table_start_m"] is None else r["z_table_start_m"] - ref
        r["raised_truth"] = None if r["raise_encoders_m"] is None else bool(r["raise_encoders_m"] > float(cfg["encoders_threshold_m"]))
    return rows


def confusion(rows, truth="raised_truth", pred="raised_detector"):
    c = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "undecided": 0, "no_truth": 0}
    for r in rows:
        if r[truth] is None:
            c["no_truth"] += 1
        elif r[pred] is None:
            c["undecided"] += 1
        else:
            c[("tp" if r[truth] else "fp") if r[pred] else ("fn" if r[truth] else "tn")] += 1
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="")
    ap.add_argument("--raw", default="")
    ap.add_argument("--fd-dataset", default="")
    ap.add_argument("--params", default=str(L.DEFAULT_PARAMS))
    ap.add_argument("--alignment", default=str(G.DEFAULT_ALIGNMENT))
    ap.add_argument("--home-params", default=str(G.DEFAULT_HOME))
    ap.add_argument("--link-opt-calib", default=str(G.DEFAULT_CACHE / "episode_0" / "calib.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    g = yaml.safe_load(Path(a.params).read_text())["geometry_targets"]
    res = {"params": g["support_raise"]}
    if a.cache:
        import zarr
        rows = resolve(detect_cache(Path(a.cache), zarr.open_group(a.raw, mode="r"), g))
        res.update(episodes=rows, blocks=blocks_report(rows), n=len(rows), n_raised=sum(bool(r["raised"]) for r in rows),
                   edge_height_m_p5_50_95=[float(np.percentile([r["edge_height_m"] for r in rows if r["edge_height_m"] is not None], q))
                                           for q in (5, 50, 95)])
    if a.fd_dataset:
        rows = detect_freedrive(a.fd_dataset, g, a)
        res.update(freedrive=rows, freedrive_confusion=confusion(rows))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ("episodes", "freedrive", "params")}, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
