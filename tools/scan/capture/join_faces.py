#!/usr/bin/env python3
"""Une dos pasadas de escaneo (caras opuestas de una herramienta) con la pieza de unión de dos lados.

Cada pasada guarda, en ``frames.json``, la pose de los marcadores de la pieza en el marco de SU tablero. La pieza queda sujeta
a la herramienta en todas las pasadas, así que:

    T_tableroA_tableroB = T_tableroA_marcador_i · T_i_j · T_tableroB_marcador_j^-1

con ``T_i_j`` la pose de un marcador de la pieza respecto del otro (B girado 180° sobre x y a ``espesor`` por debajo de A;
identidad si las dos pasadas ven el mismo). El ICP punto-a-plano (``--icp-max-mm`` > 0) es opcional y está apagado: las
caras casi no se solapan, y en el sintético empeoró la unión (0,17 -> 0,43 mm de mediana; espesor +0,29 -> +1,33 mm).

    python3 tools/scan/capture/join_faces.py <pasada_A> <pasada_B> --espesor-mm 3.2 --out <carpeta>
    # sintético: mide contra la unión exacta y el espesor exacto
    python3 tools/scan/capture/join_faces.py <A> <B> --out <c> --gt-a <captura_A> --gt-b <captura_B>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scan_core import average_poses, rot_angle_deg  # noqa: E402


def marker_poses(pass_dir: Path) -> dict:
    """{id: (pose robusta, n, dispersión mm)} de los marcadores de la pieza vistos en una pasada. Si la pasada está corregida (board_fit.py pass), la pose
    ajustada con todas las tomas a la vez."""
    fixed = pass_dir / "correccion" / "pieza.json"
    if fixed.exists():
        return {int(k): (np.array(v["T"]), v["tomas"], v["dispersion_mm"]) for k, v in json.loads(fixed.read_text()).items()}
    by_id: dict[int, list] = {}
    for fr in json.loads((pass_dir / "frames.json").read_text()):
          for k, T in fr.get("pieza_T_board_marker", {}).items():
              by_id.setdefault(int(k), []).append(np.array(T))
    out = {}
    for k, Ts in by_id.items():
          t = np.array([T[:3, 3] for T in Ts])
          d = np.linalg.norm(t - np.median(t, 0), axis=1)
          keep = d <= max(3 * 1.4826 * np.median(d), 5e-4)
          Ts = [T for T, ok in zip(Ts, keep) if ok]
          out[k] = (average_poses(Ts), len(Ts), float(1000 * np.median(d[keep])))
    return out


def piece_T(id_from: int, id_to: int, thickness: float, id_a: int) -> np.ndarray:
    """T_{id_from}_{id_to}: marcador ``id_to`` -> marcador ``id_from`` (A arriba, B abajo girado 180° sobre x)."""
    if id_from == id_to:
          return np.eye(4)
    T_A_B = np.eye(4)
    T_A_B[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_A_B[2, 3] = -thickness
    return T_A_B if id_from == id_a else np.linalg.inv(T_A_B)


def transform_points(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pass_a")
    ap.add_argument("pass_b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--espesor-mm", type=float, default=None, help="espesor de la pieza medido con calibre (por defecto, el de meta.json)")
    ap.add_argument("--icp-max-mm", type=float, default=0.0, help="0 = sin ICP (por defecto)")
    ap.add_argument("--gt-a", default="", help="sintético: carpeta de la captura de la cara A (conjunto_gt.json, gt_mesh.ply)")
    ap.add_argument("--gt-b", default="")
    a = ap.parse_args()
    import open3d as o3d
    A, B, out = Path(a.pass_a), Path(a.pass_b), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((A / "meta.json").read_text())
    pz = meta["pieza_union"]
    thick = a.espesor_mm / 1000 if a.espesor_mm is not None else pz["thickness"]
    pa, pb = marker_poses(A), marker_poses(B)
    if not pa or not pb:
          raise SystemExit(f"la pieza no se vio en {'A' if not pa else 'B'}: sin unión")
    ia = max(pa, key=lambda k: pa[k][1])
    ib = max(pb, key=lambda k: pb[k][1])
    T_AB = pa[ia][0] @ piece_T(ia, ib, thick, pz["id_a"]) @ np.linalg.inv(pb[ib][0])          # tablero B -> tablero A
    rep = {"marcador_en_A": {"id": ia, "tomas": pa[ia][1], "dispersion_mm": round(pa[ia][2], 2)},
             "marcador_en_B": {"id": ib, "tomas": pb[ib][1], "dispersion_mm": round(pb[ib][2], 2)}, "espesor_pieza_mm": thick * 1000}

    def face(p):                                                   # sin el tablero: solo lo que sobresale > 1,2 mm
          m = o3d.io.read_triangle_mesh(str(p / "preview_tsdf.ply"))
          return m.crop(o3d.geometry.AxisAlignedBoundingBox([-1, -1, -0.2], [1, 1, -0.0012]))
    mA = face(A)
    mB = face(B).transform(T_AB)
    variants = {"pieza": T_AB}
    o3d.io.write_triangle_mesh(str(out / "union_pieza.ply"), mA + mB)
    if a.icp_max_mm > 0:
        pcA, pcB = mA.sample_points_uniformly(200000), mB.sample_points_uniformly(200000)
        pcA.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.003, max_nn=30))
        icp = o3d.pipelines.registration.registration_icp(pcB, pcA, a.icp_max_mm / 1000, np.eye(4),
                                                          o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                                          o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
        T_icp = np.asarray(icp.transformation)
        rep["icp"] = {"fitness": round(icp.fitness, 3), "rmse_mm": round(1000 * icp.inlier_rmse, 3),
                      "correccion_deg": round(rot_angle_deg(np.eye(3), T_icp[:3, :3]), 3)}
        variants["pieza+icp"] = T_icp @ T_AB
        o3d.io.write_triangle_mesh(str(out / "union_pieza_icp.ply"), mA + face(B).transform(variants["pieza+icp"]))
    json.dump({k: v.tolist() for k, v in variants.items()}, open(out / "T_tableroA_tableroB.json", "w"), indent=1)

    if a.gt_a:
          sys.path.insert(0, str(HERE.parent / "sintetico"))
          from common import cotas, crop_mesh, roi_from_gt
          ga, gb = (json.loads((Path(p) / "conjunto_gt.json").read_text()) for p in (a.gt_a, a.gt_b))
          T_ex = np.array(ga["T_board_conjunto"]) @ np.linalg.inv(np.array(gb["T_board_conjunto"]))
          G = o3d.io.read_triangle_mesh(str(Path(a.gt_a) / "gt_mesh.ply"))
          G.compute_vertex_normals()
          P = np.asarray(G.sample_points_uniformly(100000).points)                      # herramienta, marco del tablero A
          Pb = transform_points(np.linalg.inv(T_ex), P)                                  # la misma, marco del tablero B
          lo, hi = roi_from_gt(G)
          # la placa de la pieza sobresale del costado: se quita antes de medir las cotas
          Tcj = np.array(ga["T_board_conjunto"])
          Tm = np.array(ga["T_conjunto_marcador"][str(pz["id_a"])])
          c_pl = transform_points(Tcj, Tm[:3, 3][None])[0]
          for name, T in variants.items():
              e = np.linalg.norm(transform_points(T, Pb) - P, axis=1) * 1000
              m = face(B).transform(T) + face(A)
              v = np.asarray(m.vertices)
              near_plate = np.linalg.norm(v[:, :2] - c_pl[:2], axis=1) < 0.032
              m.remove_vertices_by_mask(near_plate)
              rep[name] = {"error_union_mm": {"mediana": round(float(np.median(e)), 3), "p95": round(float(np.percentile(e, 95)), 3),
                                              "max": round(float(e.max()), 3)},
                           "error_giro_deg": round(rot_angle_deg(T[:3, :3], T_ex[:3, :3]), 3),
                           "cotas_union": cotas(crop_mesh(m, lo, np.r_[hi[:2], 0.002]), G, lo, hi)}
    (out / "union.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print("UNION " + json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
