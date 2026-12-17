#!/usr/bin/env python3
"""Arma experiments/rl_sim_v2/regions/train_v1.yaml (regiones de aparición del RL largo) con la MISMA geometría que
las poses de evaluación v1 (tools/sim/make_eval_poses.py): polígono de la placa, casco de v7, caja de acciones de la
base y x_lb >= 0,13 m. Región 'id' = caja del casco de v7; región 'ring' = caja de la placa sin la caja del casco.
El polígono factible (mundo) es el de la placa recortado a x_lb >= min_x_lb. Al final muestrea N poses con el
SpawnSampler y reporta la fracción por nivel de evaluación (id / ood_near / ood_far / banda sin usar).
Uso (contenedor, desde el repo): python3 experiments/rl_sim_v2/regions/make_train_v1.py [--w-id 1 --w-ring 2]"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, yaml
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools/sim"))
sys.path.insert(0, str(REPO / "visuomotor_ros2"))
from make_eval_poses import load_geometry, signed_distance_to_polygon  # noqa: E402
from visuomotor_ros2.spawn_sampler import SpawnSampler  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--w-id", type=float, default=1.0)
ap.add_argument("--w-ring", type=float, default=2.0)
ap.add_argument("--min-x-lb", type=float, default=0.13)
ap.add_argument("--id-margin", type=float, default=0.01)
ap.add_argument("--n-check", type=int, default=20000)
ap.add_argument("--data-root", default=str(REPO), help="repo con los archivos fuente (el modelo base no está en git)")
ap.add_argument("--out", default=str(REPO / "experiments/rl_sim_v2/regions/train_v1.yaml"))
a = ap.parse_args()
D = Path(a.data_root)
feas = D / "experiments/rl_sim_v2/feasibility/2026-12-17"
geo, src = load_geometry(feas, D / "experiments/rl_sim_v2/v7_coverage/coverage.json",
                         D / "visuomotor_core/outputs/train_500_dataV7_fixed",
                         D / "visuomotor_ros2/config/rl_spawn_regions.yaml")
m = geo.mapping
th, t = m["theta_rad"], np.array([m["tx"], m["ty"]])
R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
def lb2w(p):   # mismo convenio que replay_grasp.py: w = R(-th) (lb - t)
    return (R.T @ (np.asarray(p, float) - t))
def w2lb(p):
    return R @ np.asarray(p, float) + t
def clip_poly_x(poly, xmin):   # Sutherland-Hodgman contra x >= xmin
    out = []
    for i in range(len(poly)):
        p, q = poly[i], poly[(i + 1) % len(poly)]
        pin, qin = p[0] >= xmin, q[0] >= xmin
        if pin: out.append(p)
        if pin != qin:
            s = (xmin - p[0]) / (q[0] - p[0]); out.append(p + s * (q - p))
    return np.array(out)
plate = clip_poly_x(geo.poly_lb, a.min_x_lb)
hull = np.asarray(geo.hull, float)
def wbox(xlb, ylb):
    c = np.array([lb2w((x, y)) for x in xlb for y in ylb])
    return [round(float(c[:, 0].min()), 4), round(float(c[:, 0].max()), 4)], [round(float(c[:, 1].min()), 4), round(float(c[:, 1].max()), 4)]
hb = (hull[:, 0].min(), hull[:, 0].max()), (hull[:, 1].min(), hull[:, 1].max())
pb = (plate[:, 0].min(), plate[:, 0].max()), (plate[:, 1].min(), plate[:, 1].max())
idx, idy = wbox(*hb); rx, ry = wbox(*pb)
poly_w = [[round(float(v), 4) for v in lb2w(p)] for p in plate]
doc = {"frame": "world", "spawn_z": float(geo.spawn_z),
       "regions": [{"name": "id", "weight": a.w_id, "x": idx, "y": idy, "yaw": [-math.pi, math.pi]},
                   {"name": "ring", "weight": a.w_ring, "x": rx, "y": ry, "yaw": [-math.pi, math.pi],
                    "exclude_boxes": [{"x": idx, "y": idy}]}],
       "feasible_polygon": poly_w,
       "exclude_points": {"file": "", "min_dist_m": 0.0},
       "max_rejections": 1000}
hdr = ("# Regiones de aparición del RL largo (DPPO, sim v2), generado por make_train_v1.py; no editar a mano.\n"
       "# Misma geometría que las poses de evaluación v1 (polígono de la placa, casco de v7, x_lb >= %.2f m).\n"
       "# id = caja del casco de v7 (peso %.1f); ring = caja de la placa sin la caja del casco (peso %.1f).\n"
       "# Sin exclusión de las poses de evaluación por distancia xy: con 390 poses a >= 8 mm, un radio de 1-2 cm\n"
       "# taparía casi toda la placa. Entrenamiento y evaluación son muestras distintas de la misma distribución\n"
       "# (las poses de evaluación quedan fijas y nunca se usan para entrenar). Las caídas y vuelcos al aparecer los\n"
       "# rechaza el entorno (spawn_check_*) y vuelve a muestrear.\n") % (a.min_x_lb, a.w_id, a.w_ring)
Path(a.out).write_text(hdr + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None))
s = SpawnSampler.from_yaml(a.out, seed=123, repo_root=str(REPO))
box = geo.box
cnt = {"id": 0, "ood_near": 0, "ood_far": 0, "band": 0}; reg = {"id": 0, "ring": 0}; xs = []
for _ in range(a.n_check):
    x, y, z, yaw, rn = s.sample(); reg[rn] += 1
    p = w2lb((x, y)); xs.append(p)
    d = signed_distance_to_polygon(p, hull)
    if d <= -a.id_margin: cnt["id"] += 1
    elif d <= 0: cnt["band"] += 1
    else:
        inbox = box["x"][0] <= p[0] <= box["x"][1] and box["y"][0] <= p[1] <= box["y"][1]
        cnt["ood_near" if inbox else "ood_far"] += 1
xs = np.array(xs)
print(json.dumps({"out": a.out, "regions": reg, "eval_tiers_fraction": {k: round(v / a.n_check, 3) for k, v in cnt.items()},
                  "x_lb_range": [round(float(xs[:, 0].min()), 3), round(float(xs[:, 0].max()), 3)],
                  "y_lb_range": [round(float(xs[:, 1].min()), 3), round(float(xs[:, 1].max()), 3)]}, indent=1))
