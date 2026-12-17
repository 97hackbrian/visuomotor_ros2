#!/usr/bin/env python3
"""Genera el conjunto PREREGISTRADO de poses de evaluación en simulación (sin ROS).

Compara Diffusion Policy base vs. ajustadas con RL sobre las mismas poses. Las poses se fijan una vez y
se versionan (``eval_poses.json``); ``exclude_points_for_training.json`` las retira del entrenamiento
(``exclude_points.file`` del ``SpawnSampler``).

Niveles por pertenencia (``d`` = distancia FIRMADA al casco convexo de las demostraciones v7, en el plano xy
de link_base, ``d > 0`` fuera; el xy del objeto se compara con la caja xy de la brida: con agarre vertical coinciden):
  * ``id``       : d <= -``id_margin`` (dentro del casco con 1 cm de margen).
  * ``ood_near`` : fuera del casco y DENTRO de la caja de acciones de la política base (min/max de
                   ``normalize_targets.buffer_action`` en su ``model.safetensors``): con recorte ±1 todavía puede llegar.
  * ``ood_far``  : fuera de la caja de acciones (exige un recorte ampliado).
``d_hull_m`` queda en cada pose como covariable continua. ``near_max`` (mayor ``d`` dentro de la caja) es solo informativo.
Entre -``id_margin`` y 0 hay una banda sin usar. Ninguna pose con x_lb < ``--min-x-lb`` (el polígono hacia la base
no es confiable: los rayos cruzan el volumen del brazo).

Validación en simulación antes de preregistrar (dos pasos):
  1. ``--candidates-factor 1.6``: candidatos sobremuestreados por nivel y split, en orden Halton fijo ->
     ``eval_poses_candidates.json``.
  2. ``--validated CSV`` (columnas pose_id, stable, visible): el ``eval_poses.json`` final toma, por nivel y split, los
     PRIMEROS N candidatos válidos en ese orden (sin mirar ningún resultado de política) y deja constancia de los
     descartados y por qué.

Cada pose cumple: dentro del polígono factible (la herramienta no cae de la placa), alcanzable (vecino más
cercano de ``reach.csv`` dentro de ``--reach-radius`` y alcanzable) y visible (ídem con ``visibility.csv``,
``--vis-radius``; sin ese archivo se marca ``visibility_unknown`` con un aviso fuerte). Yaw uniforme en
[-pi, pi). Muestreo Halton con semilla por nivel, rechazo y separación mínima ``--min-sep``.

Uso:
    python3 tools/sim/make_eval_poses.py --out-dir experiments/rl_sim_v2/eval_poses --pose-set sim_eval_v1
"""
import argparse
import csv
import hashlib
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_spawn_feasibility import apply_rigid_2d, invert_rigid_2d, point_in_polygon  # noqa: E402

log = logging.getLogger("make_eval_poses")

REPO_ROOT = Path(__file__).resolve().parents[2]
TIERS = ("id", "ood_near", "ood_far")
SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- geometría
def signed_distance_to_polygon(p: Sequence[float], poly: np.ndarray) -> float:
    """Distancia firmada de ``p`` al polígono ``poly`` [N,2]: negativa dentro, positiva fuera."""
    poly = np.asarray(poly, float)
    p = np.asarray(p, float)
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    den = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / den, 0.0, 1.0)
    proj = a + ab * t[:, None]
    d = float(np.min(np.linalg.norm(p - proj, axis=1)))
    return -d if point_in_polygon((float(p[0]), float(p[1])), poly) else d


def world_to_lb(mapping: Dict, pts_world) -> np.ndarray:
    """Mundo de Isaac -> link_base (xy)."""
    return apply_rigid_2d(mapping, np.asarray(pts_world, float))


def lb_to_world(mapping: Dict, pts_lb) -> np.ndarray:
    """link_base -> mundo de Isaac (xy)."""
    return invert_rigid_2d(mapping, np.asarray(pts_lb, float))


def action_box_from_safetensors(path: Path) -> Dict[str, List[float]]:
    """Caja xy de acciones de la política base: min/max de ``normalize_targets.buffer_action``."""
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        lo = f.get_tensor("normalize_targets.buffer_action.min").numpy()
        hi = f.get_tensor("normalize_targets.buffer_action.max").numpy()
    return {"x": [float(lo[0]), float(hi[0])], "y": [float(lo[1]), float(hi[1])]}


def default_near_max(poly_lb: np.ndarray, hull: np.ndarray, box: Dict, step: float = 0.002) -> float:
    """Mayor distancia firmada al casco entre los puntos del polígono factible que caen dentro de la caja."""
    (x0, x1), (y0, y1) = box["x"], box["y"]
    xs = np.arange(x0, x1 + 1e-9, step)
    ys = np.arange(y0, y1 + 1e-9, step)
    best = -math.inf
    for x in xs:
        for y in ys:
            if point_in_polygon((x, y), poly_lb):
                best = max(best, signed_distance_to_polygon((x, y), hull))
    if not math.isfinite(best):
        raise ValueError("la caja de acciones no cruza el polígono factible")
    return float(best)


# --------------------------------------------------------------------------- tablas de alcance / visibilidad
class FlagTable:
    """Puntos (x, y, yaw) de link_base con una bandera booleana; consulta por vecino más cercano.

    El vecino es el de menor distancia xy (empate: menor diferencia de yaw módulo pi, que es la simetría de
    la herramienta en las sondas). ``lookup`` devuelve ``True`` / ``False`` o ``None`` si no hay vecino dentro del radio.
    """

    def __init__(self, x, y, yaw, flag):
        self.xy = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
        self.yaw = np.asarray(yaw, float)
        self.flag = np.asarray(flag, bool)

    def __len__(self) -> int:
        return len(self.flag)

    def lookup(self, x: float, y: float, yaw: float, radius: float) -> Optional[bool]:
        if not len(self):
            return None
        d = np.linalg.norm(self.xy - np.array([x, y]), axis=1)
        near = np.flatnonzero(d <= radius)
        if near.size == 0:
            return None
        dmin = d[near].min()
        cand = near[d[near] <= dmin + 1e-6]           # empate xy: las filas de otros yaw del mismo punto
        dy = np.abs((self.yaw[cand] - yaw + math.pi / 2) % math.pi - math.pi / 2)
        return bool(self.flag[cand[int(np.argmin(dy))]])

    @classmethod
    def from_csv(cls, path: Path, flag_col: str) -> "FlagTable":
        xs, ys, yaws, fl = [], [], [], []
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    x, y, yaw = float(r["x"]), float(r["y"]), float(r["yaw"])
                except (ValueError, KeyError):
                    continue
                v = str(r.get(flag_col, "")).strip().lower()
                if v not in ("true", "false", "1", "0"):
                    continue
                xs.append(x); ys.append(y); yaws.append(yaw); fl.append(v in ("true", "1"))
        return cls(xs, ys, yaws, fl)


class Geometry:
    """Todo lo necesario para decidir si una pose (link_base) sirve para evaluar."""

    def __init__(self, mapping: Dict, poly_lb: np.ndarray, hull: np.ndarray, box: Dict,
                 reach: Optional[FlagTable], vis: Optional[FlagTable], spawn_z: float):
        self.mapping, self.poly_lb, self.hull, self.box = mapping, np.asarray(poly_lb, float), np.asarray(hull, float), box
        self.reach, self.vis, self.spawn_z = reach, vis, float(spawn_z)


def in_box(x: float, y: float, box: Dict) -> bool:
    return box["x"][0] <= x <= box["x"][1] and box["y"][0] <= y <= box["y"][1]


def tier_of(d: float, inside_box: bool, id_margin: float) -> Optional[str]:
    """Nivel de una pose por su distancia firmada al casco y su pertenencia a la caja de acciones."""
    if d <= -id_margin:
        return "id"
    if d > 0.0:
        return "ood_near" if inside_box else "ood_far"
    return None


# --------------------------------------------------------------------------- generación
def generate_poses(geo: Geometry, n_test: int, n_val: int, seed: int, id_margin: float = 0.01,
                   min_sep: float = 0.008, min_x_lb: float = 0.13, reach_radius: float = 0.04, vis_radius: float = 0.03,
                   max_draws: int = 200000, tier_counts: Optional[Dict[str, Tuple[int, int]]] = None
                   ) -> Tuple[List[Dict], Dict]:
    """Poses por nivel (Halton sembrado por nivel + rechazo). Devuelve (poses, contadores de rechazo).

    ``tier_counts`` {nivel: (n_test, n_val)} sustituye las cantidades por defecto en los niveles que lo pidan
    (p. ej. ``ood_near`` es una franja angosta y la separación mínima limita cuántas poses caben)."""
    from scipy.stats import qmc
    lo, hi = geo.poly_lb.min(0), geo.poly_lb.max(0)
    poses: List[Dict] = []
    accepted_xy: List[np.ndarray] = []
    counters: Dict[str, Dict[str, int]] = {}
    for ti, tier in enumerate(TIERS):
        n_test_t, n_val_t = (tier_counts or {}).get(tier, (n_test, n_val))
        n_per_tier = n_test_t + n_val_t
        c = {"draws": 0, "outside_polygon": 0, "other_tier": 0, "no_reach_data": 0, "unreachable": 0,
             "no_vis_data": 0, "not_visible": 0, "too_close": 0, "accepted": 0}
        counters[tier] = c
        halton = qmc.Halton(d=3, scramble=True, seed=int(seed) * 1000 + ti)
        tier_poses: List[Dict] = []
        while len(tier_poses) < n_per_tier:
            if c["draws"] >= max_draws:
                raise RuntimeError(f"nivel {tier}: {len(tier_poses)}/{n_per_tier} poses tras {max_draws} intentos "
                                   f"(rechazos: {c})")
            for u in halton.random(256):
                c["draws"] += 1
                x, y = lo[0] + u[0] * (hi[0] - lo[0]), lo[1] + u[1] * (hi[1] - lo[1])
                yaw = -math.pi + 2.0 * math.pi * u[2]
                if x < min_x_lb or not point_in_polygon((x, y), geo.poly_lb):
                    c["outside_polygon"] += 1
                    continue
                d = signed_distance_to_polygon((x, y), geo.hull)
                if tier_of(d, in_box(x, y, geo.box), id_margin) != tier:
                    c["other_tier"] += 1
                    continue
                if geo.reach is not None:
                    r = geo.reach.lookup(x, y, yaw, reach_radius)
                    if r is None:
                        c["no_reach_data"] += 1
                        continue
                    if not r:
                        c["unreachable"] += 1
                        continue
                if geo.vis is not None:
                    v = geo.vis.lookup(x, y, yaw, vis_radius)
                    if v is None:
                        c["no_vis_data"] += 1
                        continue
                    if not v:
                        c["not_visible"] += 1
                        continue
                if accepted_xy and np.min(np.linalg.norm(np.array(accepted_xy) - np.array([x, y]), axis=1)) < min_sep:
                    c["too_close"] += 1
                    continue
                accepted_xy.append(np.array([x, y]))
                w = lb_to_world(geo.mapping, [x, y])
                tier_poses.append({"tier": tier, "x_w": float(w[0]), "y_w": float(w[1]), "z_w": geo.spawn_z,
                                   "yaw": float(yaw), "x_lb": float(x), "y_lb": float(y), "d_hull_m": float(d)})
                c["accepted"] += 1
                if len(tier_poses) >= n_per_tier:
                    break
        # val repartido de forma regular dentro de la secuencia Halton (ambos splits cubren todo el nivel)
        for i, p in enumerate(tier_poses):
            is_val = (i + 1) * n_val_t // n_per_tier > i * n_val_t // n_per_tier if n_per_tier else False
            p["split"] = "val" if is_val else "test"
        n_v = sum(p["split"] == "val" for p in tier_poses)
        assert n_v == n_val_t, (n_v, n_val_t)
        k = {"val": 0, "test": 0}
        for p in tier_poses:
            p["pose_id"] = f"{tier}_{p['split']}_{k[p['split']]:03d}"
            k[p["split"]] += 1
        poses.extend(tier_poses)
    order = ["pose_id", "tier", "split", "x_w", "y_w", "z_w", "yaw", "x_lb", "y_lb", "d_hull_m"]
    return [{k: p[k] for k in order} for p in poses], counters


# --------------------------------------------------------------------------- archivos
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def load_geometry(feas_dir: Path, coverage: Path, base_model: Path, regions_yaml: Path,
                  allow_no_visibility: bool = True) -> Tuple[Geometry, Dict[str, Path]]:
    """Carga los archivos fuente. Devuelve (geometría, {nombre: ruta}) de los que existen (para el sha256)."""
    import yaml
    src: Dict[str, Path] = {}
    src["mapping"] = feas_dir / "world_to_link_base.json"
    src["edges"] = feas_dir / "edges.json"
    src["reach"] = feas_dir / "reach.csv"
    src["coverage"] = coverage
    src["action_stats"] = base_model / "model.safetensors"
    src["regions_yaml"] = regions_yaml
    vis_path = feas_dir / "visibility.csv"
    for k, p in src.items():
        if not p.exists():
            raise FileNotFoundError(f"falta el archivo fuente '{k}': {p}")
    mapping = json.loads(src["mapping"].read_text())
    poly_lb = np.array(json.loads(src["edges"].read_text())["polygon_link_base"], float)
    hull = np.array(json.loads(src["coverage"].read_text())["hull_xy_link_base"], float)
    box = action_box_from_safetensors(src["action_stats"])
    reach = FlagTable.from_csv(src["reach"], "reachable")
    vis = None
    if vis_path.exists():
        vis = FlagTable.from_csv(vis_path, "visible")
        src["visibility"] = vis_path
    spawn_z = float(yaml.safe_load(src["regions_yaml"].read_text())["spawn_z"])
    return Geometry(mapping, poly_lb, hull, box, reach, vis, spawn_z), src


def plot_poses(doc: Dict, geo: Geometry, out_base: Path) -> None:
    """Poses por nivel y split sobre el casco, el polígono y la caja de acciones (inglés, PNG 300 dpi + PDF)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Polygon
    colors = {"id": "tab:green", "ood_near": "tab:orange", "ood_far": "tab:red"}
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.add_patch(Polygon(geo.poly_lb[:, ::-1], closed=True, fill=False, ec="k", lw=1.2, label="Feasible polygon"))
    ax.add_patch(Polygon(geo.hull[:, ::-1], closed=True, fill=True, fc="tab:blue", alpha=0.12, ec="tab:blue",
                         lw=1.2, label="v7 demonstration hull"))
    (x0, x1), (y0, y1) = geo.box["x"], geo.box["y"]
    ax.add_patch(Rectangle((y0, x0), y1 - y0, x1 - x0, fill=False, ec="purple", ls="--", lw=1.4,
                           label="Base action box (clip 1.0)"))
    for tier in TIERS:
        for split, mk in (("test", "o"), ("val", "^")):
            ps = [p for p in doc["poses"] if p["tier"] == tier and p["split"] == split]
            if ps:
                ax.scatter([p["y_lb"] for p in ps], [p["x_lb"] for p in ps], s=22, marker=mk, c=colors[tier],
                           edgecolors="k", linewidths=0.3, label=f"{tier} {split} (n={len(ps)})")
    ax.set_xlabel("y in link_base [m]")
    ax.set_ylabel("x in link_base [m]")
    ax.invert_xaxis()
    ax.set_aspect("equal")
    ax.set_title(f"Evaluation poses: {doc['pose_set']} (seed {doc['seed']})")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_base) + ".png", dpi=300)
    fig.savefig(str(out_base) + ".pdf")
    plt.close(fig)


def parse_tier_counts(text: str) -> Dict[str, Tuple[int, int]]:
    """'ood_near=60/20,ood_far=100/30' -> {nivel: (n_test, n_val)}."""
    out: Dict[str, Tuple[int, int]] = {}
    for item in [t for t in text.split(",") if t.strip()]:
        tier, _, v = item.partition("=")
        nt, _, nv = v.partition("/")
        if tier.strip() not in TIERS or not nt or not nv:
            raise ValueError(f"--tier-counts inválido: {item!r} (formato nivel=test/val)")
        out[tier.strip()] = (int(nt), int(nv))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pose-set", required=True, help="nombre del conjunto (va en el JSON y en el CSV de evaluación)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feasibility-dir", default=str(REPO_ROOT / "experiments/rl_sim_v2/feasibility/2026-12-17"))
    ap.add_argument("--coverage", default=str(REPO_ROOT / "experiments/rl_sim_v2/v7_coverage/coverage.json"))
    ap.add_argument("--base-model", default=str(REPO_ROOT / "visuomotor_core/outputs/train_500_dataV7_fixed"),
                    help="directorio del modelo base (de su model.safetensors sale la caja de acciones)")
    ap.add_argument("--regions-yaml", default=str(REPO_ROOT / "visuomotor_ros2/config/rl_spawn_regions.yaml"),
                    help="de aquí sale spawn_z")
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--tier-counts", default="",
                    help="cantidades test/val por nivel que sustituyen a --n-test/--n-val, p. ej. 'ood_near=60/20'")
    ap.add_argument("--id-margin", type=float, default=0.01)
    ap.add_argument("--min-sep", type=float, default=0.008)
    ap.add_argument("--min-x-lb", type=float, default=0.13, help="ninguna pose con x en link_base menor [m]")
    ap.add_argument("--reach-radius", type=float, default=0.04)
    ap.add_argument("--vis-radius", type=float, default=0.03)
    ap.add_argument("--max-draws", type=int, default=200000)
    ap.add_argument("--use-visibility-csv", action="store_true",
                    help="filtrar además por visibility.csv (por defecto no: la visibilidad se valida en simulación con --validated)")
    ap.add_argument("--candidates-factor", type=float, nargs="?", const=1.45, default=None,
                    help="genera candidatos sobremuestreados en eval_poses_candidates.json (sin valor: 1.45, el que cabe)")
    ap.add_argument("--exclusion-radius-m", type=float, default=0.0,
                    help="R > 0: escribe exclude_points_for_training.json (para min_dist_m = R en el SpawnSampler); "
                         "0 = las poses de prueba no se excluyen del entrenamiento")
    ap.add_argument("--validated", default="", help="CSV pose_id,stable,visible: arma el eval_poses.json final")
    ap.add_argument("--candidates", default="", help="candidatos para --validated (por defecto OUT_DIR/eval_poses_candidates.json)")
    return ap


def read_validation_csv(path: Path) -> Dict[str, Tuple[bool, bool]]:
    """{pose_id: (stable, visible)}."""
    def b(v):
        return str(v).strip().lower() in ("true", "1")
    with open(path, newline="") as fh:
        return {r["pose_id"]: (b(r["stable"]), b(r["visible"])) for r in csv.DictReader(fh)}


def select_validated(cand_doc: Dict, val: Dict[str, Tuple[bool, bool]]) -> Tuple[List[Dict], Dict]:
    """Primeros N candidatos válidos por (nivel, split) en el orden fijo de los candidatos.

    No mira ningún resultado de política. Devuelve (poses, descartes por nivel/split y motivo).
    Falla con el conteo si algún (nivel, split) no completa su cupo."""
    targets = cand_doc["targets"]
    out, disc = [], {}
    for tier in TIERS:
        for si, split in enumerate(("test", "val")):
            need = int(targets[tier][si])
            d = {"not_validated": 0, "unstable": 0, "not_visible": 0, "surplus_valid_unused": 0}
            got: List[Dict] = []
            for p in cand_doc["poses"]:
                if p["tier"] != tier or p["split"] != split:
                    continue
                if p["pose_id"] not in val:
                    d["not_validated"] += 1
                    continue
                stable, vis = val[p["pose_id"]]
                if not stable:
                    d["unstable"] += 1
                elif not vis:
                    d["not_visible"] += 1
                elif len(got) < need:
                    got.append(p)
                else:
                    d["surplus_valid_unused"] += 1
            disc[f"{tier}/{split}"] = {"needed": need, "kept": len(got), **d}
            if len(got) < need:
                raise RuntimeError(f"{tier}/{split}: solo {len(got)} candidatos válidos de {need} necesarios ({d})")
            out.extend(got)
    return out, disc


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = build_parser().parse_args(argv)
    geo, src = load_geometry(Path(a.feasibility_dir), Path(a.coverage), Path(a.base_model), Path(a.regions_yaml))
    if not a.use_visibility_csv:
        geo.vis = None
        src.pop("visibility", None)
    vis_unknown = geo.vis is None
    if vis_unknown:
        log.warning("*" * 78)
        log.warning("Sin filtro de visibility.csv (no se usa o no existe): visibility_unknown=true. Validar en simulación.")
        log.warning("*" * 78)
    near_max_info = default_near_max(geo.poly_lb, geo.hull, geo.box)
    log.info("caja de acciones base: x=%s y=%s | near_max informativo=%.4f m", np.round(geo.box["x"], 4).tolist(),
             np.round(geo.box["y"], 4).tolist(), near_max_info)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    override = parse_tier_counts(a.tier_counts)
    targets = {t: list(override.get(t, (a.n_test, a.n_val))) for t in TIERS}
    validated_mode = bool(a.validated)
    if validated_mode:
        cpath = Path(a.candidates) if a.candidates else out / "eval_poses_candidates.json"
        doc = json.loads(cpath.read_text())
        vpath = Path(a.validated)
        poses, disc = select_validated(doc, read_validation_csv(vpath))
        doc.update(stage="final", poses=poses, pose_set=a.pose_set if a.pose_set else doc["pose_set"])
        doc["validation"] = {"candidates_file": str(cpath), "candidates_sha256": sha256_file(cpath),
                             "validated_csv": str(vpath), "validated_csv_sha256": sha256_file(vpath),
                             "rule": "first N valid (stable and visible) candidates per tier/split in fixed Halton order",
                             "discards": disc}
        name = "eval_poses.json"
    else:
        factor = a.candidates_factor or 1.0
        counts = {t: (int(math.ceil(targets[t][0] * factor)), int(math.ceil(targets[t][1] * factor))) for t in TIERS}
        poses, counters = generate_poses(geo, a.n_test, a.n_val, a.seed, a.id_margin, a.min_sep, a.min_x_lb,
                                         a.reach_radius, a.vis_radius, a.max_draws, counts)
        doc = {
            "schema_version": SCHEMA_VERSION, "stage": "candidates" if a.candidates_factor else "final",
            "pose_set": a.pose_set, "seed": a.seed, "targets": targets, "candidates_factor": a.candidates_factor,
            "candidate_counts": {t: list(v) for t, v in counts.items()},
            "visibility_unknown": vis_unknown,
            "tiers": {
                "id": {"definition": "d_hull <= -id_margin", "d_max_m": -a.id_margin},
                "ood_near": {"definition": "d_hull > 0 and (x,y) inside the base action box"},
                "ood_far": {"definition": "d_hull > 0 and (x,y) outside the base action box"},
            },
            "near_max_info_m": near_max_info,
            "d_hull_definition": "signed distance [m] to the v7 convex hull in link_base xy; positive outside",
            "params": {"id_margin_m": a.id_margin, "min_sep_m": a.min_sep, "min_x_lb_m": a.min_x_lb,
                       "reach_radius_m": a.reach_radius, "vis_radius_m": a.vis_radius, "max_draws": a.max_draws,
                       "sampler": "scipy Halton d=3 scramble, seed = seed*1000 + tier_index; yaw uniform in [-pi, pi)"},
            "action_box_base_link_base": geo.box,
            "mapping": geo.mapping,
            "hull_xy_link_base": geo.hull.tolist(),
            "polygon_link_base": geo.poly_lb.tolist(),
            "sources": {k: {"path": _rel(pp), "sha256": sha256_file(pp)} for k, pp in src.items()},
            "rejection_counters": counters,
            "poses": poses,
        }
        name = "eval_poses_candidates.json" if a.candidates_factor else "eval_poses.json"
    (out / name).write_text(json.dumps(doc, indent=1))
    if name == "eval_poses.json":
        doc["training_exclusion"] = {
            "exclusion_radius_m": a.exclusion_radius_m,
            "note": ("test poses are NOT excluded from training (separated by seed and fixed before training)"
                     if a.exclusion_radius_m <= 0 else "exclude_points_for_training.json written; use it with min_dist_m = radius")}
        (out / name).write_text(json.dumps(doc, indent=1))
    if name == "eval_poses.json" and a.exclusion_radius_m > 0:
        (out / "exclude_points_for_training.json").write_text(
            json.dumps([{"x": q["x_w"], "y": q["y_w"]} for q in poses], indent=1))
    plot_poses(doc, geo, out / name.replace(".json", ""))
    for tier in TIERS:
        for split in ("test", "val"):
            log.info("%-9s %-4s: %d poses", tier, split, sum(q["tier"] == tier and q["split"] == split for q in poses))
    if validated_mode:
        log.info("descartes: %s", json.dumps(doc["validation"]["discards"]))
    else:
        for tier in TIERS:
            log.info("%-9s rechazos: %s", tier, counters[tier])
    log.info("escrito %s", out / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
