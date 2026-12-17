"""
SpawnSampler: muestreo de poses de aparición (respawn) del objeto para el entorno RL.

Módulo sin dependencias de ROS. Genera poses (x, y, z, yaw) en el mundo de Isaac Sim
(las que se envían por /respawn) con secuencias reproducibles:

- Sin archivo de regiones: una sola región (``legacy_box``) con la caja de los parámetros
  ``spawn_x/y/yaw_min/max`` y la regla del margen sin rotación.
- Con archivo YAML (``rl_spawn_regions.yaml``): varias regiones elegidas por peso; cada una
  con su propia secuencia Halton (QMC) y rechazo de puntos en cajas excluidas, fuera del
  polígono factible o cerca de poses retenidas para evaluación.

El estado (Generator + puntos sacados de cada Halton) se guarda y restaura con
``get_state()`` / ``set_state()`` para reanudar un entrenamiento con la misma secuencia.
"""

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import qmc

LEGACY_REGION_NAME = "legacy_box"


def _ordered(pair: Sequence[float]) -> Tuple[float, float]:
    a, b = float(pair[0]), float(pair[1])
    return (min(a, b), max(a, b))


def _point_in_polygon(x: float, y: float, poly: Sequence[Sequence[float]]) -> bool:
    """Prueba de punto en polígono por conteo de cruces (ray casting)."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def _resolve_path(path: str, repo_root: str) -> str:
    return path if os.path.isabs(path) else os.path.join(repo_root, path)


def load_excluded_points(path: str, repo_root: str = "/ros") -> List[Tuple[float, float]]:
    """Lee un JSON con lista de {x, y} o {"poses": [{x, y, ...}]} y devuelve [(x, y)]."""
    if not path:
        return []
    with open(_resolve_path(path, repo_root), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    items = data["poses"] if isinstance(data, dict) else data
    return [(float(it["x"]), float(it["y"])) for it in items]


class _Region:
    """Una región rectangular de aparición con su propio Halton."""

    def __init__(self, name: str, weight: float, x, y, yaw, margin, exclude_boxes, seed: Optional[int]):
        self.name = name
        self.weight = float(weight)
        self.x = _ordered(x)
        self.y = _ordered(y)
        self.yaw = _ordered(yaw)
        self.margin = None if margin is None else (float(margin[0]), float(margin[1]))
        self.exclude_boxes = [(_ordered(b["x"]), _ordered(b["y"])) for b in (exclude_boxes or [])]
        self.seed = seed
        self.halton = qmc.Halton(d=3, scramble=True, seed=seed)
        self.n_drawn = 0

    def draw(self) -> Tuple[float, float, float]:
        s = self.halton.random(1)[0]
        self.n_drawn += 1
        x = self.x[0] + s[0] * (self.x[1] - self.x[0])
        y = self.y[0] + s[1] * (self.y[1] - self.y[0])
        yaw = self.yaw[0] + s[2] * (self.yaw[1] - self.yaw[0])
        if self.margin is not None:
            dist_x = min(abs(x - self.x[0]), abs(x - self.x[1]))
            dist_y = min(abs(y - self.y[0]), abs(y - self.y[1]))
            if dist_x < self.margin[0] or dist_y < self.margin[1]:
                yaw = 0.0
        return float(x), float(y), float(yaw)

    def in_excluded_box(self, x: float, y: float) -> bool:
        return any(bx[0] <= x <= bx[1] and by[0] <= y <= by[1] for bx, by in self.exclude_boxes)


class SpawnSampler:
    """Muestreador de poses de aparición reproducible (sin ROS)."""

    def __init__(
        self,
        regions: List[Dict[str, Any]],
        spawn_z: float,
        seed: int = -1,
        feasible_polygon: Optional[Sequence[Sequence[float]]] = None,
        excluded_points: Optional[Sequence[Tuple[float, float]]] = None,
        min_dist_m: float = 0.0,
        max_rejections: int = 1000,
    ):
        if not regions:
            raise ValueError("SpawnSampler requiere al menos una región.")
        self.spawn_z = float(spawn_z)
        self.seed = int(seed)
        self.feasible_polygon = [(float(p[0]), float(p[1])) for p in (feasible_polygon or [])]
        self.excluded_points = [(float(p[0]), float(p[1])) for p in (excluded_points or [])]
        self.min_dist_m = float(min_dist_m)
        self.max_rejections = int(max_rejections)
        self.rng = np.random.default_rng(self.seed if self.seed >= 0 else None)
        self.regions: List[_Region] = []
        for i, r in enumerate(regions):
            self.regions.append(_Region(
                name=str(r.get("name", f"region_{i}")),
                weight=r.get("weight", 1.0),
                x=r["x"], y=r["y"], yaw=r["yaw"],
                margin=r.get("no_rotation_edge_margin"),
                exclude_boxes=r.get("exclude_boxes"),
                seed=(self.seed + i) if self.seed >= 0 else None,
            ))
        weights = np.array([r.weight for r in self.regions], dtype=np.float64)
        if np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("Los pesos de las regiones deben ser >= 0 y con suma > 0.")
        self._probs = weights / weights.sum()

    # ── Construcción ──────────────────────────────────────────────────────
    @classmethod
    def legacy(cls, cfg: Dict[str, Any]) -> "SpawnSampler":
        """Una sola región con la caja de los parámetros spawn_* (comportamiento histórico)."""
        region = {
            "name": LEGACY_REGION_NAME,
            "weight": 1.0,
            "x": [cfg.get("spawn_x_min", -0.35), cfg.get("spawn_x_max", -0.52)],
            "y": [cfg.get("spawn_y_min", -0.56), cfg.get("spawn_y_max", -1.08)],
            "yaw": [cfg.get("spawn_yaw_min", -3.1415), cfg.get("spawn_yaw_max", 3.1415)],
            "no_rotation_edge_margin": [
                cfg.get("spawn_safe_margin_x", 0.02), cfg.get("spawn_safe_margin_y", 0.02)],
        }
        return cls([region], cfg.get("spawn_z", 0.44), seed=int(cfg.get("spawn_seed", -1)))

    @classmethod
    def from_yaml(cls, path: str, seed: int = -1, repo_root: str = "/ros") -> "SpawnSampler":
        import yaml
        with open(_resolve_path(path, repo_root), "r", encoding="utf-8") as fh:
            spec = yaml.safe_load(fh) or {}
        ex = spec.get("exclude_points") or {}
        return cls(
            regions=spec.get("regions") or [],
            spawn_z=spec.get("spawn_z", 0.44),
            seed=seed,
            feasible_polygon=spec.get("feasible_polygon") or [],
            excluded_points=load_excluded_points(str(ex.get("file", "") or ""), repo_root),
            min_dist_m=float(ex.get("min_dist_m", 0.0)),
            max_rejections=int(spec.get("max_rejections", 1000)),
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], repo_root: str = "/ros") -> "SpawnSampler":
        """Con ``spawn_regions_file`` carga el YAML; si está vacío, usa la caja legacy."""
        path = str(cfg.get("spawn_regions_file", "") or "")
        seed = int(cfg.get("spawn_seed", -1))
        if path:
            return cls.from_yaml(path, seed=seed, repo_root=repo_root)
        return cls.legacy(cfg)

    # ── Muestreo ──────────────────────────────────────────────────────────
    def _rejected(self, region: _Region, x: float, y: float) -> bool:
        if region.in_excluded_box(x, y):
            return True
        if self.feasible_polygon and not _point_in_polygon(x, y, self.feasible_polygon):
            return True
        if self.min_dist_m > 0.0:
            for px, py in self.excluded_points:
                if np.hypot(x - px, y - py) < self.min_dist_m:
                    return True
        return False

    def sample(self) -> Tuple[float, float, float, float, str]:
        """Devuelve (x, y, z, yaw, nombre_de_región)."""
        idx = int(self.rng.choice(len(self.regions), p=self._probs))
        region = self.regions[idx]
        for _ in range(self.max_rejections):
            x, y, yaw = region.draw()
            if not self._rejected(region, x, y):
                return x, y, self.spawn_z, yaw, region.name
        raise RuntimeError(
            f"SpawnSampler: se agotaron {self.max_rejections} rechazos en la región "
            f"'{region.name}'; las exclusiones cubren casi toda la región.")

    # ── Reanudación ───────────────────────────────────────────────────────
    def get_state(self) -> Dict[str, Any]:
        return {
            "rng": self.rng.bit_generator.state,
            "halton_counts": [r.n_drawn for r in self.regions],
        }

    def set_state(self, state: Dict[str, Any]) -> None:
        counts = list(state["halton_counts"])
        if len(counts) != len(self.regions):
            raise ValueError("El estado guardado tiene otro número de regiones.")
        self.rng.bit_generator.state = state["rng"]
        for r, n in zip(self.regions, counts):
            r.halton = qmc.Halton(d=3, scramble=True, seed=r.seed)
            if n > 0:
                r.halton.fast_forward(int(n))
            r.n_drawn = int(n)
