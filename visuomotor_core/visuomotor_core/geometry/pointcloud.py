"""Nube de puntos de entrada de la política (5b): definición ÚNICA para entrenamiento, evaluación y robot.

La nube sale de la profundidad alineada al color y vive en el marco ÓPTICO de la cámara (x a la derecha, y hacia abajo,
z hacia adelante; egocéntrica, sin pose del robot). Un solo camino de código la calcula:

* ``ZarrDataset`` (entrenamiento y evaluación offline) desde el array ``depth`` ya reducido a 256 x 256;
* ``policy_node`` (robot) desde la profundidad de 640 x 480 del tópico ``aligned_depth_to_color``, reducida con
  :func:`resize_depth` (la misma función y el mismo ``cv2.INTER_NEAREST`` con que se armó el dataset).

Pasos (:func:`build_cloud_frame`):

1. profundidad uint16 en mm (0 = sin dato); opcionalmente, huecos por bloques (solo entrenamiento);
2. píxeles válidos = con dato y z dentro de ``[z_min_m, z_max_m]`` (recorte por rango de cámara, sin pose);
3. muestreo uniforme de ``n_points`` píxeles válidos (sin reposición; con menos válidos se rellena con ceros);
4. escala global y ruido en z (solo entrenamiento) y retroproyección con la intrínseca K de la imagen de 256 x 256.

Convención de píxel: la columna ``u`` y la fila ``v`` son índices enteros (centro del píxel = su índice), igual que
``tools/xarm5/combined_dataset_lib.py``. No importa ROS ni torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

Intrinsics = Tuple[float, float, float, float]  # (fx, fy, cx, cy) en píxeles


@dataclass(frozen=True)
class PointCloudParams:
    """Parámetros de la nube (los mismos en entrenamiento y despliegue; viajan en ``config.json`` del checkpoint).

    Atributos:
        n_points: puntos por cuadro (por defecto 1024).
        min_points: mínimo de puntos válidos para que el cuadro cuente como «con nube» (indicador 1; por defecto 64).
        z_min_m, z_max_m: rango de z de cámara en metros que se conserva (por defecto 0,12 a 1,0 m).
        depth_scale: factor que corrige la escala de la profundidad del sensor (por defecto 0,986, ver conocimiento 22).
        depth_unit_m: metros por unidad del array uint16 (formato del dataset y del tópico: 0,001 = mm).
    """

    n_points: int = 1024
    min_points: int = 64
    z_min_m: float = 0.12
    z_max_m: float = 1.0
    depth_scale: float = 0.986
    depth_unit_m: float = 0.001

    @classmethod
    def from_config(cls, cfg) -> "PointCloudParams":
        """Lee los campos ``point_cloud_*`` de un ``DiffusionConfig`` (o de cualquier objeto con esos atributos)."""
        z_min, z_max = cfg.point_cloud_z_range_m
        return cls(n_points=int(cfg.point_cloud_n_points), min_points=int(cfg.point_cloud_min_points),
                   z_min_m=float(z_min), z_max_m=float(z_max), depth_scale=float(cfg.point_cloud_depth_scale))


@dataclass(frozen=True)
class PointCloudAugment:
    """Aumentos de la nube, SOLO en entrenamiento (Rasool et al. 2026: los huecos dañan más que el ruido).

    Atributos:
        hole_blocks_max: se tapan de 0 a este número de rectángulos de la profundidad (0 = sin huecos).
        hole_size_px: (mínimo, máximo) del lado de cada rectángulo, en píxeles de la imagen de 256 x 256.
        noise_sigma_ref_m: sigma del ruido gaussiano en z a ``noise_ref_z_m`` (0 = sin ruido); crece con z².
        noise_ref_z_m: z de referencia del ruido, en metros.
        scale_jitter: la z de todo el cuadro se multiplica por ``1 + U(-j, j)`` (incertidumbre de escala).
        modality_dropout_p: probabilidad POR MUESTRA de que sus cuadros de observación queden todos SIN nube (indicador 0;
            el corte del stream de profundidad en el robot). La sortea el dataset (:func:`sample_without_cloud`).
        frame_dropout_p: probabilidad POR CUADRO, independiente, de que un solo cuadro quede sin nube (desincronizaciones
            sueltas). La sortea :func:`build_cloud_frame`.
    """

    hole_blocks_max: int = 3
    hole_size_px: Tuple[int, int] = (8, 32)
    noise_sigma_ref_m: float = 0.0021
    noise_ref_z_m: float = 0.8
    scale_jitter: float = 0.01
    modality_dropout_p: float = 0.15
    frame_dropout_p: float = 0.05


# ----------------------------------------------------------------------------------------------------------------------
# Intrínseca y reducción de la profundidad
# ----------------------------------------------------------------------------------------------------------------------
def scale_intrinsics(k9: Sequence[float], src_width: int, src_height: int, size: int = 256) -> List[float]:
    """K (9 valores, por filas) de la imagen ``src_width x src_height`` llevada a ``size x size`` (centro de píxel).

    Misma convención que ``k256_from_k640`` del armado del dataset: ``c' = (c + 0.5) * s - 0.5`` con ``s = size / lado``.
    """
    fx, cx, fy, cy = float(k9[0]), float(k9[2]), float(k9[4]), float(k9[5])
    sx, sy = size / float(src_width), size / float(src_height)
    return [fx * sx, 0.0, (cx + 0.5) * sx - 0.5, 0.0, fy * sy, (cy + 0.5) * sy - 0.5, 0.0, 0.0, 1.0]


def intrinsics_from_k9(k9: Sequence[float]) -> Intrinsics:
    """(fx, fy, cx, cy) de una K de 9 valores por filas."""
    return float(k9[0]), float(k9[4]), float(k9[2]), float(k9[5])


def resize_depth(depth: np.ndarray, size: int = 256) -> np.ndarray:
    """Reduce la profundidad ``(H, W)`` a ``(size, size)`` con ``cv2.INTER_NEAREST`` (nunca interpola valores).

    Es la reducción con que se armó el dataset único; el robot DEBE usar esta misma función. Si ya tiene ese tamaño
    se devuelve tal cual.
    """
    if depth.shape == (size, size):
        return depth
    import cv2  # import diferido: solo hace falta con profundidad de otro tamaño

    return cv2.resize(depth, (size, size), interpolation=cv2.INTER_NEAREST)


# ----------------------------------------------------------------------------------------------------------------------
# Retroproyección y muestreo
# ----------------------------------------------------------------------------------------------------------------------
def backproject_pixels(rows: np.ndarray, cols: np.ndarray, z_m: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """Pixeles ``(fila v, columna u)`` con z en metros -> puntos ``(n, 3)`` float32 en el marco óptico."""
    fx, fy, cx, cy = intr
    z = np.asarray(z_m, dtype=np.float64)
    x = (np.asarray(cols, dtype=np.float64) - cx) / fx * z
    y = (np.asarray(rows, dtype=np.float64) - cy) / fy * z
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def project_points(points: np.ndarray, intr: Intrinsics) -> Tuple[np.ndarray, np.ndarray]:
    """Inversa de :func:`backproject_pixels`: puntos ``(n, 3)`` -> (columna u, fila v) de punto flotante."""
    fx, fy, cx, cy = intr
    z = points[..., 2].astype(np.float64)
    return points[..., 0] / z * fx + cx, points[..., 1] / z * fy + cy


def valid_pixel_mask(depth_mm: np.ndarray, params: PointCloudParams) -> np.ndarray:
    """Máscara ``(H, W)`` de píxeles con dato (> 0) y z corregida dentro de ``[z_min_m, z_max_m]``."""
    z = depth_mm.astype(np.float64) * (params.depth_unit_m * params.depth_scale)
    return (depth_mm > 0) & (z >= params.z_min_m) & (z <= params.z_max_m)


def add_depth_holes(depth_mm: np.ndarray, rng: np.random.Generator, aug: PointCloudAugment) -> np.ndarray:
    """Copia de la profundidad con 0..``hole_blocks_max`` rectángulos puestos a 0 (superficies negras o brillantes)."""
    out = depth_mm.copy()
    height, width = out.shape
    lo, hi = aug.hole_size_px
    for _ in range(int(rng.integers(0, aug.hole_blocks_max + 1))):
        bh, bw = int(rng.integers(lo, hi + 1)), int(rng.integers(lo, hi + 1))
        top, left = int(rng.integers(0, max(1, height - bh + 1))), int(rng.integers(0, max(1, width - bw + 1)))
        out[top:top + bh, left:left + bw] = 0
    return out


def empty_cloud(n_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cuadro SIN nube: ``points (n, 3)`` en ceros y ``valid (n,)`` en False."""
    return np.zeros((n_points, 3), dtype=np.float32), np.zeros(n_points, dtype=bool)


def build_cloud_frame(depth_mm: np.ndarray, k9: Sequence[float], params: PointCloudParams,
                      rng: np.random.Generator, augment: Optional[PointCloudAugment] = None
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Nube de un cuadro desde su profundidad de 256 x 256.

    Args:
        depth_mm: ``(256, 256)`` uint16 en mm alineada al color, 0 = inválido (ver :func:`resize_depth`).
        k9: K de esa imagen de 256 x 256, 9 valores por filas (atributo ``camera_K_256`` o :func:`scale_intrinsics`).
        params: parámetros de la nube.
        rng: generador del muestreo (y de los aumentos); con la misma semilla, el mismo resultado.
        augment: aumentos de entrenamiento o ``None`` (evaluación y robot: sin aumentos).

    Returns:
        ``points (n_points, 3)`` float32 en metros (marco óptico) y ``valid (n_points,)`` bool. Los puntos válidos van
        primero; el relleno son ceros con ``valid`` False. Con el abandono de la modalidad, todo el cuadro es vacío.
    """
    if augment is not None and rng.random() < augment.frame_dropout_p:
        return empty_cloud(params.n_points)
    if augment is not None and augment.hole_blocks_max > 0:
        depth_mm = add_depth_holes(depth_mm, rng, augment)
    flat = np.flatnonzero(valid_pixel_mask(depth_mm, params).ravel())
    if flat.size > params.n_points:
        flat = rng.choice(flat, size=params.n_points, replace=False)
    rows, cols = np.divmod(flat, depth_mm.shape[1])
    z = depth_mm.ravel()[flat].astype(np.float64) * (params.depth_unit_m * params.depth_scale)
    if augment is not None:
        z = _perturb_z(z, rng, augment)
    points, valid = empty_cloud(params.n_points)
    points[:flat.size] = backproject_pixels(rows, cols, z, intrinsics_from_k9(k9))
    valid[:flat.size] = True
    return points, valid


def _perturb_z(z: np.ndarray, rng: np.random.Generator, aug: PointCloudAugment) -> np.ndarray:
    """Escala global del cuadro y ruido gaussiano con sigma(z) = ``noise_sigma_ref_m`` * (z / ``noise_ref_z_m``)²."""
    if aug.scale_jitter > 0:
        z = z * (1.0 + rng.uniform(-aug.scale_jitter, aug.scale_jitter))
    if aug.noise_sigma_ref_m > 0:
        z = z + rng.normal(0.0, 1.0, size=z.shape) * aug.noise_sigma_ref_m * (z / aug.noise_ref_z_m) ** 2
    return z


def sample_without_cloud(rng: np.random.Generator, augment: Optional[PointCloudAugment]) -> bool:
    """True si TODOS los cuadros de la muestra deben quedar sin nube (abandono de la modalidad, solo entrenamiento)."""
    return augment is not None and bool(rng.random() < augment.modality_dropout_p)


def frame_rng(seed: int, episode_index: int, frame_index: int) -> np.random.Generator:
    """Generador determinista por (semilla, episodio, cuadro): la evaluación offline repite exactamente la misma nube."""
    return np.random.default_rng([int(seed), int(episode_index), int(frame_index)])


def has_cloud(valid: np.ndarray, min_points: int) -> np.ndarray:
    """Indicador de nube por cuadro: True si ``valid [..., n_points]`` trae al menos ``min_points`` puntos válidos."""
    return valid.sum(axis=-1) >= int(min_points)


def cloud_sequence(depths_mm: np.ndarray, k9: Sequence[float], params: PointCloudParams, seed: int = 0,
                   episode_id: int = 0, first_frame: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Nubes deterministas (sin aumentos) de varios cuadros: ``depths_mm (T, 256, 256)`` -> ``(T, N, 3)`` y ``(T, N)``.

    El cuadro ``i`` usa ``frame_rng(seed, episode_id, first_frame + i)``, la misma semilla que el dataset en evaluación.
    Para las herramientas offline (reproducción, barridos, diagnósticos).
    """
    clouds = [build_cloud_frame(d, k9, params, frame_rng(seed, episode_id, first_frame + i))
              for i, d in enumerate(depths_mm)]
    return np.stack([c[0] for c in clouds]), np.stack([c[1] for c in clouds])
