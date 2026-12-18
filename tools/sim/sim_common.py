"""Funciones comunes de tools/sim (antes duplicadas en varias herramientas).

Solo biblioteca estándar en el nivel del módulo: lo importan herramientas livianas (rl_status, rl_monitor,
rl_supervisor_logic). Lo que necesite numpy lo importa dentro de la función.
"""
from __future__ import annotations

import hashlib
import math
import os
from typing import Optional, Sequence, Tuple

# Cuantil 0,975 de la normal estándar (equivale a scipy.stats.norm.ppf(0.975))
Z95 = 1.959963984540054


def to_float(v) -> float:
    """Convierte a float; NaN si está vacío, es None o no es número."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def wilson(k: int, n: int, z: float = Z95) -> Tuple[float, float, float]:
    """Proporción e IC de Wilson. Devuelve (p, lo, hi); NaN si n = 0."""
    if n <= 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    # Con k = 0 (o k = n) el límite es exactamente 0 (o 1); la resta en coma flotante deja ~1e-18 y un yerr negativo
    lo = 0.0 if k == 0 else max(0.0, c - h)
    hi = 1.0 if k == n else min(1.0, c + h)
    return p, lo, hi


def mtime(path) -> Optional[float]:
    """Fecha de modificación del archivo; None si no existe o no se puede leer."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def sha256_file(path) -> str:
    """SHA-256 hexadecimal de un archivo, leído por bloques de 1 MiB."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tcp_from_pose(pos: Sequence[float], quat_xyzw: Sequence[float], tcp_offset_m: float):
    """TCP = brida + offset sobre su eje z (como GymROS2Env); normaliza el cuaternión si su norma > 1e-6."""
    import numpy as np

    qx, qy, qz, qw = [float(v) for v in quat_xyzw]
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n > 1e-6:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    vz = np.array([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)])
    return np.asarray(pos, float) + vz * float(tcp_offset_m)
