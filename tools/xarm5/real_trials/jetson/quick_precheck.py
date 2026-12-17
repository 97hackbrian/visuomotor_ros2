"""Lógica pura (sin ROS) del prechequeo mínimo del flujo rápido (QUICK=1); la usa monitor.py --quick-precheck.

HOME3 y la forma de medir la distancia son las de preflight.py (norma euclídea del TCP a HOME3, en mm).
"""
import numpy as np

HOME3 = np.array([0.15005, -0.00004, 0.75001])
MAX_HOME3_MM = 20.0


def home3_dist_mm(pos_xyz):
    """Distancia (mm) del TCP a HOME3."""
    return float(np.linalg.norm(np.asarray(pos_xyz, dtype=float) - HOME3) * 1000.0)


def quick_failures(img_ok, pos_xyz, max_mm=MAX_HOME3_MM):
    """Lista de textos de lo que falla (vacía = pasa). pos_xyz None = sin TF."""
    fails = []
    if not img_ok:
        fails.append("sin imagen de color")
    if pos_xyz is None:
        fails.append("sin TF link_base->xarm_tcp")
    else:
        d = home3_dist_mm(pos_xyz)
        if not d <= max_mm:
            fails.append("TCP a %.1f mm de HOME3 (máx %.0f mm)" % (d, max_mm))
    return fails
