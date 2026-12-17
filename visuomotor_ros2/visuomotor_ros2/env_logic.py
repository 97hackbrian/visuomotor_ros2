"""Lógica pura (sin ROS) de ``GymROS2Env``: hemisferio del cuaternión, convergencia del reset y parámetros del controlador."""
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

QUATERNION_HEMISPHERES = ("none", "qw_positive")


def apply_quaternion_hemisphere(q: Sequence[float], mode: str) -> np.ndarray:
    """``none`` deja q igual; ``qw_positive`` la niega si qw < 0 (como v7 y policy_node). q = [qx, qy, qz, qw]."""
    if mode not in QUATERNION_HEMISPHERES:
        raise ValueError(f"state_quaternion_hemisphere inválido: {mode!r} (use {' | '.join(QUATERNION_HEMISPHERES)})")
    q = np.asarray(q, dtype=np.float32).copy()
    if mode == "qw_positive" and q[3] < 0.0:
        q = -q
    return q


def quat_angle_deg(q_a: Sequence[float], q_b: Sequence[float]) -> float:
    """Ángulo [grados] entre dos orientaciones (cuaterniones xyzw; q y -q son la misma)."""
    a, b = np.asarray(q_a, float), np.asarray(q_b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 180.0
    d = min(1.0, abs(float(np.dot(a, b)) / (na * nb)))
    return math.degrees(2.0 * math.acos(d))


class HomeConvergence:
    """Convergencia a HOME en tiempo de simulación.

    Termina (``converged``) cuando el error de posición < ``tol_m`` y el de ángulo < ``tol_deg`` se sostienen durante
    ``settle_s`` de simulación; ``timeout`` al pasar ``timeout_s`` desde la primera actualización.
    """

    def __init__(self, tol_m: float, tol_deg: float, settle_s: float, timeout_s: float):
        self.tol_m, self.tol_deg, self.settle_s, self.timeout_s = tol_m, tol_deg, settle_s, timeout_s
        self.t0: Optional[float] = None
        self.t_ok: Optional[float] = None

    def update(self, sim_t: float, pos_err_m: float, ang_err_deg: float) -> str:
        if self.t0 is None:
            self.t0 = sim_t
        if pos_err_m < self.tol_m and ang_err_deg < self.tol_deg:
            if self.t_ok is None:
                self.t_ok = sim_t
            if sim_t - self.t_ok >= self.settle_s:
                return "converged"
        else:
            self.t_ok = None
        if sim_t - self.t0 >= self.timeout_s:
            return "timeout"
        return "running"


def wrap_joint_targets(q: Sequence[float], eps_rad: float = 0.01) -> Tuple[np.ndarray, bool]:
    """Lleva cada junta a (-pi, pi] con atan2(sin, cos) (misma pose). ``needed`` = alguna difiere en más de ``eps_rad``."""
    q = np.asarray(q, dtype=float)
    targets = np.arctan2(np.sin(q), np.cos(q))
    return targets, bool(np.max(np.abs(q - targets)) > eps_rad)


def home_unwind_needed(q: Sequence[float], home: Sequence[float], trigger_rad: float) -> bool:
    """¿Alguna junta difiere del destino HOME (SIN módulo) en más de ``trigger_rad``? (detecta vueltas y la muñeca volteada)."""
    return bool(np.max(np.abs(np.asarray(q, float) - np.asarray(home, float))) > trigger_rad)


def joint_unwind_error_deg(q: Sequence[float], targets: Sequence[float]) -> float:
    """Error máximo SIN módulo [grados] contra el destino (el módulo escondería una vuelta entera)."""
    return float(np.degrees(np.max(np.abs(np.asarray(q, float) - np.asarray(targets, float)))))


def should_publish(stamp: float, last_pub: Optional[float], period: float, tol: float) -> bool:
    """¿Toca publicar HOME con esta imagen? Una vez por período de control (con la tolerancia del calendario)."""
    return last_pub is None or stamp >= last_pub + period - tol


def wall_cap_s(sim_limit_s: float, minimum: float = 60.0, factor: float = 10.0) -> float:
    """Tope de pared (para no colgarse si la simulación muere): ``factor`` veces el tope sim y como mínimo ``minimum``."""
    return max(minimum, factor * sim_limit_s)


def validate_controller_params(names: Sequence, values: Sequence) -> List[Tuple[str, float]]:
    """Pares (nombre, valor) del controlador. Vacío o centinela ([""] / [0.0] sin nombres) = no tocar nada.

    Largos distintos o nombres vacíos mezclados con válidos -> ``ValueError``."""
    names = [str(n) for n in (names or [])]
    values = [float(v) for v in (values or [])]
    if not any(n.strip() for n in names):
        if values and values != [0.0]:
            raise ValueError("controller_param_values sin controller_param_names")
        return []
    if len(names) != len(values):
        raise ValueError(f"controller_param_names ({len(names)}) y controller_param_values ({len(values)}) deben tener el mismo largo")
    if any(not n.strip() for n in names):
        raise ValueError("controller_param_names tiene nombres vacíos")
    return list(zip([n.strip() for n in names], values))


class SpawnInvalidError(RuntimeError):
    """El objeto no quedó apoyado sobre la mesa tras el respawn (cayó, se alzó o se inclinó) y se agotaron los reintentos."""

    def __init__(self, pose, dz_m: float, tilt_deg: float, reason: str, message: str = ""):
        self.pose = None if pose is None else tuple(float(v) for v in pose)
        self.dz_m = float(dz_m)
        self.tilt_deg = float(tilt_deg)
        self.reason = str(reason)
        super().__init__(message or f"spawn inválido ({self.reason}): pose={self.pose} dz={self.dz_m:+.3f} m tilt={self.tilt_deg:.1f} deg")


def _local_up(q_xyzw) -> np.ndarray:
    """Vertical del marco base expresada en los ejes del objeto: ``R(q)^T @ [0, 0, 1]`` (q = [x, y, z, w])."""
    x, y, z, w = (float(v) for v in np.asarray(q_xyzw, dtype=np.float64) / np.linalg.norm(q_xyzw))
    # Tercera fila de R(q) = tercera columna de R^T: la vertical vista desde el objeto
    return np.array([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)])


def check_spawn_rest(pos_lb, q_xyzw, rest_z_m: float, rest_q_xyzw, max_dz_m: float,
                     max_tilt_deg: float) -> Tuple[bool, float, float, str]:
    """Comprueba que el objeto quedó apoyado en la mesa tras el respawn.

    ``dz = pos_z - rest_z_m``; la inclinación es el ángulo entre la vertical del marco base vista desde el objeto
    para la referencia y para la medida (invariante al giro alrededor de la vertical, es decir, al yaw).
    Devuelve ``(ok, dz_m, tilt_deg, reason)`` con reason en {"ok", "fell", "raised", "tilted"}.
    """
    dz = float(np.asarray(pos_lb, dtype=np.float64)[2]) - float(rest_z_m)
    cos = float(np.clip(np.dot(_local_up(rest_q_xyzw), _local_up(q_xyzw)), -1.0, 1.0))
    tilt = math.degrees(math.acos(cos))
    if dz < -float(max_dz_m):
        return False, dz, tilt, "fell"
    if dz > float(max_dz_m):
        return False, dz, tilt, "raised"
    if tilt > float(max_tilt_deg):
        return False, dz, tilt, "tilted"
    return True, dz, tilt, "ok"
