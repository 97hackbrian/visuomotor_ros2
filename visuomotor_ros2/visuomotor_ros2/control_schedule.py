"""Calendario de control en tiempo de simulación (sin ROS).

En headless la cámara publica a ~45 Hz de simulación y ``GymROS2Env.step()`` avanzaba con CADA imagen, así que la
política corría más rápido que los 20 Hz de las demos. ``ControlSchedule`` fija T_k = T_0 + k·período y acepta la
primera imagen con stamp >= T_k - tol (tol = mitad de la mediana del intervalo entre imágenes recientes, tope
período/2): el período medio es exacto aunque la cámara no sea múltiplo del período (alterna intervalos largos y cortos).
"""
import statistics
from collections import deque
from typing import Deque, Optional


class ControlSchedule:
    def __init__(self, period_s: float, max_lag_periods: float = 2.0, history: int = 20):
        self.period = float(period_s)
        self.max_lag_periods = float(max_lag_periods)
        self._stamps: Deque[float] = deque(maxlen=int(history))
        self.t_k: Optional[float] = None
        self.last_obs_stamp: Optional[float] = None
        self.reanchors = 0

    @property
    def enabled(self) -> bool:
        return self.period > 0.0

    def observe(self, stamp: float) -> None:
        """Registra el stamp (s, header) de cada imagen recibida (para estimar su intervalo)."""
        self._stamps.append(float(stamp))

    def tolerance(self) -> float:
        """Mitad de la mediana del intervalo entre imágenes recientes, con tope período/2."""
        st = list(self._stamps)
        diffs = [b - a for a, b in zip(st, st[1:]) if b > a]
        if not diffs:
            return self.period / 2.0
        return min(statistics.median(diffs) / 2.0, self.period / 2.0)

    def anchor(self, t0: float) -> None:
        """Inicio de episodio: T_0 = stamp de la imagen de la observación del reset."""
        self.t_k = float(t0)
        self.last_obs_stamp = float(t0)
        self.reanchors = 0

    def begin_step(self, latest_stamp: Optional[float]) -> None:
        """T_k += período; si la imagen más reciente ya va más de ``max_lag_periods`` períodos adelante (atasco),
        re-ancla T_k a ese stamp y cuenta el evento."""
        self.t_k += self.period
        if latest_stamp is not None and latest_stamp - self.t_k > self.max_lag_periods * self.period:
            self.t_k = float(latest_stamp)
            self.reanchors += 1

    def accept(self, stamp: Optional[float]) -> bool:
        """¿Sirve esta imagen para el paso actual? (nueva y con stamp >= T_k - tol)."""
        if stamp is None or (self.last_obs_stamp is not None and stamp <= self.last_obs_stamp):
            return False
        return stamp >= self.t_k - self.tolerance()

    def commit(self, stamp: float) -> float:
        """Registra la imagen usada; devuelve el dt de simulación respecto de la observación anterior."""
        dt = 0.0 if self.last_obs_stamp is None else float(stamp) - self.last_obs_stamp
        self.last_obs_stamp = float(stamp)
        return dt
