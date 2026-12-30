"""Demostradores expertos para «aproximarse y cerrar el gripper». Solo numpy: sin ROS, sin simulador y sin mirar el reloj.

Estado ``q = [x, y, z, inclinación, giro]``: brida en link_base (m, rad). Inclinación 0 = garra vertical; positiva = la punta se adelanta y la
cámara mira hacia el fondo de la mesa. Meta ``goal`` igual (``make_goal``: vertical, o perpendicular a la parte que se toma si está parada), y ``p`` = punto de sujeción
medido en ese instante.
  Pid    fases del recolector actual (pickup_approximate.py): ir arriba, alinear, bajar
  Campo  sistema dinámico autónomo: atractor suave, embudo vertical e inclinación que mantiene el punto de sujeción a la vista
Fundamento y ensayo en números: docs/research/controladores_expertos.md.
"""
import math

import numpy as np

DT, V, W = 0.05, 0.15, 1.0                                                 # 20 Hz y los límites del puente (m/s, rad/s)
YAW_MAX = 3.08                                                             # giro de la muñeca que deja el puente (±177°)
TOOL, Z_MIN, HOVER = 0.175, 0.205, 0.115                                    # brida a punto de sujeción, brida más baja, altura de espera del PID
CAM, A = np.array([0.1106, 0.0, -0.0167]), math.radians(18.0)              # sensor de color en la brida (cell_params.yaml)
SHOULDER_Z, WRIST, SOFT_REACH = 0.267, (-0.076, 0.097), 0.52               # hombro, muñeca vista desde la brida y extensión cómoda (codo recto: 0,64)
FX, FY, CX, CY = 606.76, 606.48, 321.99, 254.72


def make_goal(p, close_rad, yaw_now=0.0, axis=None):
    """Pose de la brida para cerrar en ``p``.

    ``axis``: eje de la parte que se toma (vector en link_base), hacia las hojas. La garra es simétrica, pero la cámara no: las hojas quedan siempre adelante (arriba en la
    imagen), como en las demostraciones reales, aunque la muñeca tenga que girar más (usuario, 2026-12-30). Sin ``axis``, el giro más corto.
    Si la parte está parada (el tubo del mango del rociador), la garra llega perpendicular a ella y no desde arriba. El xArm5 solo se inclina en su propio plano, así que
    la inclinación sale de ahí y los dedos se alinean con el giro de la última junta."""
    if axis is None or abs(axis[2]) < 0.17:                                # acostada (menos de 10°): garra vertical
        if axis is None:
            yaw = close_rad - math.pi / 2
            yaw -= math.pi * round((yaw - yaw_now) / math.pi)
        else:
            yaw = min(max(math.atan2(axis[1], axis[0]), -YAW_MAX), YAW_MAX)
        return np.array([p[0], p[1], max(p[2] + TOOL, Z_MIN), 0.0, yaw])
    phi = math.atan2(p[1], p[0])
    er, el, k = np.array([math.cos(phi), math.sin(phi), 0.0]), np.array([-math.sin(phi), math.cos(phi), 0.0]), np.asarray(axis, float) * math.copysign(1.0, axis[2])
    t = math.atan2(k[2], float(k @ er))
    a, u = math.sin(t) * er - np.array([0, 0, math.cos(t)]), math.cos(t) * er + np.array([0, 0, math.sin(t)])        # hacia donde avanza la garra y su "arriba"
    c = np.cross(k, a)
    r = math.atan2(float(c @ u), -float(c @ el))
    yaw = phi + r - math.pi * round(r / math.pi)                           # con la cámara arriba
    return np.array([*(np.asarray(p, float) - TOOL * a), t, yaw])


def retreat(goal):
    """Hacia dónde se retira la garra desde ``goal`` (vector unitario): arriba si es vertical."""
    r = max(math.hypot(goal[0], goal[1]), 1e-9)
    return np.array([-math.sin(goal[3]) * goal[0] / r, -math.sin(goal[3]) * goal[1] / r, math.cos(goal[3])])


def view(q, p):
    """Punto ``p`` en la imagen de la muñeca: columna, fila y profundidad. ``q`` puede ser (5,) o (n, 5)."""
    q = np.atleast_2d(q)
    phi = np.arctan2(q[:, 1], q[:, 0])
    t, r = q[:, 3], q[:, 4] - phi
    d = np.asarray(p, float) - q[:, :3]
    a, b = np.cos(phi) * d[:, 0] + np.sin(phi) * d[:, 1], -np.sin(phi) * d[:, 0] + np.cos(phi) * d[:, 1]       # en el plano del brazo
    a, b, z = np.cos(t) * a + np.sin(t) * d[:, 2], -b, np.sin(t) * a - np.cos(t) * d[:, 2]
    x, y = np.cos(r) * a - np.sin(r) * b - CAM[0], np.sin(r) * a + np.cos(r) * b - CAM[1]
    z = z - CAM[2]
    depth, up = -math.sin(A) * x + math.cos(A) * z, math.cos(A) * x + math.sin(A) * z
    return CX + FX * y / depth, CY - FY * up / depth, depth


def visible(q, p):
    u, v, z = view(q, p)
    return (u > 16) & (u < 624) & (v > 12) & (v < 462) & (z > 0.05)


def ceiling(q):
    """Altura de la brida hasta la que el codo queda lejos de estirarse, con el radio y la inclinación de ``q``. Más arriba, avanzar pide a las juntas más
    velocidad de la que tienen (C24): pasaba con las herramientas altas."""
    c, s = math.cos(q[3]), math.sin(q[3])
    r = math.hypot(q[0], q[1]) + WRIST[0] * c - WRIST[1] * s
    return SHOULDER_Z - WRIST[0] * s - WRIST[1] * c + math.sqrt(max(SOFT_REACH ** 2 - r * r, 0.0))


def fold(q):
    """Distancia del hombro a la muñeca. Por debajo de ~0,15 m el codo queda plegado y avanzar pide a las juntas más velocidad de la que tienen (C24)."""
    c, s = math.cos(q[3]), math.sin(q[3])
    return math.hypot(math.hypot(q[0], q[1]) + WRIST[0] * c - WRIST[1] * s, q[2] + WRIST[0] * s + WRIST[1] * c - SHOULDER_Z)


class Pid:
    """Velocidad proporcional al error, saturada, por fases. Gira recién cuando está arriba de la herramienta."""
    name = "pid"

    def __init__(self):
        self.phase, self.wait = 0, 0.0

    def step(self, q, goal, p):
        tgt = goal.copy()
        if self.phase < 2:
            tgt[:3] = goal[:3] + HOVER * retreat(goal)
        if self.phase == 0:
            tgt[4] = q[4]
        e = tgt - q
        v = 3.0 * e[:3]
        top = V * (0.3 if self.phase < 2 and abs(e[3]) > 0.15 else 1.0)              # despacio mientras endereza la garra
        v = v * min(1.0, top / max(np.linalg.norm(v), 1e-9))
        out = q + np.r_[v, np.clip(3.0 * e[3:], -W, W)] * DT
        near = np.linalg.norm(e[:3]) < (0.010 if self.phase < 2 else 0.002) and np.abs(e[3:]).max() < 0.03
        self.wait = self.wait + DT if near else self.wait
        if near and self.wait >= (0.3, 0.3, 0.4)[self.phase]:
            self.phase, self.wait = self.phase + 1, 0.0
        done = self.phase == 3
        self.phase = min(self.phase, 2)
        return out, done


class Campo:
    """La acción depende solo del estado (posición y velocidad), no del tiempo ni de una fase guardada."""
    name = "campo"
    TILTS = np.linspace(-0.15, 1.0, 116)

    def __init__(self, tau=0.22, k=1.5, row=300.0):
        self.tau, self.k, self.row, self.vel, self.calm = tau, k, row, np.zeros(5), 0.0

    def tilt(self, q, p, yaw):
        """Inclinación con la que el punto de sujeción queda en la fila ``row`` de la imagen."""
        c = np.c_[np.tile(q[:3], (len(self.TILTS), 1)), self.TILTS, np.full(len(self.TILTS), yaw)]
        _, v, z = view(c, p)
        return float(self.TILTS[np.where(z > 0.03, np.abs(v - self.row), 1e9).argmin()])

    def step(self, q, goal, p):
        out = retreat(goal)
        h = float((q[:3] - goal[:3]) @ out)
        e = goal[:3] - q[:3] + h * out                                      # lo que falta para centrarse, y a qué distancia de la meta va
        side = np.linalg.norm(e)
        ref = max(side - 0.004, 0.0) / 0.6                                  # embudo: avanza a medida que se centra
        if goal[3] < 0.17:
            ref = min(ref, max(ceiling(q) - goal[2], 0.03))
        else:                                                               # inclinada, lo que retrocede la acerca a la base: lo que deje el codo
            ref = min(ref, next((x for x in np.arange(HOVER, 0.045, -0.005) if fold(goal + np.r_[x * out, 0, 0]) > 0.17), 0.045))
        d = e + (min(ref, h + 0.02) - h) * out
        if goal[3] >= 0.17:                                                 # y no baja pegada a la base
            d[:2] += 3.0 * max(min(0.26, fold(goal) + 0.5 * side) - fold(q), 0.0) * goal[:2] / max(math.hypot(goal[0], goal[1]), 1e-9)
        n = np.linalg.norm(d)
        v = d / max(n, 1e-9) * V * np.tanh(self.k * n / V)
        far = np.clip(side / (0.30 if goal[3] < 0.17 else 0.16), 0, 1)      # inclinada, mira la herramienta hasta más cerca: si no, sale por abajo de la imagen
        far = far * far * (3 - 2 * far)
        w = W * np.tanh(2.2 * np.array([far * self.tilt(q, p, math.atan2(q[1], q[0])) + (1 - far) * goal[3] - q[3], goal[4] - q[4]]) / W)
        self.vel += (np.r_[v, w] - self.vel) * (1 - math.exp(-DT / self.tau))
        ok = side < 0.002 and abs(h) < 0.002 and abs(q[3] - goal[3]) < 0.02 and abs(q[4] - goal[4]) < 0.02
        self.calm = self.calm + DT if ok else 0.0
        return q + self.vel * DT, self.calm >= 0.4


EXPERTS = {"pid": Pid, "campo": Campo}
