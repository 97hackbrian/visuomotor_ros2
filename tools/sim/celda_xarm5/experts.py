"""Demostradores expertos para «aproximarse y cerrar el gripper». Solo numpy: sin ROS, sin simulador y sin mirar el reloj.

Estado ``q = [x, y, z, inclinación, giro]``: brida en link_base (m, rad). Inclinación 0 = garra vertical; positiva = la punta se adelanta y la
cámara mira hacia el fondo de la mesa. Meta ``goal`` igual, y ``p`` = punto de sujeción medido en ese instante.
  Pid    fases del recolector actual (pickup_approximate.py): ir arriba, alinear, bajar
  Campo  sistema dinámico autónomo: atractor suave, embudo vertical e inclinación que mantiene el punto de sujeción a la vista
Fundamento y ensayo en números: docs/research/controladores_expertos.md.
"""
import math

import numpy as np

DT, V, W = 0.05, 0.15, 1.0                                                 # 20 Hz y los límites del puente (m/s, rad/s)
TOOL, Z_MIN, HOVER = 0.175, 0.205, 0.115                                    # brida a punto de sujeción, brida más baja, altura de espera del PID
CAM, A = np.array([0.1106, 0.0, -0.0167]), math.radians(18.0)              # sensor de color en la brida (cell_params.yaml)
SHOULDER_Z, WRIST, SOFT_REACH = 0.267, (-0.076, 0.097), 0.52               # hombro, muñeca vista desde la brida y extensión cómoda (codo recto: 0,64)
FX, FY, CX, CY = 606.76, 606.48, 321.99, 254.72


def make_goal(p, close_rad, yaw_now=0.0):
    """Pose de la brida para cerrar en ``p``. El gripper es simétrico: de los dos giros posibles, el más cercano al actual."""
    yaw = close_rad - math.pi / 2
    yaw -= math.pi * round((yaw - yaw_now) / math.pi)
    return np.array([p[0], p[1], max(p[2] + TOOL, Z_MIN), 0.0, yaw])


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


class Pid:
    """Velocidad proporcional al error, saturada, por fases. Gira recién cuando está arriba de la herramienta."""
    name = "pid"

    def __init__(self):
        self.phase, self.wait = 0, 0.0

    def step(self, q, goal, p):
        tgt = goal.copy()
        if self.phase < 2:
            tgt[2] = goal[2] + HOVER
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
        e = goal[:2] - q[:2]
        side = np.linalg.norm(e)
        z_ref = goal[2] + max(side - 0.004, 0.0) / 0.6                      # embudo: baja a medida que se centra
        z_ref = min(z_ref, max(ceiling(q), goal[2] + 0.03))
        d = np.r_[e, min(z_ref, q[2] + 0.02) - q[2]]
        n = np.linalg.norm(d)
        v = d / max(n, 1e-9) * V * np.tanh(self.k * n / V)
        far = np.clip(side / 0.30, 0, 1)
        far = far * far * (3 - 2 * far)
        w = W * np.tanh(2.2 * np.array([far * self.tilt(q, p, math.atan2(q[1], q[0])) - q[3], goal[4] - q[4]]) / W)
        self.vel += (np.r_[v, w] - self.vel) * (1 - math.exp(-DT / self.tau))
        ok = side < 0.002 and abs(q[2] - goal[2]) < 0.002 and abs(q[3]) < 0.02 and abs(q[4] - goal[4]) < 0.02
        self.calm = self.calm + DT if ok else 0.0
        return q + self.vel * DT, self.calm >= 0.4


EXPERTS = {"pid": Pid, "campo": Campo}
