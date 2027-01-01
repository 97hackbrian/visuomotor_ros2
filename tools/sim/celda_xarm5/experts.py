"""Demostradores expertos para «aproximarse y cerrar el gripper». Sin ROS, sin simulador y sin mirar el reloj.

Estado ``q = [x, y, z, inclinación, giro]``: brida en link_base (m, rad). Inclinación 0 = garra vertical; positiva = la punta se adelanta y la
cámara mira hacia el fondo de la mesa. Meta ``goal`` igual (``make_goal``: vertical, o perpendicular a la parte que se toma si está parada), y ``p`` = punto de sujeción
medido en ese instante.
  Pid    fases del recolector actual (pickup_approximate.py): ir arriba, alinear, bajar
  Campo  sistema dinámico autónomo: atractor suave, embudo vertical e inclinación que mantiene el punto de sujeción a la vista
Fundamento y ensayo en números: docs/research/controladores_expertos.md.
"""
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
_P = yaml.safe_load((HERE / "grabacion_params.yaml").read_text())
LIMITES = _P["limites"]
DT, V, W = 0.05, LIMITES["lineal_m_s"], LIMITES["angular_rad_s"]           # 20 Hz y la velocidad máxima de las demostraciones (m/s, rad/s)
TOOL_MAX = 0.170                                                           # lo menos profundo que puede tomar, si inclinada la brida quedaría por debajo de su mínimo
INCLINADA = 0.6                                                            # rad: desde aquí la garra llega de costado (rociador) y el embudo es otro
YAW_MAX = 3.08                                                             # giro de la muñeca que deja el puente (±177°)
TOOL, CLEAR, HOVER = 0.162, 0.185, 0.115                                    # brida a punto de sujeción (centro de la cara plana de los dedos: 141 a 179 mm), brida más
#                                                                             baja SOBRE LA MESA (puntas cerradas a 5-8 mm de ella; manda en las acostadas) y altura de
#                                                                             espera del PID. Con 0,175 los dedos tomaban con la punta y el cuello del recolector se escurría
MESA = 0.020                                                               # superficie de la mesa baja en link_base; elevada, 0,124
CAM, A = np.array([0.1106, 0.0, -0.0167]), math.radians(18.0)              # sensor de color en la brida (cell_params.yaml)
SHOULDER_Z, WRIST, SOFT_REACH = 0.267, (-0.076, 0.097), 0.52               # hombro, muñeca vista desde la brida y extensión cómoda (codo recto: 0,64)
FX, FY, CX, CY = 606.76, 606.48, 321.99, 254.72


@lru_cache(maxsize=1)
def planner():
    """The inverse kinematics that has the mount, the camera and the gripper as part of the robot (self_collision.py), with the distance of the demonstrations. None: the expert does not look at it."""
    if not _P.get("self_collision"):
        return None
    shared = HERE.parents[2] / "visuomotor_bringup" if len(HERE.parents) > 2 else HERE
    sys.path[:0] = [str(HERE), str(shared / "visuomotor_bringup")]
    import self_collision as S
    return S.load(S.find(_P["self_collision"], str(HERE), str(shared / "config/xarm5"))).planner()


def make_goal(p, close_rad, yaw_now=0.0, axis=None, mesa=MESA, mira=None, brida=None, despeje=None):
    """Pose de la brida para cerrar en ``p``. ``mesa``: altura de la superficie en link_base (con la mesa elevada hay que darla: si no, las puntas chocan con ella al cerrar).

    ``axis``: eje de la parte que se toma (vector en link_base), hacia las hojas. La garra es simétrica, pero la cámara no: las hojas quedan siempre adelante (arriba en la
    imagen), como en las demostraciones reales, aunque la muñeca tenga que girar más (usuario, 2026-12-30). Sin ``axis``, el giro más corto.
    Si la parte está parada (el tubo del mango del rociador), la garra llega perpendicular a ella y no desde arriba. El xArm5 solo se inclina en su propio plano, así que
    la inclinación sale de ahí y los dedos se alinean con el giro de la última junta.
    ``mira``: hacia dónde tiene que mirar la cámara al cerrar (hacia adentro de la boca del recolector). La garra llega en esa dirección, y así la cámara termina siempre en el
    mismo ángulo respecto de la herramienta (usuario, 2026-12-31). La brida no baja de ``mesa + CLEAR``: si hace falta, toma menos profundo y después se inclina
    menos. Tampoco puede alinear lo que se sale del plano del brazo. ``desvio`` dice cuánto falta, y el sorteo solo deja poses en que es poco.
    ``brida``: distancia de la brida al punto de sujeción, si la herramienta pide otra (``brida_m`` de cell_params.yaml). ``despeje``: brida más baja sobre la mesa, si pide
    otra (``despeje_m``): los dedos muy abiertos quedan 1 cm más arriba que cerrados, y la tijera que se toma por los dos mangos se escapaba por debajo."""
    brida, bajo = brida or TOOL, despeje or CLEAR
    if mira is not None:
        phi = math.atan2(p[1], p[0])
        er, el = np.array([math.cos(phi), math.sin(phi), 0.0]), np.array([-math.sin(phi), math.cos(phi), 0.0])
        t, up = math.atan2(float(np.dot(mira, er)), -float(mira[2])), mesa + bajo - p[2]
        deep = min(max(up / math.cos(t), brida), max(brida, TOOL_MAX))
        if deep * math.cos(t) < up:
            t = math.copysign(math.acos(min(up / deep, 1.0)), t)
        a, u = math.sin(t) * er - np.array([0, 0, math.cos(t)]), math.cos(t) * er + np.array([0, 0, math.sin(t)])
        yaw = phi + math.atan2(float(np.dot(axis, el)), float(np.dot(axis, u)))                                      # la jaula, del lado de la cámara
        yaw = min(max((yaw + math.pi) % (2 * math.pi) - math.pi, -YAW_MAX), YAW_MAX)
        return np.array([*(np.asarray(p, float) - deep * a), t, yaw])
    if axis is None or abs(axis[2]) < 0.5:                                 # acostada (menos de 30°): garra vertical
        if axis is None:
            yaw = close_rad - math.pi / 2
            yaw -= math.pi * round((yaw - yaw_now) / math.pi)
        else:
            yaw = min(max(math.atan2(axis[1], axis[0]), -YAW_MAX), YAW_MAX)
        return np.array([p[0], p[1], max(p[2] + brida, mesa + bajo), 0.0, yaw])
    phi = math.atan2(p[1], p[0])
    er, el, k = np.array([math.cos(phi), math.sin(phi), 0.0]), np.array([-math.sin(phi), math.cos(phi), 0.0]), np.asarray(axis, float) * math.copysign(1.0, axis[2])
    t = math.atan2(k[2], float(k @ er))
    a, u = math.sin(t) * er - np.array([0, 0, math.cos(t)]), math.cos(t) * er + np.array([0, 0, math.sin(t)])        # hacia donde avanza la garra y su "arriba"
    c = np.cross(k, a)
    r = math.atan2(float(c @ u), -float(c @ el))
    yaw = phi + r - math.pi * round(r / math.pi)                           # con la cámara arriba
    return np.array([*(np.asarray(p, float) - brida * a), t, yaw])


def meta(s, yaw_now=0.0):
    """Pose de la brida para la sujeción ``s`` (el diccionario ``grasp`` del ambiente). Es una sola: el brazo llega, se queda quieto y recién entonces cierra la garra
    (usuario, 2026-12-31: antes, con el recolector, terminaba de bajar mientras cerraba, y se veía como un empujón)."""
    return make_goal(s["xyz_m"], math.radians(s["close_deg"]), yaw_now, s["axis"], s["table_m"], s["facing"], s["flange_m"], s.get("clearance_m"))


def mira_de(quat):
    """Hacia dónde tiene que mirar la cámara, del cuaternión (x, y, z, w) de su marco de sujeción: contra su eje z, que es hacia donde se retira la garra."""
    x, y, z, w = quat
    return -np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def retreat(goal):
    """Hacia dónde se retira la garra desde ``goal`` (vector unitario): arriba si es vertical."""
    r = max(math.hypot(goal[0], goal[1]), 1e-9)
    return np.array([-math.sin(goal[3]) * goal[0] / r, -math.sin(goal[3]) * goal[1] / r, math.cos(goal[3])])


def desvio(goal, mira):
    """Grados entre hacia dónde queda mirando la garra en ``goal`` y hacia dónde tendría que mirar (``mira``)."""
    return math.degrees(math.acos(min(max(-float(retreat(goal) @ np.asarray(mira, float)) / float(np.linalg.norm(mira)), -1.0), 1.0)))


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
        self.plan, self.q = planner(), None
        if self.plan:
            self.plan.rest()                                                # the demonstration before this one leaves no trace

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
        if goal[3] < INCLINADA:
            ref = min(ref, max(ceiling(q) - goal[2], 0.03))
        else:                                                               # inclinada, lo que retrocede la acerca a la base: lo que deje el codo
            ref = min(ref, next((x for x in np.arange(HOVER, 0.045, -0.005) if fold(goal + np.r_[x * out, 0, 0]) > 0.17), 0.045))
        late = abs(goal[4] - q[4])                                          # si la muñeca tuvo que esperar para girar, la garra no baja a la herramienta hasta que termina
        ref = max(ref, HOVER * 0.6 * min(max(late - 0.10, 0.0) / 0.20, 1.0))
        d = e + (min(ref, h + 0.02) - h) * out
        if goal[3] >= INCLINADA:                                                 # y no baja pegada a la base
            d[:2] += 3.0 * max(min(0.26, fold(goal) + 0.5 * side) - fold(q), 0.0) * goal[:2] / max(math.hypot(goal[0], goal[1]), 1e-9)
        n = np.linalg.norm(d)
        v = d / max(n, 1e-9) * V * np.tanh(self.k * n / V)
        if goal[3] >= INCLINADA:                                                 # con el codo plegado las juntas van más rápido: a 2,6 rad/s la caja lo tomó por un choque (C31)
            v = v * np.clip((fold(q) - 0.05) / 0.20, 0.4, 1.0)
        far = np.clip(side / (0.30 if goal[3] < INCLINADA else 0.16), 0, 1)      # inclinada, mira la herramienta hasta más cerca: si no, sale por abajo de la imagen
        far = far * far * (3 - 2 * far)
        lean, yaw = far * self.tilt(q, p, math.atan2(q[1], q[0])) + (1 - far) * goal[3], goal[4]
        if self.plan:
            lean, yaw = self.make_way(q, goal, side, lean)
        w = W * np.tanh(2.2 * np.array([lean - q[3], yaw - q[4]]) / W)
        self.vel += (np.r_[v, w] - self.vel) * (1 - math.exp(-DT / self.tau))
        new = q + self.vel * DT
        if self.plan:                                                       # lo que pide el campo, llevado a las juntas sin que el brazo se acerque a sí mismo
            pose, self.q, note = self.plan.step(self.q, self.mirror(q), self.mirror(new), DT, W, -lean)
            if note:
                new = self.mirror(pose)
                self.vel = (new - q) / DT
        ok = side < 0.002 and abs(h) < 0.002 and abs(q[3] - goal[3]) < 0.02 and abs(q[4] - goal[4]) < 0.02
        self.calm = self.calm + DT if ok else 0.0
        return new, self.calm >= 0.4

    @staticmethod
    def mirror(q):
        """Between the lean of the experts and the pitch of the bridge: the same angle with the other sign."""
        return np.array([*q[:3], -q[3], q[4]])

    def make_way(self, q, goal, side, lean):
        """Lean and turn to go for now, with the mount in mind: where it does not fit yet, the turn waits; next to the tool, the gripper leans a little if that lets it through."""
        az = math.atan2(q[1], q[0])
        if self.q is None or not np.allclose(self.plan.arm.forward(self.q)[:3], q[:3], atol=1e-6):
            self.q = self.plan.arm.inverse(self.mirror(q), self.q or [az, -1.0, -1.0, 1.3, az - q[4]])
        if self.q is None:
            raise ValueError(f"the arm does not reach {np.round(q, 3).tolist()}")
        j5 = self.q[4] + (q[4] - goal[4]) + az - self.q[0]                       # yaw = J1 - J5
        turn, more = self.plan.make_way(self.q, self.mirror(q), j5, side < 0.06)
        return lean + more, q[4] - (turn - self.q[4])


EXPERTS = {"pid": Pid, "campo": Campo}
