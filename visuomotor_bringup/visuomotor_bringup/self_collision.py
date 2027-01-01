"""How far every part of the arm is from the rest of it, and an inverse kinematics that keeps that distance.

The controller of the xArm5, its driver and the old bridge only know a bare flange. Here the camera mount, the camera and the gripper are part of the robot, with their real shapes, and so are its own links:
  Arm              kinematics of the xArm5: joints <-> pose of the flange [x, y, z, pitch, yaw]
  CollisionModel   distance between the parts of the robot for some joint angles, and how each joint changes it
  SafeIK           next pose of the flange toward the one asked for, without any part getting closer than ``min_distance``: the position goes on along its line, and the turn of the wrist and the lean of the gripper
                   make room for it. ``joint_path`` does the same for the moves between joint angles (HOME)
The shapes come from meshes (tools/xarm5/collision/build_collision_model.sh): another mount is another mesh and one command, with no changes here. As in MoveIt: every pair of parts that can touch, joined ones aside,
with a minimum distance. Unlike MoveIt Servo, which slows down and stops, this looks for another posture.

Only numpy and PyYAML, Python 3.8 and no ROS: the bridge of the real robot, the simulated one and the expert of the demonstrations run this very file.
"""
import ctypes
import json
import math
import os

import numpy as np

_C = None                                       # the inner loops in C (src/self_collision.c), if ``use_library`` finds them; without them, the same numbers with numpy
SPEED = "slower: joint speed"
EDGE = 0.10                                     # m: the grids go this far beyond each link (build_collision_model.py)


def use_library(path):
    """Loads the inner loops in C. The bridge does; where they are not built (Isaac's container), everything works the same with numpy. Returns whether they are in use."""
    global _C
    _C = None
    if path and os.path.isfile(path):
        _C = ctypes.PyDLL(path)                                            # it keeps Python's turn: a tenth of a millisecond is less than what it takes to get it back from the other threads
        _C.sc_value.restype = ctypes.c_double
    return _C is not None


def _at(a):
    return ctypes.c_void_p(a.ctypes.data)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _turn(a, v):
    """Vector (r, z) of the plane of the arm, turned by ``a`` about its lateral axis."""
    c, s = math.cos(a), math.sin(a)
    return v[0] * c + v[1] * s, -v[0] * s + v[1] * c


class Arm:
    """The xArm5 from the origins of its joints (URDF). Pose of the flange: [x, y, z, pitch, yaw] in link_base, as in the ``arm_plane`` mode of the bridge: pitch in the vertical plane of the arm (0 = gripper straight
    down) and yaw of the tool, which here is continuous: yaw = J1 - J5."""

    def __init__(self, origins, lower, upper):
        o = np.asarray(origins, float)
        self.origins, self.lower, self.upper = o, [float(v) for v in lower], [float(v) for v in upper]
        self.shoulder, self.arm, self.fore, self.hand = float(o[0, 2, 3]), (o[2, 0, 3], -o[2, 1, 3]), (o[3, 0, 3], -o[3, 1, 3]), (o[4, 0, 3], -o[4, 1, 3])

    def _elbow(self, q):
        """Shoulder, elbow, wrist and flange in the plane of the arm (r, z)."""
        a, b = q[1], q[1] + q[2]
        p = [(0.0, self.shoulder)]
        for turn, part in ((a, self.arm), (b, self.fore), (b + q[3], self.hand)):
            d = _turn(turn, part)
            p.append((p[-1][0] + d[0], p[-1][1] + d[1]))
        return p

    def forward(self, q):
        r, z = self._elbow(q)[3]
        return np.array([r * math.cos(q[0]), r * math.sin(q[0]), z, q[1] + q[2] + q[3], q[0] - q[4]])

    def inverse(self, pose, near):
        """Joints for a pose of the flange: of the solutions inside the joint limits, the one closest to ``near``. None if there is none."""
        x, y, z, pitch, yaw = (float(v) for v in pose)
        az = math.atan2(y, x)
        az += 2 * math.pi * round((near[0] - az) / (2 * math.pi))
        j5 = az - yaw
        j5 += 2 * math.pi * round((near[4] - j5) / (2 * math.pi))
        h = _turn(pitch, self.hand)
        r, up = math.hypot(x, y) - h[0], z - self.shoulder - h[1]
        l1, l2, d = math.hypot(*self.arm), math.hypot(*self.fore), math.hypot(r, up)
        if not abs(l1 - l2) < d < l1 + l2:
            return None
        a1, a2, base = math.atan2(*self.arm), math.atan2(*self.fore), math.atan2(r, up)
        k, best = math.acos(max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d)))), None
        for side in (-1.0, 1.0):
            t = base + side * k
            j2 = wrap(t - a1)
            j3 = wrap(math.atan2(r - l1 * math.sin(t), up - l1 * math.cos(t)) - a2 - j2)
            for more in (-2 * math.pi, 0.0, 2 * math.pi):
                q = [az, j2, j3 + more, 0.0, j5]
                q[3] = wrap(pitch - q[1] - q[2])
                if all(lo - 1e-9 <= v <= hi + 1e-9 for v, lo, hi in zip(q, self.lower, self.upper)):
                    cost = sum(abs(u - v) for u, v in zip(q, near))
                    if best is None or cost < best[0]:
                        best = (cost, q)
        return best[1] if best else None

    def jacobian(self, q):
        """How the pose of the flange changes with each joint (5 x 5)."""
        p = self._elbow(q)
        (r, z), c, s = p[3], math.cos(q[0]), math.sin(q[0])
        J = np.zeros((5, 5))
        J[:, 0] = -r * s, r * c, 0.0, 0.0, 1.0
        for k in (1, 2, 3):
            dr, dz = z - p[k - 1][1], -(r - p[k - 1][0])
            J[:, k] = dr * c, dr * s, dz, 1.0, 0.0
        J[4, 4] = -1.0
        return J

    def between(self, q):
        """{(i, j): 4 x 4 pose of link j in the frame of link i}, for every i < j; 0 is the base."""
        A, out = [], {}
        for o, a in zip(self.origins, q):
            c, s, M = math.cos(a), math.sin(a), o.copy()
            M[:, 0], M[:, 1] = c * o[:, 0] + s * o[:, 1], c * o[:, 1] - s * o[:, 0]
            A.append(M)
        for i in range(5):
            M = A[i]
            out[i, i + 1] = M
            for j in range(i + 1, 5):
                M = M @ A[j]
                out[i, j + 1] = M
        return out


def _groups(P, size=32):
    """The points in groups of ``size`` neighbours (n, size, 3), cutting in half again and again across the longest side."""
    todo, out = [P], []
    while todo:
        p = todo.pop()
        if len(p) <= size:
            out.append(np.concatenate([p, np.repeat(p[-1:], size - len(p), 0)]))
            continue
        p = p[np.argsort(p[:, int((p.max(0) - p.min(0)).argmax())])]
        cut = max(size, (len(p) // size + 1) // 2 * size)
        todo += [p[:cut], p[cut:]]
    return np.array(out)


class CollisionModel:
    """Distances between the parts of the robot, from the file that build_collision_model.py writes: for each link, a grid with the distance to its surface; for each part that can touch it, points over its surface."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as Z:
            self.meta = json.loads(str(Z["meta"]))
            self.arm = Arm(Z["origins"], self.meta["joint_lower_rad"], self.meta["joint_upper_rad"])
            self.step = float(self.meta["grid_step_m"])
            self.fields, self.parts = {}, {}
            for name in self.meta["fields"]:
                g = Z["field/" + name]
                self.fields[name] = {"v": (g.astype(np.float32) * np.float32(self.meta["field_unit_m"])).ravel(), "n": np.array(g.shape, np.int32), "lo": Z["lo/" + name].astype(float), "box": Z["box/" + name].astype(float),
                                     "corners": np.array([(a * g.shape[1] + b) * g.shape[2] + c for a in (0, 1) for b in (0, 1) for c in (0, 1)])}
            for name in self.meta["parts"]:
                P = Z["points/" + name].astype(float)
                self.parts[name] = P
            self.turns = Z["turns"].astype(float) * 1e-3 if "turns" in Z.files else None           # distance of the wrist to the last two links, by J4 and J5
        self.link = {k: int(v) for k, v in self.meta["link_of"].items()}
        self.pairs = [tuple(p) for p in self.meta["pairs"]]                # (link with the grid, part with the points)
        error = self.meta["error_m"]                                       # the most that the model was off on the unsafe side, pair by pair
        worst = max(error.values()) if error else 0.0
        self.error = {p: float(error.get(f"{p[0]} - {p[1]}", worst)) for p in self.pairs}
        self.most, together, self.batches = max(self.error.values()), {}, []
        for link, part in self.pairs:
            together.setdefault((self.link[link], self.link[part], link), []).append(part)
        for (i, j, link), parts in together.items():
            P, G = np.concatenate([self.parts[k] for k in parts]), [_groups(self.parts[k]) for k in parts]
            mid, ends = (P.min(0) + P.max(0)) / 2, np.cumsum([0] + [len(g) for g in G])
            G = np.concatenate(G)
            c = (G.min(1) + G.max(1)) / 2
            self.batches.append({"link": link, "i": i, "j": j, "parts": parts, "slices": list(zip(ends[:-1].tolist(), ends[1:].tolist())), "mid": mid, "r": float(np.linalg.norm(P - mid, axis=1).max()),
                                 "groups": np.ascontiguousarray(G), "centres": np.ascontiguousarray(c), "radii": np.linalg.norm(G - c[:, None], axis=2).max(1), "ends": ends.astype(np.int32)})

    def _value(self, f, X, slope=False):
        """Distance field ``f`` at the points ``X`` (n, 3) of its own frame, by trilinear interpolation; with ``slope``, its gradient too. Outside the grid, how far its edge leaves the surface at least."""
        u = (X - f["lo"]) / self.step
        ok = ((u >= 0) & (u < f["n"] - 1.001)).all(1)
        out, grad = np.full(len(X), EDGE), np.zeros((len(X), 3))
        if ok.any():
            i = u[ok].astype(int)
            t = u[ok] - i
            n = f["n"]
            c = f["v"][((i[:, 0] * n[1] + i[:, 1]) * n[2] + i[:, 2])[:, None] + f["corners"]].reshape(-1, 2, 2, 2)
            cz = c[..., 0] + (c[..., 1] - c[..., 0]) * t[:, 2, None, None]
            cy = cz[..., 0] + (cz[..., 1] - cz[..., 0]) * t[:, 1, None]
            out[ok] = cy[:, 0] + (cy[:, 1] - cy[:, 0]) * t[:, 0]
            if slope:
                ty, tx = t[:, 1], t[:, 0]
                dy, dz = cz[..., 1] - cz[..., 0], c[..., 1] - c[..., 0]
                dz = dz[..., 0] + (dz[..., 1] - dz[..., 0]) * ty[:, None]
                grad[ok] = np.c_[cy[:, 1] - cy[:, 0], dy[:, 0] + (dy[:, 1] - dy[:, 0]) * tx, dz[:, 0] + (dz[:, 1] - dz[:, 0]) * tx] / self.step
        return (out, grad) if slope else out

    def near(self, q, reach):
        """Pairs closer than ``reach`` (m), the closest first: [(distance, link, part, point)]. Negative = one inside the other. ``slope`` tells how each joint changes one of them."""
        T, out, top = self.arm.between(q), [], reach + self.most
        for b in self.batches:                                             # all the parts that one link carries against one other link, at once
            f, M = self.fields[b["link"]], T[b["i"], b["j"]]
            R, t, (lo, hi) = M[:3, :3].T, M[:3, 3], f["box"]
            x, y, z = b["mid"] @ R + t
            away = (max(lo[0] - x, x - hi[0], 0.0), max(lo[1] - y, y - hi[1], 0.0), max(lo[2] - z, z - hi[2], 0.0))
            if away[0] * away[0] + away[1] * away[1] + away[2] * away[2] > (top + b["r"]) ** 2:
                continue                                                  # not even the ball around them gets that close to the box of the link
            if _C is not None:
                M = np.ascontiguousarray(M[:3])                           # the results go to memory of this call: several threads of the bridge ask at once
                work, best, at = np.empty(len(b["radii"])), np.empty(len(b["parts"])), np.empty((len(b["parts"]), 3))
                _C.sc_near(_at(f["v"]), _at(f["n"]), _at(f["lo"]), ctypes.c_double(self.step), ctypes.c_double(EDGE), _at(M), _at(b["centres"]), _at(b["radii"]), _at(b["groups"]), b["groups"].shape[1],
                           _at(b["ends"]), len(b["parts"]), ctypes.c_double(top), _at(work), _at(best), _at(at))
                out += [(d - self.error[b["link"], part], b["link"], part, x) for d, part, x in zip(best.tolist(), b["parts"], at) if d - self.error[b["link"], part] < reach]
                continue
            # The points go in groups, each one in a ball: a group cannot be closer than the centre of its ball minus the radius
            low = self._value(f, b["centres"] @ R + t) - b["radii"]
            first = [(k, k0 + int(low[k0:k1].argmin()), k0, k1) for k, (k0, k1) in enumerate(b["slices"])]
            first = [v for v in first if low[v[1]] < top]
            if not first:
                continue
            G = b["groups"]
            size = G.shape[1]
            X = G[[v[1] for v in first]].reshape(-1, 3) @ R + t
            d = self._value(f, X).reshape(-1, size)
            best = d.min(1)
            more = [(n, k0 + np.flatnonzero(low[k0:k1] < min(best[n], top))) for n, (_, _, k0, k1) in enumerate(first)]
            rest = np.concatenate([v for _, v in more])
            if len(rest):
                Y = G[rest].reshape(-1, 3) @ R + t
                e, at = self._value(f, Y), 0
            for n, v in more:
                value, point = best[n], X[n * size + int(d[n].argmin())]
                if len(v):
                    w = e[at:at + len(v) * size]
                    k = int(w.argmin())
                    if w[k] < value:
                        value, point = w[k], Y[at + k]
                    at += len(v) * size
                part = b["parts"][first[n][0]]
                value = float(value) - self.error[b["link"], part]
                if value < reach:
                    out.append((value, b["link"], part, point))
        return sorted(out, key=lambda p: p[0])

    def slope(self, q, pair, T=None):
        """How the distance of a pair of ``near`` changes with each joint (m/rad)."""
        _, link, part, x = pair
        i, j, T = self.link[link], self.link[part], T or self.arm.between(q)
        if _C is not None:
            f, n, x = self.fields[link], np.zeros(3), np.ascontiguousarray(x)
            _C.sc_value(_at(f["v"]), _at(f["n"]), _at(f["lo"]), ctypes.c_double(self.step), ctypes.c_double(EDGE), _at(x), _at(n))
        else:
            n = self._value(self.fields[link], x[None], True)[1][0]
        n, g = n / max(math.sqrt(float(n @ n)), 1e-9), np.zeros(5)
        for a in range(i + 1, j + 1):
            (zx, zy, zz), (rx, ry, rz) = T[i, a][:3, 2], x - T[i, a][:3, 3]
            g[a - 1] = n[0] * (zy * rz - zz * ry) + n[1] * (zz * rx - zx * rz) + n[2] * (zx * ry - zy * rx)
        return g

    def turning(self, j4, j5):
        """Distance (m) of what the wrist carries to the forearm and the wrist link, which depends on J4 and J5 alone, for many turns ``j5`` at once. It guides; ``near`` has the last word."""
        t, size = self.turns, self.meta["turns"]
        a = min(max((j4 - size["j4_from_rad"]) / size["step_rad"], 0.0), t.shape[0] - 1.001)
        b = (np.asarray(j5, float) + math.pi) % (2 * math.pi) / size["step_rad"]
        i, j = int(a), b.astype(int) % (t.shape[1] - 1)
        x, y = a - i, b - b.astype(int)
        return (1 - x) * ((1 - y) * t[i, j] + y * t[i, j + 1]) + x * ((1 - y) * t[i + 1, j] + y * t[i + 1, j + 1])

    def distance(self, q, reach=0.10):
        """Smallest distance between two parts of the robot (m) and which ones; (reach, "", "") if there is nothing closer."""
        p = self.near(q, reach)
        return p[0][:3] if p else (reach, "", "")


def closest(G, h, most=40):
    """The shortest ``y`` with G y >= h, or None if there is none: the dual active-set method of Goldfarb and Idnani (1983) for a distance. Exact, and with three unknowns it takes a few steps."""
    y, on, force = np.zeros(G.shape[1]), [], []
    for _ in range(most):
        gap = G @ y - h
        gap[on] = 0.0
        j = int(gap.argmin())
        if gap[j] >= -1e-9:
            return y
        n, mine = G[j], 0.0
        while True:
            if on:
                r = np.linalg.lstsq(G[on].T, n, rcond=None)[0]
                z = n - G[on].T @ r
            else:
                r, z = np.zeros(0), n
            size = float(z @ n)
            full = (h[j] - float(n @ y)) / size if size > 1e-10 else math.inf
            part, drop = math.inf, -1                                      # a force cannot become a pull: that constraint lets go
            for k, v in enumerate(r):
                if v > 1e-12 and force[k] / v < part:
                    part, drop = force[k] / v, k
            t = min(full, part)
            if t == math.inf:
                return None
            if full < math.inf:
                y = y + t * z
            force, mine = [a - t * b for a, b in zip(force, r)], mine + t
            if t == full:
                on.append(j)
                force.append(mine)
                break
            del on[drop], force[drop]
    return None


class SafeIK:
    """Inverse kinematics that keeps ``distance`` between the parts of the robot. ``p``: the sections ``distance`` and ``ik`` of the parameter file."""

    def __init__(self, model, p, extra=0.0):
        d, k = p["distance"], p["ik"]
        self.model, self.arm, self.p = model, model.arm, p
        self.lower, self.upper = list(model.arm.lower), list(model.arm.upper)
        if p["controller"]["set_joint_range"]:                             # the range that the control box is given as well: inside it, no posture of the wrist is too close
            r = model.meta["safe_range_rad"]
            self.lower, self.upper = list(r[0::2]), list(r[1::2])
        self.min_distance = float(d["uncertainty_m"]) * float(d["safety_factor"]) + extra
        self.stop_distance = float(d["stop_m"])
        self.reach, self.rate = float(k["react_from_m"]), float(k["approach_rate_hz"])
        self.lean, self.joint_speed, self.joint_accel = math.radians(float(k["max_lean_deg"])), float(k["max_joint_speed_rad_s"]), float(k["max_joint_accel_rad_s2"])
        w = k["weights"]
        self.root = np.sqrt([float(w["advance"]), float(w["lean"]), float(w["turn"])])
        if not 0.0 <= self.stop_distance < float(d["uncertainty_m"]) * float(d["safety_factor"]) < self.reach:
            raise ValueError("self-collision: 0 <= stop_m < uncertainty_m x safety_factor < react_from_m")
        self.bias = [0.0] * 5                                              # joints of this arm minus those of the nominal kinematics for the same pose
        self._last = None                                                  # (joints, pairs near them): the pose accepted in one cycle is the start of the next one
        self.rest()
        for a in np.linspace(-1.5, 1.5, 8):                                # the first calls are slow (40 ms): better here than with the arm moving
            self.step([0.0, -0.9, -1.2, 1.2, a], self.arm.forward([0.0, -0.9, -1.2, 1.2, a]), self.arm.forward([0.0, -0.9, -1.2, 1.22, a + 0.03]), 0.03, 1.0)
        self.rest()

    def rest(self):
        """The arm is still: the next step starts from there."""
        self._speed = [0.0] * 5

    def calibrate(self, pose, joints, most=math.radians(3.0)):
        """Every arm leaves the factory a little different from its drawing, and its controller knows by how much. With the pose and the joints that it reports, the distances are those of this arm. False if the two
        do not match: another arm, or another tool offset."""
        q = self.arm.inverse(pose, joints)
        bias = None if q is None else [float(a) - b for a, b in zip(joints, q)]
        if bias is None or max(map(abs, bias)) > most:
            return False
        self.bias, self._last = bias, None
        return True

    def _near(self, q):
        if self._last is None or self._last[0] != tuple(q):
            self._last = (tuple(q), self.model.near([a + b for a, b in zip(q, self.bias)], self.reach))
        return self._last[1]

    def _floor(self, now, dt):
        """How close each pair may be after this cycle: what is left over the minimum is used up little by little (a discrete barrier function), and what is already too close cannot get any closer."""
        keep = 1.0 - min(1.0, self.rate * dt)
        return {(a, b): self.min_distance + keep * (d - self.min_distance) if d > self.min_distance else d for d, a, b, _ in now}

    def _allowed(self, q, floor, dt):
        rest = self.min_distance + (1.0 - min(1.0, self.rate * dt)) * (self.reach - self.min_distance)
        return all(d >= floor.get((a, b), rest) - (1e-5 if floor.get((a, b), rest) >= self.min_distance else 0.0) for d, a, b, _ in self._near(q))

    def step(self, q, pose, want, dt, turn_rate, lean_from=None, yaw_limits=None, pitch_limits=None):
        """One cycle. ``q``: joints of the last order; ``pose``: that order, [x, y, z, pitch, yaw]; ``want``: the next one, already within the limits of speed and workspace; ``turn_rate``: rad/s for pitch and yaw;
        ``lean_from``: the pitch that is asked for in the end (the gripper leans at most ``max_lean_deg`` away from it).

        Returns (pose, joints, note): ``want`` itself and "" if nothing is in the way; otherwise, what it had to do."""
        pose, want = np.asarray(pose, float), np.asarray(want, float)
        q = [float(v) for v in q]
        now = self._near(q)
        floor = self._floor(now, dt)
        # What each joint may move in this cycle, backward and forward: up to its top speed, and speeding up little by little
        back = [dt * max(-self.joint_speed, min(v, 0.0) - self.joint_accel * dt) for v in self._speed]
        ahead = [dt * min(self.joint_speed, max(v, 0.0) + self.joint_accel * dt) for v in self._speed]
        goal = self.arm.inverse(want, q)
        if goal is not None and all(lo - 1e-9 <= a - b <= hi + 1e-9 for a, b, lo, hi in zip(goal, q, back, ahead)) and self.inside(goal, q) and self._allowed(goal, floor, dt):
            self._speed = [(a - b) / dt for a, b in zip(goal, q)] if dt > 0 else self._speed
            return want, goal, ""
        why = self._why(goal, q, floor, dt)
        # How much to advance (0 to 1), to lean and to turn: as close as possible to what was asked for, with every distance above its floor
        span, move = max(turn_rate * dt, 1e-6), want - pose
        try:
            Ji = np.linalg.inv(self.arm.jacobian(q))
        except np.linalg.LinAlgError:
            self.rest()
            return pose, q, "hold: singular posture"
        C = np.c_[Ji[:, :3] @ move[:3], Ji[:, 3], Ji[:, 4]]                # joints per unit of (advance, lean, turn)
        rows, least = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], [0.0, -1.0, -span, -span, -span, -span]
        for k, lim in ((1, pitch_limits), (2, yaw_limits)):
            if lim is not None:
                e = np.eye(3)[k]
                rows += [e, -e]
                least += [min(lim[0] - pose[2 + k], 0.0), min(pose[2 + k] - lim[1], 0.0)]
        if lean_from is not None:
            rows += [[0, 1, 0], [0, -1, 0]]
            least += [min(lean_from - self.lean - pose[3], 0.0), min(pose[3] - lean_from - self.lean, 0.0)]
        for k in range(5):
            rows += [C[k], -C[k]]
            least += [max(back[k], min(self.lower[k] + 2e-4 - q[k], 2e-4)), max(-ahead[k], min(q[k] - self.upper[k] + 2e-4, 2e-4))]
        fixed = len(rows)
        at = [u + v for u, v in zip(q, self.bias)]
        T = self.arm.between(at)
        for pair in now:
            d, a, b, _ = pair
            rows.append(self.model.slope(at, pair, T) @ C)
            least.append(floor[a, b] - d if d > self.min_distance else min(1e-5 + self.rate * dt * (self.min_distance - d), 0.002))
        rows, least, start, size = np.array(rows, float), np.array(least, float), np.array([1.0, move[3], move[4]]), np.array([1.0, span, span]) / self.root
        y = closest(rows * size, least - rows @ start)
        if y is None:                                                      # two parts too close at once: at least, none of them closer
            least[fixed:] = np.minimum(least[fixed:], 0.0)
            y = closest(rows * size, least - rows @ start)
        if y is not None:
            u = start + size * y
            for part in (1.0, 0.5, 0.25, 0.1):                             # the distances are not straight lines: the real ones have the last word
                new = pose + part * np.r_[u[0] * move[:3], u[1], u[2]]
                joints = self.arm.inverse(new, q)
                if joints is not None and max(abs(a - b) for a, b in zip(joints, q)) <= 1.02 * self.joint_speed * dt and self.inside(joints, q) and self._kept(joints, now):
                    self._speed = [(a - b) / dt for a, b in zip(joints, q)]
                    return new, joints, ("" if why == SPEED else "making room: ") + why
        self.rest()
        return pose, q, "hold: " + why

    def _why(self, goal, q, floor, dt):
        """What was wrong with the pose that was asked for."""
        if goal is None:
            return "out of reach"
        for k, (v, v0, lo, hi) in enumerate(zip(goal, q, self.lower, self.upper)):
            if not min(lo, v0) - 5e-4 <= v <= max(hi, v0) + 5e-4:
                return f"J{k + 1} at {math.degrees(v0):.0f} deg, its range is {math.degrees(lo):.0f} to {math.degrees(hi):.0f}"
        rest = self.min_distance + (1.0 - min(1.0, self.rate * dt)) * (self.reach - self.min_distance)
        for d, a, b, _ in self.model.near([u + v for u, v in zip(goal, self.bias)], self.reach):
            if d < floor.get((a, b), rest) - 1e-6:
                return f"{a} - {b} at {1000 * d:.0f} mm"
        return SPEED

    def inside(self, q, before=None):
        """Whether the joints are in their range; if they were not ``before``, whether they are at least no farther from it."""
        if before is None:
            return all(lo - 1e-9 <= v <= hi + 1e-9 for v, lo, hi in zip(q, self.lower, self.upper))
        return all(min(lo - 5e-4, v0) <= v <= max(hi + 5e-4, v0) for v, v0, lo, hi in zip(q, before, self.lower, self.upper))

    def controller_range(self):
        """What the control box is given (set_reduced_joint_range): minimum and maximum of each joint, rad. None if it is not to be given any."""
        if not self.p["controller"]["set_joint_range"]:
            return None
        more = math.radians(float(self.p["controller"]["margin_deg"]))
        return [v for lo, hi, a, b in zip(self.lower, self.upper, self.arm.lower, self.arm.upper) for v in (max(lo - more, a), min(hi + more, b))]

    def _kept(self, q, now):
        """A hair of tolerance over the minimum; none for what is already below it, or cycle after cycle it would add up."""
        before = {(a, b): d for d, a, b, _ in now}
        return all(d >= min(self.min_distance - 2e-5, before.get((a, b), self.reach)) for d, a, b, _ in self._near(q))

    def clear(self, q):
        """Whether these joints keep the minimum distance and are in their range."""
        return self.inside(q) and self.model.distance(q, self.reach)[0] >= self.min_distance

    def free_turn(self, j4, j5, goal):
        """How far the last joint can go from ``j5`` toward ``goal`` with the fourth one at ``j4`` (rad)."""
        goal = min(max(goal, self.lower[4]), self.upper[4])
        way = np.linspace(j5, goal, int(abs(goal - j5) / math.radians(1.0)) + 2)
        stop = np.flatnonzero(self.model.turning(j4, way) < self.min_distance)
        return float(way[max(stop[0] - 1, 0)]) if len(stop) else float(goal)

    def make_way(self, q, pose, goal_j5, lean=False):
        """Where to turn the last joint now on the way to ``goal_j5``, and how much to lean the gripper for it (rad): the turn waits until the arm is where the mount fits, and if ``lean``, the gripper leans as little as
        it takes, up to ``max_lean_deg``."""
        j5 = self.free_turn(q[3], q[4], goal_j5)
        if lean and j5 != goal_j5:
            for a in np.arange(1, 6) / 5.0 * self.lean:
                other = self.arm.inverse([*pose[:3], pose[3] - a, pose[4]], q)
                if other is not None and self.free_turn(other[3], q[4], goal_j5) == goal_j5:
                    return goal_j5, float(a)
        return j5, 0.0

    def can_approach(self, pose, back, start_j5, near, more=0.001):
        """Whether the gripper can get to ``pose`` and close there. ``back``: flange displacements (m) it comes from, the last one where the wrist ends its turn, which starts at ``start_j5``. ``more``: to spare."""
        q = list(near)
        q[0], q[4] = math.atan2(pose[1], pose[0]), math.atan2(pose[1], pose[0]) - pose[4]
        for d in back:
            at = np.r_[np.asarray(pose[:3], float) + d, pose[3:]]
            q = self.arm.inverse(at, q)
            if q is None or not self.inside(q) or self.model.distance(q, self.reach)[0] < self.min_distance + more:
                return False
        return self.make_way([*q[:4], start_j5], at, q[4], True)[0] == q[4]

    def _line(self, a, b):
        """Whether the straight move between two sets of joints keeps the distance. If it starts too close, it may only get farther."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        best, last = min(self.min_distance, self.model.distance(a, self.reach)[0]), a
        for s in np.linspace(0, 1, max(2, int(np.abs(b - a).max() / math.radians(1.5)) + 2))[1:]:
            q = a + s * (b - a)
            d = self.model.distance(q, self.reach)[0]
            if d < best - 2e-5 or not self.inside(q, last):
                return False
            last = q
            best = max(best, min(d, self.min_distance))
        return True

    def joint_path(self, a, b):
        """Sets of joints to go through, one after another, to get from ``a`` to ``b`` in straight joint moves without getting too close: direct if possible; if not, the wrist at the end or at the start. None if
        none of them works."""
        a, b = [float(v) for v in a], [float(v) for v in b]
        for way in ([b], [[*b[:4], a[4]], b], [[*a[:4], b[4]], b], [[*a[:3], b[3], a[4]], [*a[:3], b[3], b[4]], b]):
            if all(self._line(p, n) for p, n in zip([a] + way, way)):
                return way
        return None


    def planner(self):
        """The same one with the additional distance that the expert plans with, so that the bridge never has to correct it."""
        return SafeIK(self.model, self.p, float(self.p["distance"]["planning_extra_m"]))


def find(name, *folders):
    """Full path of a parameter file: as it comes, or in one of the folders, on its own or inside ``self_collision/``."""
    for f in (name, *(os.path.join(d, s, name) for d in folders for s in ("", "self_collision"))):
        if os.path.isfile(f):
            return f
    raise FileNotFoundError(f"self-collision parameters not found: {name} (looked in {', '.join(map(str, folders))})")


def load(path):
    """SafeIK from its parameter file (.yaml); the shapes are in the .npz next to it."""
    import yaml
    with open(path) as f:
        p = yaml.safe_load(f)
    model = os.path.splitext(os.path.basename(path))[0] + ".npz"
    where = [os.path.join(os.path.dirname(x), model) for x in (path, os.path.realpath(path))]
    for w in where:
        if os.path.isfile(w):
            return SafeIK(CollisionModel(w), p)
    raise FileNotFoundError(f"{where[-1]} is missing: build it with tools/xarm5/collision/build_collision_model.sh, or copy it from the computer that has the meshes")
