"""Tree leaves that really rest: on the table, on the tool or on one another, without going through anything (asked for by the user, 2026-12-31).

They used to go at a fixed height with a random tilt, and got embedded in the tool. Here the table is a height map seen from above, with the tool, the covers and the leaves already laid, and each leaf
comes down as a rigid plate until three points hold it. Only numpy: build_environment.py copies this text into the script of the environment node (environment_node.py), because the world does not depend
on the files in git.
"""
import base64
import itertools
import math
import zlib

import numpy as np

STEP = 0.003                                           # side of each cell of the map (m)


def matmul(P, M):
    """``P @ M``, always adding in the same order. The linear algebra library changes the last digit from one processor to another, and a leaf is symmetrical: that digit decided to which side it fell,
    and the same seed gave another scene on another computer (2027-01-01). Nothing that places a cover or a leaf may use ``@`` or ``np.linalg``."""
    return sum(P[..., k, None] * np.asarray(M)[k] for k in range(len(M)))


def leaf_shape(n=25, m=11, bend=0.10, width=0.36, fold=0.05):
    """A leaf of length 1, arched along it and folded at the midrib: points (n * m, 3) and four-sided faces."""
    t, u = np.meshgrid(np.linspace(0, 1, n), np.linspace(-1, 1, m), indexing="ij")
    half_width = width * np.sin(np.pi * t**0.85).clip(0) ** 0.9
    P = np.stack([t - 0.5, half_width * u, (bend + fold * np.abs(u)) * np.sin(np.pi * t)], -1).reshape(-1, 3).round(9)      # both halves exactly alike
    i, k = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij")
    a = (i * m + k).ravel()
    return P, np.stack([a, a + m, a + m + 1, a + 1], 1)


def cover_shape(kind, i, n=48):
    """The paper or the cloth over the ArUco ``i``: points (n * n, 3) in m, slightly wavy. The edges of the cloth, and only the edges, are not straight."""
    side, amp = {"paper": (0.098, 0.0012), "cloth": (0.115, 0.0040)}[kind]
    x, y = np.meshgrid(np.linspace(-0.5, 0.5, n), np.linspace(-0.5, 0.5, n))
    z = 0.0025 + amp * (1 + np.sin(9 * x + 3 * y + i) * np.cos(7 * y - i))
    t, near_edge = np.arctan2(y, x), (2 * np.maximum(np.abs(x), np.abs(y))) ** 8
    k = side * (1 + (kind == "cloth") * near_edge * (0.035 * np.sin(5 * t + i) + 0.018 * np.sin(11 * t + 2 * i)))
    return np.c_[(x * k).ravel(), (y * k).ravel(), z.ravel()].round(9)


def save_roof(P, F, step=STEP):
    """The height of a mesh seen from above (``P`` in m, with the table at z = 0; ``F``, triangles), on a grid and compressed to keep it in the world."""
    T = P[F]
    k = np.ceil(np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1) / (0.7 * step)).astype(int).clip(1, 120)
    o = P[:, :2].min(0) - step
    H = np.zeros(np.ceil((P[:, :2].max(0) - o) / step).astype(int) + 2)
    for q in np.unique(k):                                                     # every triangle, with points less than a cell apart
        a, b = np.meshgrid(np.arange(q + 1), np.arange(q + 1))
        s = a + b <= q
        weights, L = np.stack([a[s], b[s], q - a[s] - b[s]], 1) / q, T[k == q]
        for t in np.array_split(L, 1 + len(L) * len(weights) // 2_000_000):
            X = np.einsum("pk,nkd->npd", weights, t).reshape(-1, 3)
            i = np.floor((X[:, :2] - o) / step).astype(int)
            np.maximum.at(H, (i[:, 0], i[:, 1]), X[:, 2])
    return {"step": step, "corner": [round(float(v), 5) for v in o], "n": [int(v) for v in H.shape], "data": base64.b64encode(zlib.compress((H * 1e4).round().clip(0, 65535).astype("<u2").tobytes(), 9)).decode()}


def read_roof(t):
    """The heights (m) of a map from ``save_roof``."""
    return np.frombuffer(zlib.decompress(base64.b64decode(t["data"])), "<u2").reshape(t["n"]) * 1e-4


def roof_points(t):
    """The points (n, 3) of a map from ``save_roof``."""
    H = read_roof(t)
    return np.c_[np.array(t["corner"]) + (np.argwhere(H > 0) + 0.5) * t["step"], H[H > 0]]


def roof_hides(t):
    """A function that says which points (n, 2) have that map over them."""
    H, o = read_roof(t), np.array(t["corner"])

    def hides(X):
        i = np.floor((X[:, :2] - o) / t["step"]).astype(int)
        ok = ((i >= 0) & (i < H.shape)).all(1)
        ok[ok] = H[i[ok, 0], i[ok, 1]] > 0
        return ok
    return hides


def place(P, spot, yaw):
    """The points ``P`` turned ``yaw`` (rad) and taken to ``spot`` (x, y)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.c_[matmul(P[:, :2], [[c, s], [-s, c]]) + spot, P[:, 2]]


class HeightMap:
    """Heights over the table (m), seen from above. (While a class is being defined, the Script Node does not see the names of its own script.)"""

    def __init__(self, x=(0.25, 1.35), y=(-0.65, 0.65), step=None):
        self.o, self.step = np.array([x[0], y[0]]), step or STEP
        self.H = np.zeros((int((x[1] - x[0]) / self.step) + 1, int((y[1] - y[0]) / self.step) + 1))

    def _cells(self, X):
        i = np.floor((X[:, :2] - self.o) / self.step).astype(int)
        return i, ((i >= 0) & (i < self.H.shape)).all(1)

    def height(self, X):
        i, ok = self._cells(X)
        z = np.zeros(len(i))
        z[ok] = self.H[i[ok, 0], i[ok, 1]]
        return z

    def paint(self, P):
        """Adds a surface given by points less than a cell apart, one cell larger on every side: that way nothing is left between two points of a leaf."""
        i, _ = self._cells(P)
        for d in itertools.product((-1, 0, 1), repeat=2):
            j = i + d
            ok = ((j >= 0) & (j < self.H.shape)).all(1)
            np.maximum.at(self.H, (j[ok, 0], j[ok, 1]), P[ok, 2])


def settle(X, h):
    """The lowest plane that passes over everything: ``X`` (n, 2), points of the leaf from its centre; ``h``, how much each one has to rise. -> (height of the centre, slope in x, in y) or None.

    A linear program with three unknowns. The centre comes down until three points around it hold it; it is solved with a few points, adding the one that ends up pierced. What is compared is rounded first:
    between two points that demand the same, the first one wins on every computer."""
    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    X, h, a = X.round(7), h.round(7), np.radians(np.arange(7, 360, 45))
    S = list(dict.fromkeys([int(np.argmax(h)), *np.argmax(matmul(X, [np.cos(a), np.sin(a)]).round(7), 0).tolist()]))    # the most demanding point and those on the edges
    if len(S) < 3:
        return None
    for _ in range(80):
        t = np.array(list(itertools.combinations(S, 3)))
        A, B, C = X[t[:, 0]], X[t[:, 1]], X[t[:, 2]]
        d = cross(B - A, C - A)
        t, A, B, C, d = (q[np.abs(d) > 1e-10] for q in (t, A, B, C, d))
        if not len(t):
            return None
        bary = np.stack([cross(B, C), cross(C, A), cross(A, B)], 1) / d[:, None]  # the centre, between the three
        v = np.where((bary > -1e-9).all(1), (bary * h[t]).sum(1), -np.inf)
        if not np.isfinite(v.max()):
            return None
        k = np.flatnonzero(v.round(9) > v.max().round(9) - 1.005e-7)[:60]      # on a tie, the one that leaves none pierced
        u, w, hu, hw = (B - A)[k], (C - A)[k], (h[t[:, 1]] - h[t[:, 0]])[k], (h[t[:, 2]] - h[t[:, 0]])[k]
        sx, sy = (hu * w[:, 1] - hw * u[:, 1]) / d[k], (u[:, 0] * hw - w[:, 0] * hu) / d[k]
        p = np.stack([h[t[k, 0]] - sx * A[k, 0] - sy * A[k, 1], sx, sy], 1)     # the plane through the three
        p = p[np.argmin((h[S] - (p[:, :1] + p[:, 1:2] * X[S, 0] + p[:, 2:] * X[S, 1])).max(1).round(9))]
        missing = (h - (p[0] + X[:, 0] * p[1] + X[:, 1] * p[2])).round(9)
        q = int(np.argmax(missing))
        if missing[q] < 5e-5 or q in S:
            return p if missing[q] < 5e-4 else None
        S.append(q)
    return None


def drop(hmap, L, spot, yaw, flipped=False, gap=0.0007):
    """Drops the leaf ``L`` (points in m, centred at the origin) on ``spot``. -> (position, 3 x 3 rotation, its points in place, tilt in degrees), or None if nothing holds it."""
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) * ([1.0, -1.0, -1.0] if flipped else 1.0)
    best = (1.0, R)
    for v in range(12):                                                        # what lies under it changes as it tilts: repeat until it is still
        P = matmul(L, R.T)
        r = settle(P[:, :2], hmap.height(P + [*spot, 0]) - P[:, 2])
        if r is None:
            break
        missing = math.hypot(r[1], r[2])
        best = min(best, (missing, R), key=lambda q: round(q[0], 9))
        if missing < 0.01:
            break
        k = 1.0 if v < 4 else 0.5                                              # a V-shaped leaf rocks between its two sides: with half steps it stays in the middle
        n = np.array([-k * r[1], -k * r[2], 1.0]) / math.hypot(k * missing, 1.0)
        x, y = -n[1], n[0]                                                     # turns around (x, y, 0) just enough to take the vertical to n
        K = np.array([[0, 0, y], [0, 0, -x], [-y, x, 0]])
        R = matmul(np.eye(3) + K + matmul(K, K) / (1 + n[2]), R)
    missing, R = best
    if missing > 0.12 or abs(R[2, 2]) < 0.75:
        return None
    P = matmul(L, R.T)
    z = float((hmap.height(P + [*spot, 0]) - P[:, 2]).max()) + gap
    return np.array([*spot, z]), R, P + [*spot, z], math.degrees(math.acos(min(abs(R[2, 2]), 1.0)))


def quaternion(R):
    """(i, j, k, real) of a rotation."""
    w = math.sqrt(max(1 + np.trace(R), 0)) / 2
    if w > 0.1:
        return np.array([(R[2, 1] - R[1, 2]) / 4 / w, (R[0, 2] - R[2, 0]) / 4 / w, (R[1, 0] - R[0, 1]) / 4 / w, w])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    q, s = np.zeros(4), 2 * math.sqrt(max(1 + R[i, i] - R[j, j] - R[k, k], 1e-12))
    q[i], q[j], q[k], q[3] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s, (R[k, j] - R[j, k]) / s
    return q


def inside_hull(X, P):
    """Which points ``X`` fall within the convex hull of ``P``? Hinged shears sweep whatever lies between their handles when they close."""
    a = np.radians(np.arange(0, 360, 5))
    d = np.stack([np.cos(a), np.sin(a)])
    return (matmul(X[:, :2], d) <= matmul(P[:, :2], d).max(0) + 1e-9).all(1)


def cover_outline(kind, i, n=48):
    """The edge of the paper or the cloth, in order (k, 2)."""
    G = cover_shape(kind, i, n).reshape(n, n, 3)[..., :2]
    return np.concatenate([G[0, :-1], G[:-1, -1], G[-1, :0:-1], G[:0:-1, 0]])


def inside_polygon(X, B):
    """Which points ``X`` fall within the closed outline ``B``?"""
    A, x, y = np.roll(B, 1, 0), X[:, :1], X[:, 1:2]
    with np.errstate(divide="ignore", invalid="ignore"):
        cuts = ((A[:, 1] > y) != (B[:, 1] > y)) & (x < (B[:, 0] - A[:, 0]) * (y - A[:, 1]) / (B[:, 1] - A[:, 1]) + A[:, 0])
    return cuts.sum(1) % 2 == 1


def marker_points(corners, margin=0.0, n=24):
    """Even points of an ArUco given by its four corners in order, ``margin`` (m) larger on every side: counting those under something tells how much of it is hidden."""
    Q = np.asarray(corners, float)[:, :2]
    a, b = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    side = math.hypot(*(Q[1] - Q[0]))
    a, b = ((q.ravel() - 0.5) * (1 + 2 * margin / side) + 0.5 for q in (a, b))
    return ((1 - a) * (1 - b))[:, None] * Q[0] + (a * (1 - b))[:, None] * Q[1] + (a * b)[:, None] * Q[2] + ((1 - a) * b)[:, None] * Q[3]


def under(X, hides, spot, yaw):
    """The part of the points ``X`` that ends up under something placed at ``spot`` with ``yaw``. ``hides``: says which points of its own frame it covers."""
    c, s = math.cos(yaw), math.sin(yaw)
    return float(hides(matmul(X - spot, [[c, -s], [s, c]])).mean())
