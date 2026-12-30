"""Compara: A3 solo (regla actual), A3 con >= 4 marcadores enteros, y A3 + 4 hojas carta alrededor (>= 12 esquinas entre todas)."""
import sys, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tools/scan/capture')); sys.dont_write_bytecode = True
from scan_core import Board, look_at
b = Board(); C3 = b.corners3d; ids = b.cv.getIds().ravel(); M = np.array(b.cv.getObjPoints()).reshape(-1, 4, 3)
near = [[j for j in range(len(M)) if np.linalg.norm(M[j].mean(0) - c) < 0.030] for c in C3]          # marcadores vecinos de cada esquina
K = np.array([[1380., 0, 960], [0, 1380., 540], [0, 0, 1]])
def hit(o, P, boxes):
    """¿Algún segmento o->P corta una caja? cajas: (centro, tamaño, giro z) con z hacia arriba = -z del tablero."""
    out = np.zeros(len(P), bool)
    for c, s, yaw in boxes:
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        a, d = (o - c) @ R, (P - o) @ R; h = np.array(s) / 2
        with np.errstate(divide='ignore', invalid='ignore'): t1, t2 = (-h - a) / d, (h - a) / d
        lo, hi = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1); out |= (hi > np.maximum(lo, 0)) & (lo < 0.995)
    return out
def box(cx, cy, z0, sx, sy, sz, yaw=0): return (np.array([cx, cy, -(z0 + sz / 2)]), (sx, sy, sz), yaw)
D = b.cv.getDictionary()
def sheet(first, ox, oy, rot):
    s = cv2.aruco.CharucoBoard((5, 7), .036, .027, D, np.arange(first, first + 17)); m = np.array(s.getObjPoints()).reshape(-1, 4, 3); c = s.getChessboardCorners()
    if rot: f = lambda P: np.stack([P[..., 1], .180 - P[..., 0], P[..., 2]], -1)
    else: f = lambda P: P
    o = np.array([ox, oy, 0]); return f(m) + o, f(c) + o
S = [sheet(31, -.190, 0, 0), sheet(48, .334, 0, 0), sheet(65, .036, -.190, 1), sheet(82, .036, .262, 1)]
Ms, Cs = [M] + [s[0] for s in S], [C3] + [s[1] for s in S]
nears = [[[j for j in range(len(m)) if np.linalg.norm(m[j].mean(0) - c) < .030] for c in cc] for m, cc in zip(Ms, Cs)]
def run(name, boxes, dists, aim=0., elevs=(15, 25, 35, 45, 55, 65, 80)):
    print('\n' + name); c = b.center
    for d in dists:
        R = []
        for el in elevs:
            for az in range(0, 360, 15):
                e, a = np.radians(el), np.radians(az); eye = c + d * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), -np.sin(e)]); Tci = np.linalg.inv(look_at(eye, c + np.array([0, 0, -aim])))
                def seen(P):
                    q = P @ Tci[:3, :3].T + Tci[:3, 3]; uv = (q[:, :2] / q[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
                    return (q[:, 2] > 0) & (uv[:, 0] > 5) & (uv[:, 0] < 1915) & (uv[:, 1] > 5) & (uv[:, 1] < 1075) & ~hit(eye, P, boxes)
                n, nm = [], []
                for m, cc, ne in zip(Ms, Cs, nears):
                    P = np.concatenate([m, (m + m.mean(1, keepdims=True)) / 2], 1); mk = seen(P.reshape(-1, 3)).reshape(len(m), 8).all(1); cs = seen(cc)
                    n.append(sum(cs[i] and len(ne[i]) >= 2 and all(mk[j] for j in ne[i]) for i in range(len(cc)))); nm.append(mk.sum())
                R.append((el, n[0] >= 12, nm[0] >= 4, sum(n) >= 12))
        R = np.array(R, float)
        for k, lab in ((1, 'A3, regla actual   '), (2, 'A3, 4 marcadores   '), (3, 'A3 + 4 hojas carta ')):
            print(f'  {100 * d:.0f} cm  {lab}', '  '.join(f'{el}°:{100 * R[R[:, 0] == el, k].mean():3.0f}%' for el in elevs))
x, y = b.center[:2]; taco = box(x, y, 0, .05, .05, .04)
run('tijera roja abierta 21 x 16 x 3', [taco, box(x + .05, y, .04, .10, .06, .03), box(x - .055, y + .045, .04, .13, .025, .025, .35), box(x - .055, y - .045, .04, .13, .025, .025, -.35)], (.40,))
run('tijera cerrada 21 x 6 x 3', [taco, box(x, y, .04, .21, .06, .03)], (.40,))
run('hoz 36 x 16', [taco, box(x - .10, y, .04, .14, .03, .03), box(x + .03, y + .03, .04, .12, .03, .01, .5), box(x + .12, y + .02, .04, .12, .03, .01, -.6)], (.40,))
run('recolector 26 x 12 x 12', [taco, box(x, y, .04, .26, .12, .12)], (.40, .50))
run('rociador acostado', [taco, box(x - .04, y, .04, .20, .13, .13), box(x + .10, y, .05, .09, .07, .08), box(x + .06, y + .11, .07, .16, .09, .04, .3)], (.50,))
run('rociador parado', [box(x, y, 0, .12, .12, .20), box(x, y, .20, .16, .07, .08), box(x + .10, y, .12, .04, .04, .14)], (.50, .60), aim=.12)
