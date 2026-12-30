#!/usr/bin/env python3
"""Ensayo cinemático de demostradores expertos para la tarea nueva (aproximarse y cerrar), sin simulador ni imágenes.

Cuatro expertos con las mismas posiciones de herramienta y los mismos límites del puente (0,15 m/s, 1 rad/s), a 20 Hz:
  PID     fases del recolector actual (pickup_approximate.py): ir arriba, alinear, bajar, asentar; velocidad saturada
  MINJERK perfil de mínima sacudida (Flash y Hogan, 1985), todos los ejes solapados
  VISIB   optimización de la trayectoria: suave, dentro de límites y con el punto de sujeción a la vista de la cámara de la muñeca
  CAMPO   sistema dinámico autónomo (la acción depende solo del estado, no del reloj): atractor suave de segundo orden, embudo vertical al
          final e inclinación elegida en cada instante para que la cámara siga viendo el punto de sujeción
Mide lo que le importa a una política por imitación: si la cámara ve el punto de sujeción, la suavidad, los cuadros quieta y cuánto se
puede predecir la acción desde lo observado (vecinos más cercanos de OTRAS demostraciones). No mide el éxito de una política.
"""
import json
import sys

import numpy as np
import torch

rng = np.random.default_rng(0)
torch.manual_seed(0)
N, DT, V, W = 200, 0.05, 0.15, 1.0
CAM, A = np.array([0.1106, 0.0, -0.0167]), np.radians(18.0)
FX, FY, CX, CY = 606.76, 606.48, 321.99, 254.72
HOME, HOVER, LOW, TOP = np.array([0.149, 0.0, 0.669, 0.7792, 0.0]), 0.32, 0.205, 0.030        # x, y, z, inclinación, giro
g = np.c_[rng.uniform(0.48, 0.66, N), rng.uniform(-0.24, 0.24, N), np.full(N, TOP)]
yaw = rng.uniform(-1.0, 1.0, N)
q0 = HOME + rng.normal(0, [0.008, 0.008, 0.008, 0.02, 0.02], (N, 5))
goal = np.c_[g[:, :2], np.full(N, LOW), np.zeros(N), yaw]


def frames(q):
    """(…, 5) -> rotación de la brida: inclinación en el plano del brazo y giro de la herramienta."""
    phi = torch.atan2(q[..., 1], q[..., 0])
    t, r = q[..., 3], q[..., 4] - phi
    c, s, ct, st, cr, sr = phi.cos(), phi.sin(), t.cos(), t.sin(), r.cos(), r.sin()
    z0 = torch.zeros_like(c)
    Rp = torch.stack([torch.stack([c, -s, z0], -1), torch.stack([s, c, z0], -1), torch.stack([z0, z0, z0 + 1], -1)], -2)
    Rt = torch.stack([torch.stack([ct, z0, st], -1), torch.stack([z0, z0 - 1, z0], -1), torch.stack([st, z0, -ct], -1)], -2)
    Rr = torch.stack([torch.stack([cr, sr, z0], -1), torch.stack([-sr, cr, z0], -1), torch.stack([z0, z0, z0 + 1], -1)], -2)
    return Rp @ Rt @ Rr


def view(q, p):
    """Punto p en la imagen (u, v en píxeles), su profundidad, y en el marco de la cámara."""
    R = frames(q)
    f = (R.transpose(-1, -2) @ (p - q[..., :3])[..., None])[..., 0] - torch.tensor(CAM, dtype=q.dtype)
    z = -np.sin(A) * f[..., 0] + np.cos(A) * f[..., 2]
    up = np.cos(A) * f[..., 0] + np.sin(A) * f[..., 2]
    return CX + FX * f[..., 1] / z, CY - FY * up / z, z, torch.stack([f[..., 1], -up, z], -1)


def pid(i):
    q, out, phase, wait = q0[i].copy(), [], 0, 0
    for _ in range(1200):
        tgt = np.array([*goal[i, :2], HOVER if phase < 2 else LOW, 0, yaw[i]])
        if phase == 0:
            tgt[4] = q[4]                                          # primero llega arriba; después gira
        e = tgt - q
        slow = 0.3 if phase < 2 and abs(e[3]) > 0.15 else 1.0
        dp = 3.0 * e[:3]
        dp *= min(1.0, V * slow / max(np.linalg.norm(dp), 1e-9))
        dr = np.clip(3.0 * e[3:], -W, W)
        out.append(q.copy())
        q = q + np.r_[dp, dr] * DT
        near = np.linalg.norm(e[:3]) < (0.010 if phase < 2 else 0.002) and np.abs(e[3:]).max() < 0.03
        if near:
            wait += 1
            if wait * DT >= (0.3, 0.3, 0.8)[phase]:
                phase, wait = phase + 1, 0
                if phase == 3:
                    break
    return np.array(out)


def tilt_for(p, i, row):
    """Inclinación con la que el punto de sujeción queda en la fila ``row`` de la imagen (búsqueda en una dimensión)."""
    t = np.linspace(-0.15, 1.0, 116)
    q = np.c_[np.tile(p, (len(t), 1)), t, np.zeros(len(t))]
    _, v, z, _c = view(torch.tensor(q), torch.tensor(g[i]).expand(len(t), 3))
    return float(t[np.where(z.numpy() > 0.03, np.abs(v.numpy() - row), 1e9).argmin()])


def field(i, tau=0.22, k=1.5):
    q, vel, out, calm = q0[i].copy(), np.zeros(5), [], 0
    for _ in range(1200):
        e = goal[i, :2] - q[:2]
        side = np.linalg.norm(e)
        z_ref = LOW + max(side - 0.004, 0.0) / 0.6                    # embudo: baja a medida que se centra
        d = np.r_[e, min(z_ref, q[2] + 0.02) - q[2]]
        n = np.linalg.norm(d)
        v = d / max(n, 1e-9) * V * np.tanh(k * n / V)
        far = np.clip(side / 0.30, 0, 1)
        far = far * far * (3 - 2 * far)
        tilt = far * tilt_for(q[:3], i, 300.0)
        w = W * np.tanh(2.2 * np.array([tilt - q[3], yaw[i] - q[4]]) / W)
        vel += (np.r_[v, w] - vel) * (1 - np.exp(-DT / tau))
        out.append(q.copy())
        q = q + vel * DT
        done = side < 0.002 and abs(q[2] - LOW) < 0.002 and abs(q[3]) < 0.02 and abs(q[4] - yaw[i]) < 0.02
        calm = calm + 1 if done else 0
        if calm * DT >= 0.8:
            break
    return np.array(out)


def mj(t):
    t = np.clip(t, 0, 1)
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def minjerk(i):
    d = goal[i] - q0[i]
    T = max(1.875 * np.hypot(np.linalg.norm(d[:2]) / 0.80, abs(d[2])) / V, 1.875 * abs(d[3]) / 0.8 / W, 1.875 * abs(d[4]) / 0.8 / W)
    t = np.arange(0, T + 1.0, DT) / T
    return q0[i] + d * np.c_[mj(t / 0.80), mj(t / 0.80), mj((t - 0.05) / 0.95), mj(t / 0.8), mj(t / 0.8)]


def visible_plan(base):
    """Todas a la vez: parte de la de mínima sacudida y ajusta puntos de control (spline cúbica) para no perder de vista el punto."""
    K, M = 14, 140
    lens = np.array([len(b) for b in base])
    ref = torch.tensor(np.stack([np.stack([np.interp(np.linspace(0, 1, M), np.linspace(0, 1, len(b)), b[:, k]) for k in range(5)], -1) for b in base]))
    x = torch.linspace(0, K - 1, M, dtype=torch.float64)
    B = torch.stack([torch.clamp(1 - (x - k).abs() / 2, min=0) ** 2 * (1 + (x - k).abs()) for k in range(K)], -1)
    B = B / B.sum(-1, keepdim=True)
    w = torch.zeros(N, K, 5, dtype=torch.float64, requires_grad=True)
    env = torch.sin(torch.linspace(0, np.pi, M, dtype=torch.float64))[None, :, None] ** 0.75      # no toca el inicio ni el final
    P, dt = torch.tensor(g)[:, None], torch.tensor(lens * DT / M)[:, None, None]
    opt = torch.optim.Adam([w], lr=0.012)
    s = torch.linspace(0, 1, M, dtype=torch.float64)[None]
    for _ in range(700):
        q = ref + env * (B @ w)
        u, v, z, _c = view(q, P.expand(-1, M, -1))
        lost = torch.relu((u - CX).abs() / 320 - 0.80) + torch.relu((v - 200).abs() / 240 - 0.72)
        vel = (q[:, 1:] - q[:, :-1]) / dt
        acc = (vel[:, 1:] - vel[:, :-1]) / dt
        jerk = (acc[:, 1:] - acc[:, :-1]) / dt
        lim = torch.relu(vel[..., :3].norm(dim=-1) / V - 0.98) ** 2 + (torch.relu(vel[..., 3:].abs() / W - 0.98) ** 2).sum(-1)
        h = q[..., 2] - LOW
        side = (q[..., :2] - P[..., :2]).norm(dim=-1)
        funnel = torch.relu(side - 0.6 * h - 0.004) * (h < 0.10)                                   # los últimos 10 cm, casi verticales
        cost = 4.0 * (lost**2).mean() + 20 * lim.mean() + 60 * (funnel**2).mean() * 100 + 2e-3 * (jerk[..., :3] ** 2).mean() + 2e-4 * (jerk[..., 3:] ** 2).mean() \
            + 0.02 * ((env * (B @ w)) ** 2).mean()
        opt.zero_grad()
        cost.backward()
        opt.step()
    q = (ref + env * (B @ w)).detach().numpy()
    return [np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, M), q[i, :, k]) for k in range(5)], -1) for i, n in enumerate(lens)]


def features(trajs):
    """Observación (lo que da la cámara más la altura e inclinación) y acción (desplazamiento en 0,4 s, en el marco de la brida)."""
    O, U, E = [], [], []
    H = 8
    for i, q in enumerate(trajs):
        t = torch.tensor(q)
        *_, c = view(t, torch.tensor(g[i]).expand(len(q), 3))
        R = frames(t)
        rel = torch.tensor(yaw[i]) - t[:, 4]
        o = torch.cat([c / 0.10, torch.stack([rel / 0.35, t[:, 2] / 0.10, t[:, 3] / 0.25], -1)], -1)
        vc = torch.cat([torch.zeros(2, 3, dtype=c.dtype), c[2:] - c[:-2]]) / (V * 2 * DT)             # la política ve dos cuadros: conoce la velocidad
        o = torch.cat([o, 0.7 * vc], -1)
        j = np.minimum(np.arange(len(q)) + H, len(q) - 1)
        dp = (R.transpose(-1, -2) @ (t[j, :3] - t[:, :3])[..., None])[..., 0]
        O.append(o.numpy()[::2])
        U.append(torch.cat([dp / (V * H * DT), (t[j, 3:] - t[:, 3:]) / (W * H * DT)], -1).numpy()[::2])
        E.append(np.full(len(O[-1]), i))
    return np.concatenate(O), np.concatenate(U), np.concatenate(E)


def divergence(trajs, k=8):
    O, U, E = map(torch.tensor, features(trajs))
    err = []
    for a in range(0, len(O), 512):
        d = torch.cdist(O[a:a + 512], O)
        d[E[a:a + 512, None] == E[None]] = 1e9
        n = d.topk(k, largest=False).indices
        err.append((U[n].mean(1) - U[a:a + 512]).norm(dim=-1))
    return float(torch.cat(err).square().mean().sqrt() / (U - U.mean(0)).norm(dim=-1).square().mean().sqrt())


P = [pid(i) for i in range(N)]
M = [minjerk(i) for i in range(N)]
S = visible_plan(M)
F = [field(i) for i in range(N)]
res = {}
for name, tr in (("PID actual", P), ("Mínima sacudida", M), ("Optimizada con visibilidad", S), ("Campo autónomo con visibilidad", F)):
    dur, vis, jr, idle, vmax, last = [], [], [], [], [], []
    for i, q in enumerate(tr):
        u, v, z, _ = view(torch.tensor(q), torch.tensor(g[i]).expand(len(q), 3))
        inside = ((u > 16) & (u < 624) & (v > 12) & (v < 462) & (z > 0.05)).numpy()
        sp = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1) / DT
        om = np.abs(np.diff(q[:, 3:], axis=0)).max(1) / DT
        dur.append(len(q) * DT)
        vis.append(inside.mean())
        last.append(bool(inside[-1]))
        jr.append(np.sqrt((np.diff(q[:, :3], n=3, axis=0) ** 2).sum(1).mean()) / DT**3)
        idle.append(((sp < 0.005) & (om < 0.02)).mean())
        vmax.append(sp.max())
    q = lambda x: [round(float(np.percentile(x, p)), 3) for p in (10, 50, 90)]
    res[name] = {"duracion_s": q(dur), "visible_frac": q(vis), "episodios_siempre_visible": round(float(np.mean(np.array(vis) > 0.999)), 3), "sacudida_rms_m_s3": q(jr),
                 "quieta_frac": q(idle), "vel_max_m_s": q(vmax), "accion_no_predecible": round(divergence(tr), 3)}
    print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
json.dump({"n": N, "percentiles": [10, 50, 90], "resultados": res}, open(sys.argv[1] if len(sys.argv) > 1 else "resultados.json", "w"), indent=1, ensure_ascii=False)
np.savez_compressed("/tmp/expertos.npz", g=g, yaw=yaw, **{f"{n}{i}": t[i] for n, t in (("P", P), ("M", M), ("S", S), ("F", F)) for i in range(6)})
