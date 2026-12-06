#!/usr/bin/env python3
"""Barrido OFFLINE de reactividad del ensamble temporal (``temporal_ensemble_k`` x ``n_action_steps``), sin ROS.

Mide latencia frente a sacudida del comando que ``policy_node`` enviaría al puente. Las predicciones de la red NO
dependen de ``k``: para cada (n, semilla, episodio) se corre el modelo real UNA vez registrando cada trozo (y el paso en
que se pidió), y luego, para cada ``k`` y para el ensamble apagado, se reproducen esos trozos a través del
``DiffusionPolicy.select_action`` REAL (el código de producción del ensamble), sin volver a correr la red.

La observación (imagen + estado) se toma de la demostración (teacher forcing), igual que
``tools/xarm5/replay_policy_offline.py``, cuyas funciones ``load_policy`` y ``replay_episode`` se reutilizan por import
(el lazo, el auto-stop y la semilla son los suyos; aquí solo se le pasa un "grupo" con los arrays ya cargados).

Comprobaciones de exactitud (en el JSON; (a) y (c) detienen la corrida si fallan):
  (a) corrida real sin caché frente a la reproducida (k = 0.2 y ensamble apagado): diferencia máx. <= 1e-5;
  (b) con k = 0, semilla 0, n = 3: ``cmd_err_mm_mean`` por episodio igual al de un replay de referencia (+-1e-3 mm);
  (c) réplica en Python puro de los pesos del ensamble: posición del comando real a 1e-6.

Uso (contenedor):
    python3 tools/xarm5/sweep_temporal_ensemble.py --checkpoint <ckpt> --dataset <zarr> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS = REPO / "deploy/jetson/config/jetson_policy_params.yaml"
DEFAULT_SMOOTHER = REPO / "visuomotor_bringup/config/xarm5/xarm5_pose_smoother_params.yaml"


# --------------------------------------------------------------------------------------------------------------------
# Matemática pura (sin torch): réplica del ensamble, respuesta al escalón, 1-Euro, suavidad, desfase, bootstrap
# --------------------------------------------------------------------------------------------------------------------
def ensemble_weights(k: float, ages) -> np.ndarray:
    """Pesos normalizados ``exp(-k*edad)`` de ``DiffusionPolicy.select_action``."""
    w = np.exp(-float(k) * np.asarray(ages, dtype=np.float64))
    return w / w.sum()


def active_chunks_at(calls, t: int, length: int):
    """Índices de los trozos activos en el paso ``t`` (pedidos en ``calls``; edad = t - paso < longitud)."""
    return [i for i, c in enumerate(calls) if c <= t and (t - c) < length]


def ensemble_position(calls, chunks_pos, n_steps: int, k: float | None, length: int) -> np.ndarray:
    """Réplica del comando de posición ``[T, 3]``: ``k=None`` = ensamble apagado (trozo más nuevo, sin promedio)."""
    out = np.zeros((n_steps, 3))
    for t in range(n_steps):
        idx = active_chunks_at(calls, t, length)
        if k is None:
            i = idx[-1]
            out[t] = chunks_pos[i][t - calls[i]]
        else:
            w = ensemble_weights(k, [t - calls[i] for i in idx])
            out[t] = sum(wi * chunks_pos[i][t - calls[i]] for wi, i in zip(w, idx))
    return out


def newest_chunk_position(calls, chunks_pos, n_steps: int) -> np.ndarray:
    """Posición ``f_t`` del trozo MÁS NUEVO para cada paso (la intención del último trozo pedido)."""
    return ensemble_position(calls, chunks_pos, n_steps, None, max(len(c) for c in chunks_pos))


def step_fractions(n: int, k: float | None, length: int, phase: int = 0, n_after: int | None = None):
    """Fracción de trozos nuevos en el comando, desde el primer trozo nuevo, cuando el objetivo salta de 0 a 1.

    Todos los trozos pedidos desde ``s`` valen 1 y los anteriores 0. ``phase`` desplaza ``s`` dentro del ciclo de
    llamadas (la llamada ocurre cada ``n`` pasos). Devuelve ``(c0 - s, fracciones desde c0)``.
    """
    base = n * math.ceil(length / n)
    s = base + phase
    c0 = n * math.ceil(s / n)
    n_after = n_after or 4 * length
    fr = []
    for t in range(c0, c0 + n_after):
        calls = list(range(0, t + 1, n))
        idx = active_chunks_at(calls, t, length)
        new = np.array([calls[i] >= s for i in idx], dtype=float)
        if k is None:
            fr.append(float(new[-1]))
        else:
            w = ensemble_weights(k, [t - calls[i] for i in idx])
            fr.append(float((w * new).sum()))
    return c0 - s, fr


def step_response(n: int, k: float | None, length: int, hz: float) -> dict:
    """t50/t90 de la respuesta al escalón: desde el primer trozo nuevo y desde el cambio (promedio de las n fases)."""
    out = {}
    from_new, from_change = {50: [], 90: []}, {50: [], 90: []}
    for p in range(n):
        wait, fr = step_fractions(n, k, length, p)
        for q in (50, 90):
            j = next((i for i, f in enumerate(fr) if f >= q / 100.0 - 1e-12), None)
            if j is None:
                raise RuntimeError("la respuesta al escalón no llegó al nivel pedido")
            from_new[q].append(j)
            from_change[q].append(j + wait)
    for q in (50, 90):
        out[f"t{q}_steps"] = float(np.mean(from_new[q]))
        out[f"t{q}_s"] = out[f"t{q}_steps"] / hz
        out[f"t{q}_from_change_steps"] = float(np.mean(from_change[q]))
        out[f"t{q}_from_change_s"] = out[f"t{q}_from_change_steps"] / hz
    return out


class OneEuro:
    """Réplica exacta de ``OneEuroFilter`` de ``visuomotor_bringup/scripts/pose_smoother.py`` (sin rclpy)."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = self.dx_prev = self.t_prev = None

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x, t):
        if self.t_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x
        dt = t - self.t_prev
        if dt <= 0:
            return self.x_prev
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx_hat)
        a = self._alpha(dt, cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


def smooth_positions(pos: np.ndarray, dt: float, sp: dict) -> np.ndarray:
    f = OneEuro(sp["min_cutoff"], sp["beta"], sp["d_cutoff"])
    return np.array([f.filter(np.asarray(p, dtype=np.float64), i * dt) for i, p in enumerate(pos)])


def smooth_quaternions(quat_xyzw: np.ndarray, dt: float, sp: dict) -> np.ndarray:
    """Como el nodo: cuaternión -> Euler 'sxyz' (scipy 'xyz'), desenrollado contra el valor filtrado, 1-Euro, de vuelta."""
    from scipy.spatial.transform import Rotation as R
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eul = R.from_quat(quat_xyzw).as_euler("xyz")
    f = OneEuro(sp["min_cutoff"], sp["beta"], sp["d_cutoff"])
    out = []
    for i, e in enumerate(eul):
        if f.x_prev is not None:
            e = np.unwrap([f.x_prev, e], axis=0)[1]
        out.append(f.filter(e, i * dt))
    return R.from_euler("xyz", np.array(out)).as_quat()


def rotation_steps_deg(quat_xyzw: np.ndarray) -> np.ndarray:
    d = np.abs(np.sum(quat_xyzw[1:] * quat_xyzw[:-1], axis=1))
    return np.degrees(2.0 * np.arccos(np.clip(d, 0.0, 1.0)))


def jerk_rms(pos: np.ndarray, fs: float) -> float:
    """RMS de la norma del jerk (tercera diferencia x fs^3), en m/s^3."""
    d3 = np.diff(pos, n=3, axis=0) * fs ** 3
    return float(np.sqrt(np.mean(np.sum(d3 ** 2, axis=1))))


def smoothness(pos: np.ndarray, quat: np.ndarray, fs: float) -> dict:
    d1 = np.linalg.norm(np.diff(pos, axis=0), axis=1) * 1000.0
    d2 = np.linalg.norm(np.diff(pos, n=2, axis=0), axis=1) * 1000.0
    return {"jerk_rms": jerk_rms(pos, fs), "dpos_p95_mm": float(np.percentile(d1, 95)),
            "d2pos_p95_mm": float(np.percentile(d2, 95)),
            "rot_step_p95_deg": float(np.percentile(rotation_steps_deg(quat), 95))}


def effective_lag(cmd_pos: np.ndarray, demo_pos: np.ndarray, fs: float, lo=-10, hi=20, min_speed=0.03) -> int:
    """Corrimiento entero tau en [lo, hi] que minimiza la media de |c_t - d_{t+tau}| donde la demo se mueve."""
    T = len(demo_pos)
    speed = np.r_[np.linalg.norm(np.diff(demo_pos, axis=0), axis=1) * fs, 0.0]
    moving = speed > min_speed
    best, best_tau = np.inf, 0
    for tau in range(lo, hi + 1):
        t = np.arange(T)
        ok = moving & (t + tau >= 0) & (t + tau < T)
        if ok.sum() < 5:
            continue
        e = np.linalg.norm(cmd_pos[t[ok]] - demo_pos[t[ok] + tau], axis=1).mean()
        if e < best:
            best, best_tau = e, tau
    return best_tau


def bootstrap_ci(x, stat=np.mean, n_boot=2000, seed=12345, alpha=0.05):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    vals = np.array([stat(x[i]) for i in idx])
    return [float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))]


# --------------------------------------------------------------------------------------------------------------------
# Modelo: registro y reproducción de trozos
# --------------------------------------------------------------------------------------------------------------------
def configure(policy, n: int, k: float | None):
    """Fija n y k (k=None apaga el ensamble) ANTES del reset (la cola se dimensiona ahí) y verifica el efecto."""
    policy.config.n_action_steps = int(n)
    policy.config.use_temporal_ensemble = k is not None
    if k is not None:
        policy.config.temporal_ensemble_k = float(k)
        policy.te_k = float(k)  # select_action lo cachea en la primera llamada: se fija a mano
    policy.reset()
    policy.active_chunks = []
    assert policy._queues["action"].maxlen == n, "la cola de acciones no tomó n_action_steps"
    if k is not None:
        assert policy.te_k == float(k), "te_k no tomó el valor pedido"


class StepCounter:
    """Envuelve ``policy.select_action`` para saber en qué paso ocurre cada llamada al modelo."""

    def __init__(self, policy):
        self.policy, self.t = policy, -1
        self._orig = policy.select_action
        policy.select_action = self._call

    def _call(self, batch):
        self.t += 1
        return self._orig(batch)

    def new_episode(self):
        self.t = -1

    def close(self):
        del self.policy.select_action


class Recorder:
    """Registra cada trozo normalizado devuelto por la red, el paso de la llamada y el trozo absoluto resultante."""

    def __init__(self, policy, counter):
        self.policy, self.counter = policy, counter
        self.calls, self.flags, self.raw, self.absolute = [], [], [], []
        self._gen, self._abs = policy.diffusion.generate_actions, policy.actions_to_absolute
        policy.diffusion.generate_actions = self._generate
        policy.actions_to_absolute = self._to_abs

    def _generate(self, batch, return_full_horizon=False):
        out = self._gen(batch, return_full_horizon=return_full_horizon)
        self.calls.append(self.counter.t)
        self.flags.append(bool(return_full_horizon))
        self.raw.append(out.detach().clone())
        return out

    def _to_abs(self, actions, raw_state):
        out = self._abs(actions, raw_state)
        self.absolute.append(out[0].detach().double().cpu().numpy())
        return out

    def close(self):
        del self.policy.diffusion.generate_actions
        del self.policy.actions_to_absolute


class Player:
    """Reemplaza la red: devuelve los trozos registrados en orden y exige que la llamada ocurra en el mismo paso."""

    def __init__(self, policy, counter, calls, raw, n, ensemble):
        self.policy, self.counter, self.calls, self.raw, self.n, self.ensemble = policy, counter, calls, raw, n, ensemble
        self.i = 0
        policy.diffusion.generate_actions = self._generate

    def _generate(self, batch, return_full_horizon=False):
        if self.i >= len(self.calls) or self.counter.t != self.calls[self.i]:
            raise RuntimeError(f"la llamada al modelo ocurrió en el paso {self.counter.t}, "
                               f"se esperaba {self.calls[self.i] if self.i < len(self.calls) else 'ninguna'}")
        if bool(return_full_horizon) != self.ensemble:
            raise RuntimeError("el modo de horizonte pedido no coincide con el del ensamble")
        out = self.raw[self.i].clone()
        self.i += 1
        return out if return_full_horizon else out[:, :self.n]

    def close(self):
        del self.policy.diffusion.generate_actions
        if self.i != len(self.calls):
            raise RuntimeError(f"se consumieron {self.i} de {len(self.calls)} trozos registrados")


# --------------------------------------------------------------------------------------------------------------------
# Métricas por episodio
# --------------------------------------------------------------------------------------------------------------------
def episode_metrics(cmds, stop_t, arr, calls, chunks_pos, k, hz, smoother) -> dict:
    act = arr["action"]
    T = len(cmds)
    gt = np.concatenate([act[1:], act[-1:]], axis=0)
    done_gt = act[:, 8] >= 0.5
    t_done = int(np.argmax(done_gt)) if done_gt.any() else None
    moving = ~done_gt
    err = np.linalg.norm(cmds[:, :3] - gt[:, :3], axis=1) * 1000.0
    f_t = newest_chunk_position(calls, chunks_pos, T)
    lag = np.linalg.norm(cmds[:, :3].astype(np.float64) - f_t, axis=1) * 1000.0
    m = {"cmd_err_mean": float(err[moving].mean()), "cmd_err_p95": float(np.percentile(err[moving], 95)),
         "intent_lag_mean": float(lag[moving].mean()), "intent_lag_p95": float(np.percentile(lag[moving], 95))}
    end = t_done if (t_done is not None and t_done > 8) else T
    pos = cmds[:end, :3].astype(np.float64)
    quat = cmds[:end, 3:7].astype(np.float64)
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    dt = 1.0 / hz
    for tag, p, q in (("raw", pos, quat),
                      ("sm", smooth_positions(pos, dt, smoother), smooth_quaternions(quat, dt, smoother))):
        for key, v in smoothness(p, q, hz).items():
            m[f"{tag}_{key}"] = v
    stop_pos = cmds[stop_t, :3] if stop_t is not None else cmds[-1, :3]
    m["autostop_step"] = stop_t
    m["demo_done_step"] = t_done
    m["autostop_delay_s"] = None if (stop_t is None or t_done is None) else (stop_t - t_done) / hz
    m["stop_to_goal_mm"] = float(np.linalg.norm(stop_pos - act[-1, :3]) * 1000.0)
    m["premature"] = bool(m["autostop_delay_s"] is not None and m["autostop_delay_s"] < -1.0)
    m["tau_star"] = int(effective_lag(cmds[:, :3].astype(np.float64), act[:, :3].astype(np.float64), hz))
    return m


def kkey(k) -> str:
    return "off" if k is None else f"{float(k):g}"


# --------------------------------------------------------------------------------------------------------------------
# Agregación y salidas
# --------------------------------------------------------------------------------------------------------------------
GENERIC = ["cmd_err_mean", "cmd_err_p95", "intent_lag_mean", "intent_lag_p95"] + [
    f"{t}_{m}" for t in ("raw", "sm") for m in ("jerk_rms", "dpos_p95_mm", "d2pos_p95_mm", "rot_step_p95_deg")]


def aggregate(rows, hz, length, ns, ks_all, boot_n, boot_seed) -> list:
    out = []
    for n in ns:
        for kk in ks_all:
            sel = [r for r in rows if r["n"] == n and r["k"] == kk]
            eps = sorted({r["episode"] for r in sel})
            agg = {"n_action_steps": n, "k": kk, "n_episodes": len(eps), "n_rows": len(sel)}
            for key in GENERIC:
                per_ep = np.array([np.mean([r[key] for r in sel if r["episode"] == e]) for e in eps])
                agg[key] = {"mean": float(per_ep.mean()), "median": float(np.median(per_ep)),
                            "mean_ci95": bootstrap_ci(per_ep, np.mean, boot_n, boot_seed),
                            "median_ci95": bootstrap_ci(per_ep, np.median, boot_n, boot_seed)}
            for grp, cond in (("all", lambda r: True), ("reach", lambda r: r["reach"])):
                s = [r for r in sel if cond(r)]
                if not s:
                    agg[f"autostop_{grp}"] = None
                    continue
                delays = [r["autostop_delay_s"] for r in s if r["autostop_delay_s"] is not None]
                stopped = [r for r in s if r["autostop_step"] is not None]
                agg[f"autostop_{grp}"] = {
                    "rows": len(s), "rate": len(stopped) / len(s),
                    "premature": int(sum(r["premature"] for r in s)),
                    "premature_per_seed": float(sum(r["premature"] for r in s) / max(1, len({r["seed"] for r in s}))),
                    "stop_to_goal_mm_median": float(np.median([r["stop_to_goal_mm"] for r in s])),
                    "stop_to_goal_mm_ci95": bootstrap_ci([r["stop_to_goal_mm"] for r in s], np.median, boot_n, boot_seed),
                    "delay_s_median": float(np.median(delays)) if delays else None}
            taus = [r["tau_star"] for r in sel]
            agg["tau_star_s_median"] = float(np.median(taus) / hz)
            agg["step_response"] = step_response(n, None if kk == "off" else float(kk), length, hz)
            out.append(agg)
    return out


def write_csv(path, aggs):
    cols = ["n", "k", "t50_s", "t90_s", "t50_from_change_s", "t90_from_change_s", "tau_star_s_median"]
    for key in GENERIC:
        cols += [f"{key}_mean", f"{key}_mean_ci_lo", f"{key}_mean_ci_hi", f"{key}_median"]
    for grp in ("all", "reach"):
        cols += [f"{grp}_stop_rate", f"{grp}_premature", f"{grp}_stop_to_goal_mm_median", f"{grp}_delay_s_median"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for a in aggs:
            sr = a["step_response"]
            row = [a["n_action_steps"], a["k"], sr["t50_s"], sr["t90_s"], sr["t50_from_change_s"],
                   sr["t90_from_change_s"], a["tau_star_s_median"]]
            for key in GENERIC:
                g = a[key]
                row += [g["mean"], g["mean_ci95"][0], g["mean_ci95"][1], g["median"]]
            for grp in ("all", "reach"):
                s = a[f"autostop_{grp}"]
                row += ([s["rate"], s["premature"], s["stop_to_goal_mm_median"], s["delay_s_median"]] if s
                        else [None] * 4)
            w.writerow(row)


def make_figures(out: Path, aggs, ns, dataset_name, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "grid.color": "#d9d8d4",
                         "grid.linewidth": 0.6, "legend.frameon": False, "font.size": 10})
    C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"

    def err(a, key):
        g = a[key]
        return g["mean"], g["mean"] - g["mean_ci95"][0], g["mean_ci95"][1] - g["mean"]

    for n in ns:
        A = [a for a in aggs if a["n_action_steps"] == n]
        ks = [a for a in A if a["k"] != "off"]
        off = next((a for a in A if a["k"] == "off"), None)
        kv = [float(a["k"]) for a in ks]
        fig, axs = plt.subplots(2, 2, figsize=(12, 9))
        fig.suptitle(f"Temporal-ensemble reactivity sweep, n_action_steps = {n}\n{label} — {dataset_name}",
                     fontsize=12, fontweight="bold")
        ax = axs[0, 0]
        for a in A:
            y, lo, hi = err(a, "sm_jerk_rms")
            x = a["step_response"]["t90_s"]
            ax.errorbar([x], [y], yerr=[[lo], [hi]], fmt="o", color=C2 if a["k"] == "off" else C1, capsize=3)
            ax.annotate(f"k={a['k']}" if a["k"] != "off" else "off", (x, y), textcoords="offset points",
                        xytext=(5, 5), fontsize=8)
        ax.set_xlabel("Step-response t90 from first new chunk (s)")
        ax.set_ylabel("Jerk RMS after 1-Euro smoother (m/s$^3$)")
        ax.set_title("Latency vs. jerk", fontweight="bold")
        ax.grid(True)

        def vs_k(ax, key, ylabel, title):
            m = [err(a, key) for a in ks]
            ax.errorbar(kv, [v[0] for v in m], yerr=[[v[1] for v in m], [v[2] for v in m]], fmt="-o", color=C1,
                        capsize=3, label="ensemble")
            if off:
                y, lo, hi = err(off, key)
                ax.axhline(y, color=C2, ls="--", label="ensemble off")
            ax.set_xlabel("temporal_ensemble_k")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight="bold")
            ax.grid(True)
            ax.legend(fontsize=8)

        vs_k(axs[0, 1], "cmd_err_mean", "Command error vs. next demo pose (mm)", "Command error")
        ax = axs[1, 0]
        s_goal = [a["autostop_reach"]["stop_to_goal_mm_median"] if a["autostop_reach"] else np.nan for a in ks]
        ax.plot(kv, s_goal, "-o", color=C1, label="stop-to-goal median (reachable)")
        if off and off["autostop_reach"]:
            ax.axhline(off["autostop_reach"]["stop_to_goal_mm_median"], color=C1, ls="--", lw=1)
        ax.set_xlabel("temporal_ensemble_k")
        ax.set_ylabel("Stop-to-goal distance (mm)", color=C1)
        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True)
        prem = [a["autostop_reach"]["premature_per_seed"] if a["autostop_reach"] else np.nan for a in ks]
        ax2.plot(kv, prem, "-s", color=C3)
        if off and off["autostop_reach"]:
            ax2.axhline(off["autostop_reach"]["premature_per_seed"], color=C3, ls="--", lw=1)
        ax2.set_ylabel("Premature stops per seed (reachable)", color=C3)
        ax.set_title("Auto-stop (dashed: ensemble off)", fontweight="bold")
        ax.grid(True)
        vs_k(axs[1, 1], "intent_lag_p95", "Intent lag p95 vs. newest chunk (mm)", "Intent lag")
        plt.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out / f"sweep_pareto_n{n}.png", dpi=300, bbox_inches="tight")
        fig.savefig(out / f"sweep_pareto_n{n}.pdf", bbox_inches="tight")
        if n == ns[0]:
            fig.savefig(out / "sweep_pareto.png", dpi=300, bbox_inches="tight")
            fig.savefig(out / "sweep_pareto.pdf", bbox_inches="tight")
        plt.close(fig)


def summary_table(aggs, ns) -> str:
    lines = []
    for n in ns:
        lines += [f"### n_action_steps = {n}", "",
                  "| k | t50 (s) | t90 (s) | jerk raw | jerk smoothed | cmd_err mean (mm) | intent_lag p95 (mm) | "
                  "stop rate (reach) | premature (reach, total) | stop-to-goal median (reach, mm) | tau* (s) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for a in [a for a in aggs if a["n_action_steps"] == n]:
            sr, s = a["step_response"], a["autostop_reach"]
            lines.append(
                f"| {a['k']} | {sr['t50_s']:.3f} | {sr['t90_s']:.3f} | {a['raw_jerk_rms']['mean']:.1f} | "
                f"{a['sm_jerk_rms']['mean']:.1f} | {a['cmd_err_mean']['mean']:.2f} | "
                f"{a['intent_lag_p95']['mean']:.2f} | {s['rate']:.2f} | {s['premature']} | "
                f"{s['stop_to_goal_mm_median']:.1f} | {a['tau_star_s_median']:.2f} |")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--episodes", default="val", help="'val', 'reach' (val sin audit_flags), 'all' o lista")
    ap.add_argument("--params", default=str(DEFAULT_PARAMS))
    ap.add_argument("--smoother-params", default=str(DEFAULT_SMOOTHER))
    ap.add_argument("--k-values", default="0,0.05,0.1,0.2,0.3,0.5,1.0")
    ap.add_argument("--include-off", dest="include_off", action="store_true", default=True)
    ap.add_argument("--no-include-off", dest="include_off", action="store_false")
    ap.add_argument("--n-action-steps", default="3")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--verify-episodes", type=int, default=2)
    ap.add_argument("--verify-k", type=float, default=0.2)
    ap.add_argument("--reference-report", default="", help="replay_report.json de referencia para la comprobación (b)")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--bootstrap-seed", type=int, default=12345)
    ap.add_argument("--max-episodes", type=int, default=0, help="solo depuración")
    ap.add_argument("--label", default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    import torch
    import yaml
    import zarr
    sys.path.insert(0, str(REPO / "tools" / "xarm5"))
    import replay_policy_offline as rp  # load_policy y replay_episode

    t_start = time.time()
    params = yaml.safe_load(open(args.params))["policy_node"]["ros__parameters"]
    smoother = yaml.safe_load(open(args.smoother_params))["pose_smoother"]["ros__parameters"]
    hz = float(params["inference_hz"])
    ks = [float(x) for x in args.k_values.split(",") if x.strip() != ""]
    ns = [int(x) for x in args.n_action_steps.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    modes = ks + ([None] if args.include_off else [])
    ckpt = Path(args.checkpoint)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    root = zarr.open_group(args.dataset, mode="r")
    all_eps = sorted(root.group_keys(), key=lambda s: int(s.split("_")[1]))
    val = None
    for cand in (ckpt / "training_meta.json", ckpt.parent.parent / "training_meta.json"):
        if cand.exists():
            val = json.load(open(cand)).get("val_episodes")
            break
    if args.episodes in ("val", "reach"):
        if not val:
            sys.exit("No se encontraron val_episodes en training_meta.json")
        eps = list(val)
    elif args.episodes == "all":
        eps = all_eps
    else:
        eps = [e.strip() for e in args.episodes.split(",")]
    reach_of = {e: not list(root[e].attrs.get("audit_flags") or []) for e in eps}
    if args.episodes == "reach":
        eps = [e for e in eps if reach_of[e]]
    if args.max_episodes > 0:
        eps = eps[:args.max_episodes]
    print(f"episodios: {len(eps)} ({sum(reach_of[e] for e in eps)} alcanzables) | n={ns} | k={ks} | semillas={seeds}",
          flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = rp.load_policy(ckpt, params, device)
    length = int(policy.config.horizon - policy.config.n_obs_steps + 1)
    cache = {}

    def arrays(e):
        if e not in cache:
            g = root[e]
            cache[e] = {"image": np.asarray(g["image"]), "state": np.asarray(g["state"], dtype=np.float32),
                        "action": np.asarray(g["action"], dtype=np.float32)}
            if policy.config.point_cloud_input:      # 5b: la nube se arma desde la profundidad del episodio
                cache[e]["depth"] = np.asarray(g["depth"])
                cache[e]["camera_K_256"] = list(g.attrs["camera_K_256"])
        return cache[e]

    counter = StepCounter(policy)

    def run_real(e, n, k, seed):
        configure(policy, n, k)
        counter.new_episode()
        cmds, _, stop_t = rp.replay_episode(policy, arrays(e), params, device, seed=seed,
                                            camera_k256=arrays(e).get("camera_K_256"))
        return cmds, stop_t

    def record(e, n, seed):
        configure(policy, n, 0.0)  # parámetros de la Jetson (k = 0)
        counter.new_episode()
        rec = Recorder(policy, counter)
        try:
            cmds, _, stop_t = rp.replay_episode(policy, arrays(e), params, device, seed=seed,
                                                camera_k256=arrays(e).get("camera_K_256"))
        finally:
            rec.close()
        if not all(rec.flags):
            raise RuntimeError("el registro esperaba horizonte completo (ensamble activo)")
        return rec, cmds, stop_t

    def replay(e, n, k, rec, seed):
        configure(policy, n, k)
        counter.new_episode()
        pl = Player(policy, counter, rec.calls, rec.raw, n, ensemble=k is not None)
        try:
            cmds, _, stop_t = rp.replay_episode(policy, arrays(e), params, device, seed=seed,
                                                camera_k256=arrays(e).get("camera_K_256"))
        finally:
            pl.close()
        return cmds, stop_t

    # ---------------- (a) exactitud: corrida real sin caché frente a la reproducida ----------------
    checks = {}
    va = []
    n0, s0 = ns[0], seeds[0]
    for e in eps[:args.verify_episodes]:
        rec, _, _ = record(e, n0, s0)
        for k in (args.verify_k, None):
            c_rep, _ = replay(e, n0, k, rec, s0)
            c_real, _ = run_real(e, n0, k, s0)
            va.append({"episode": e, "k": kkey(k), "max_abs_diff": float(np.abs(c_rep - c_real).max())})
    a_max = max((v["max_abs_diff"] for v in va), default=None)
    checks["a_replay_vs_real"] = {"tolerance": 1e-5, "n": n0, "seed": s0, "max_abs_diff": a_max, "cases": va,
                                  "passed": a_max is not None and a_max <= 1e-5}
    print(f"(a) replay vs modelo real: max diff {a_max}", flush=True)
    if not checks["a_replay_vs_real"]["passed"]:
        (out / "sweep_report.json").write_text(json.dumps({"checks": checks}, indent=2))
        sys.exit("FALLÓ la comprobación (a): las corridas reproducidas no coinciden con el modelo real")

    # ---------------- barrido ----------------
    rows, c_max, off_lag_max = [], 0.0, 0.0
    for n in ns:
        for seed in seeds:
            for e in eps:
                tt = time.time()
                rec, _, _ = record(e, n, seed)
                chunks_pos = [c[:, :3] for c in rec.absolute]
                arr = arrays(e)
                T = len(arr["state"])
                for k in modes:
                    cmds, stop_t = replay(e, n, k, rec, seed)
                    rep = ensemble_position(rec.calls, chunks_pos, T, k, length)
                    dmax = float(np.abs(rep - cmds[:, :3]).max())
                    c_max = max(c_max, dmax)
                    if dmax > 1e-6:
                        raise RuntimeError(f"(c) réplica de pesos: diferencia {dmax:.2e} > 1e-6 (n={n}, k={kkey(k)}, {e})")
                    m = episode_metrics(cmds, stop_t, arr, rec.calls, chunks_pos, k, hz, smoother)
                    if k is None:
                        off_lag_max = max(off_lag_max, m["intent_lag_p95"], m["intent_lag_mean"])
                    rows.append({"n": n, "k": kkey(k), "seed": seed, "episode": e, "reach": reach_of[e], **m})
                print(f"n={n} seed={seed} {e}: {len(rec.calls)} llamadas, {time.time() - tt:.1f} s", flush=True)
    checks["c_weight_replica"] = {"tolerance": 1e-6, "max_abs_diff_m": c_max, "passed": c_max <= 1e-6,
                                  "off_intent_lag_max_mm": off_lag_max}

    # ---------------- (b) contra el replay de referencia ----------------
    ref_path = Path(args.reference_report) if args.reference_report else (
        ckpt.parent.parent / f"replay_e{ckpt.name.split('_')[-1]}" / "replay_report.json")
    b = {"reference": str(ref_path), "tolerance_mm": 1e-3}
    if ref_path.exists() and 3 in ns and 0 in seeds and any(r["k"] == "0" for r in rows):
        ref = {r["episode"]: r["cmd_err_mm_mean"] for r in json.load(open(ref_path))["episodes"]}
        diffs = {}
        for r in rows:
            if r["n"] == 3 and r["k"] == "0" and r["seed"] == 0 and r["episode"] in ref:
                diffs[r["episode"]] = r["cmd_err_mean"] - ref[r["episode"]]
        b.update({"per_episode_diff_mm": diffs, "max_abs_diff_mm": max(abs(v) for v in diffs.values()) if diffs else None})
        b["passed"] = bool(diffs) and b["max_abs_diff_mm"] <= 1e-3
    else:
        b.update({"passed": None, "note": "referencia ausente o n=3, k=0, semilla 0 fuera del barrido"})
    checks["b_reference_replay"] = b
    print(f"(b) vs referencia: {b.get('max_abs_diff_mm')} (passed={b['passed']})", flush=True)
    print(f"(c) réplica de pesos: max diff {c_max:.2e} m; intent_lag apagado máx {off_lag_max:.2e} mm", flush=True)

    ks_all = [kkey(k) for k in modes]
    aggs = aggregate(rows, hz, length, ns, ks_all, args.bootstrap, args.bootstrap_seed)
    report = {"command": " ".join(sys.argv), "checkpoint": str(ckpt), "dataset": args.dataset,
              "params_file": args.params, "smoother_params_file": args.smoother_params,
              "config": {"inference_hz": hz, "num_inference_steps": params["num_inference_steps"],
                         "chunk_length": length, "k_values": ks, "include_off": args.include_off,
                         "n_action_steps": ns, "seeds": seeds, "episodes": eps,
                         "reach_episodes": [e for e in eps if reach_of[e]],
                         "autostop_threshold": params["neural_auto_stop_threshold"],
                         "autostop_patience": params.get("neural_auto_stop_patience_steps"), "smoother": smoother,
                         "bootstrap": args.bootstrap},
              "checks": checks, "aggregates": aggs, "rows": rows, "elapsed_s": time.time() - t_start}
    (out / "sweep_report.json").write_text(json.dumps(report, indent=2))
    write_csv(out / "sweep_summary.csv", aggs)
    make_figures(out, aggs, ns, Path(args.dataset).stem, args.label or ckpt.parent.parent.name + "/" + ckpt.name)
    table = summary_table(aggs, ns)
    (out / "README.md").write_text(
        "# Temporal-ensemble reactivity sweep\n\nComando:\n\n```\n" + " ".join(["python3"] + sys.argv) + "\n```\n\n"
        f"Checkpoint: `{ckpt}`. Dataset: `{args.dataset}`. Episodios: {len(eps)} "
        f"({sum(reach_of[e] for e in eps)} alcanzables). Semillas: {seeds}. Tiempo: {time.time() - t_start:.0f} s.\n\n"
        "Jerk en m/s^3 (media entre episodios; crudo = comando del ensamble, suavizado = tras la réplica del 1-Euro). "
        "t50/t90 desde el primer trozo nuevo.\n\n"
        f"Comprobaciones: (a) {checks['a_replay_vs_real']['max_abs_diff']}; (b) {b.get('max_abs_diff_mm')} "
        f"(passed={b['passed']}); (c) {c_max:.2e}.\n\n" + table)
    print(table)
    print(f"tiempo total {time.time() - t_start:.0f} s")
    counter.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
