"""Identificación: reproduce en la sim las ACCIONES grabadas de episodios v7 (fase de aproximación, hasta el cierre de
la pinza) y compara la respuesta del brazo con los ESTADOS grabados.

Uso: replay_sysid.py V7_ZARR EPISODES(csv) OUT_JSON
Variables: CONTROL_PERIOD (s sim; vacío = YAML), TARGET_TOPIC (vacío = YAML), LABEL.
Métricas por episodio (con el desplazamiento de inicio corregido):
  - err_pos_mm: |p_sim(t) - p_v7(t)| (mediana, p90) ; err_rot_deg: ángulo entre q_sim(t) y q_v7(t) (mediana, p90)
  - lag_pos_mm / lag_rot_deg: separación acción-estado en la sim y en v7 (mediana, p90)
  - step_pos_mm / step_rot_deg: avance por paso del estado (p90, máx) en la sim y en v7
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import zarr
from rclpy.executors import MultiThreadedExecutor

sys.path.insert(0, "/ros/tools/sim")
from eval_policies_sim import load_env_config  # noqa: E402
from visuomotor_ros2.gym_ros2_env import GymROS2Env  # noqa: E402

zpath, eps, out = sys.argv[1], [int(e) for e in sys.argv[2].split(",")], Path(sys.argv[3])
T_LB = np.array([0.6387, 0.8388])
TH = -0.002878


def lb_to_world(x, y):
    dx, dy = x - T_LB[0], y - T_LB[1]
    c, s = np.cos(-TH), np.sin(-TH)
    return c * dx - s * dy, s * dx + c * dy


def ang(q1, q2):
    d = np.abs(np.sum(q1 * q2, axis=-1)) / (np.linalg.norm(q1, axis=-1) * np.linalg.norm(q2, axis=-1))
    return 2 * np.degrees(np.arccos(np.clip(d, 0, 1)))


def pct(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


rclpy.init()
node = rclpy.create_node("replay_sysid")
cfg = load_env_config(Path("/ros/visuomotor_ros2/config/rl_training_params.yaml"), 5000)
if os.environ.get("CONTROL_PERIOD"):
    cfg["control_period_s"] = float(os.environ["CONTROL_PERIOD"])
if os.environ.get("TARGET_TOPIC"):
    cfg["target_frame_topic"] = os.environ["TARGET_TOPIC"]
env = GymROS2Env(node=node, config=cfg)
ex = MultiThreadedExecutor()
ex.add_node(node)
th = threading.Thread(target=ex.spin, daemon=False)
th.start()

z = zarr.open(zpath, "r")
res = {"label": os.environ.get("LABEL", ""), "control_period_s": cfg.get("control_period_s"),
       "target_frame_topic": cfg["target_frame_topic"], "episodes": []}
for e in eps:
    S = np.asarray(z[f"episode_{e}/state"], float)
    A = np.asarray(z[f"episode_{e}/action"], float)
    close = np.where(A[:, 7] <= -0.005)[0]
    n = int(close[0]) if len(close) else len(A)
    gx, gy = A[n - 1, 0], A[n - 1, 1]
    # objeto lejos del punto de agarre (para no tocarlo)
    ox, oy = (0.30, -0.20) if gy > 0.02 else (0.27, 0.20)
    wx, wy = lb_to_world(ox, oy)
    obs, info = env.reset(options={"spawn_pose": (wx, wy, 0.44, 0.0), "spawn_region": "sysid"})
    s0 = np.asarray(obs["observation.state"][-1], float)
    off = s0[:3] - S[0, :3]
    sim_s, t0 = [s0], time.time()
    for t in range(n):
        a = A[t].copy()
        a[:3] += off
        a[7] = 0.0
        obs, r, term, trunc, info = env.step(a.astype(np.float32))
        sim_s.append(np.asarray(obs["observation.state"][-1], float))
        if trunc or term:
            break
    P = np.array(sim_s)[: n + 1]
    m = min(len(P) - 1, n)
    Sv = S[1: m + 1]
    Ps = P[1: m + 1]
    Av = A[:m].copy()
    Av[:, :3] += off
    ep = {
        "episode": e, "steps": int(m), "wall_s": round(time.time() - t0, 1),
        "err_pos_mm": [pct(np.linalg.norm(Ps[:, :3] - (Sv[:, :3] + off), axis=1) * 1e3, p) for p in (50, 90)],
        "err_rot_deg": [pct(ang(Ps[:, 3:7], Sv[:, 3:7]), p) for p in (50, 90)],
        "lag_pos_mm_sim": [pct(np.linalg.norm(Av[:, :3] - Ps[:, :3], axis=1) * 1e3, p) for p in (50, 90)],
        "lag_pos_mm_v7": [pct(np.linalg.norm(A[:m, :3] - S[1: m + 1, :3], axis=1) * 1e3, p) for p in (50, 90)],
        "lag_rot_deg_sim": [pct(ang(Av[:, 3:7], Ps[:, 3:7]), p) for p in (50, 90)],
        "lag_rot_deg_v7": [pct(ang(A[:m, 3:7], S[1: m + 1, 3:7]), p) for p in (50, 90)],
        "step_pos_mm_sim": [pct(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1) * 1e3, p) for p in (90, 100)],
        "step_pos_mm_v7": [pct(np.linalg.norm(np.diff(S[: m + 1, :3], axis=0), axis=1) * 1e3, p) for p in (90, 100)],
        "step_rot_deg_sim": [pct(ang(P[1:, 3:7], P[:-1, 3:7]), p) for p in (90, 100)],
        "step_rot_deg_v7": [pct(ang(S[1: m + 1, 3:7], S[:m, 3:7]), p) for p in (90, 100)],
        "final_pos_err_mm": float(np.linalg.norm(Ps[-1, :3] - (Sv[-1, :3] + off)) * 1e3),
    }
    res["episodes"].append(ep)
    print(json.dumps({k: (np.round(v, 2).tolist() if isinstance(v, list) else v) for k, v in ep.items()}), flush=True)
out.write_text(json.dumps(res, indent=1))
ex.shutdown()
th.join(timeout=5)
node.destroy_node()
rclpy.try_shutdown()
