"""Prueba en vivo del entorno nuevo (config del YAML de RL tal cual): parámetros del controlador, desenrollado de
juntas y reset en tiempo sim. Antes de correrlo se dejan el controlador en 8/7/1.0 y la muñeca enrollada, para ver
que el entorno lo corrige.  Uso: env_live_check.py OUT_JSON"""
import json
import sys
import threading
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor

sys.path.insert(0, "/ros/tools/sim")
from eval_policies_sim import load_env_config  # noqa: E402
from visuomotor_ros2.gym_ros2_env import GymROS2Env  # noqa: E402

rclpy.init()
node = rclpy.create_node("env_live_check")
cfg = load_env_config(Path("/ros/visuomotor_ros2/config/rl_training_params.yaml"), 5000)
env = GymROS2Env(node=node, config=cfg)          # aplica los parámetros del controlador (sin executor)
ex = MultiThreadedExecutor()
ex.add_node(node)
th = threading.Thread(target=ex.spin, daemon=False)
th.start()
out = {"controller_after_init": env.read_controller_params(), "resets": []}
for k, pose in enumerate([(-0.389, -0.789, 0.44, 0.0), (-0.409, -0.889, 0.44, 1.0)]):
    obs, info = env.reset(options={"spawn_pose": pose, "spawn_region": "live_check"})
    q = obs["observation.state"][-1][3:7]
    r = {k2: (v.tolist() if isinstance(v, np.ndarray) else v) for k2, v in info.items()}
    r["state_q"] = np.round(q, 4).tolist()
    # 30 pasos quieto en la pose actual: el estado no debe moverse y el cuaternión debe tener qw >= 0
    s0 = np.asarray(obs["observation.state"][-1], float)
    qw = []
    for _ in range(30):
        a = np.zeros(9, np.float32)
        a[:7] = s0[:7]
        obs, *_ = env.step(a)
        qw.append(float(obs["observation.state"][-1][6]))
    r["hold_drift_mm"] = float(np.linalg.norm(np.asarray(obs["observation.state"][-1][:3]) - s0[:3]) * 1e3)
    r["min_qw_hold"] = min(qw)
    out["resets"].append(r)
    print(json.dumps(r, default=str), flush=True)
out["controller_end"] = env.read_controller_params()
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out["controller_end"]))
env.close()
ex.shutdown()
th.join(timeout=5)
node.destroy_node()
rclpy.try_shutdown()
