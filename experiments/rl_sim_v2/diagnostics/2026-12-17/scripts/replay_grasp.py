"""Reproduce en la sim el episodio COMPLETO de v7 (acciones grabadas, pinza incluida) con el objeto puesto donde lo
agarró el experto (xy del TCP y yaw de la pinza al cerrar). Mide si el agarre y el levantamiento funcionan hoy: separa
la física del agarre de la precisión de la política.  Uso: replay_grasp.py V7_ZARR EPISODES OUT_JSON"""
import json, math, sys, threading, time
from pathlib import Path
import numpy as np, rclpy, zarr
from rclpy.executors import MultiThreadedExecutor
sys.path.insert(0, "/ros/tools/sim")
from eval_policies_sim import load_env_config  # noqa: E402
from visuomotor_ros2.gym_ros2_env import GymROS2Env  # noqa: E402
T_LB, TH = np.array([0.6387, 0.8388]), -0.002878
def lb_to_world(x, y):
    dx, dy = x - T_LB[0], y - T_LB[1]; c, s = math.cos(-TH), math.sin(-TH)
    return c * dx - s * dy, s * dx + c * dy
def tcp(p, q):
    qx, qy, qz, qw = q
    vz = np.array([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)])
    return p + vz * 0.079
zpath, eps, out = sys.argv[1], [int(e) for e in sys.argv[2].split(",")], Path(sys.argv[3])
rclpy.init(); node = rclpy.create_node("replay_grasp")
cfg = load_env_config(Path("/ros/visuomotor_ros2/config/rl_training_params.yaml"), 5000)
env = GymROS2Env(node=node, config=cfg)
ex = MultiThreadedExecutor(); ex.add_node(node); th = threading.Thread(target=ex.spin); th.start()
z = zarr.open(zpath, "r"); res = []
for e in eps:
    S = np.asarray(z[f"episode_{e}/state"], float); A = np.asarray(z[f"episode_{e}/action"], float)
    tc = int(np.where(A[:, 7] <= -0.005)[0][0])
    pt = tcp(S[tc, :3], S[tc, 3:7]); yaw = 2 * math.atan2(S[tc, 4], S[tc, 3])
    # la trayectoria se traslada para que empiece en HOME (off = HOME - estado inicial de v7); el objeto, igual
    home = np.array([cfg.get("home_x", 0.25), cfg.get("home_y", 0.0), cfg.get("home_z", 0.40)], float)
    off = home - S[0, :3]
    pt = pt + off
    wx, wy = lb_to_world(pt[0], pt[1])
    obs, info = env.reset(options={"spawn_pose": (wx, wy, 0.44, yaw), "spawn_region": "replay_grasp"})
    s0 = np.asarray(obs["observation.state"][-1], float); off = off + (s0[:3] - home)
    obj0 = np.asarray(info["initial_obj_pos"], float)
    r = {"episode": e, "close_step": tc, "obj_target_lb": pt[:2].round(4).tolist(), "obj_spawned_lb": obj0[:2].round(4).tolist(),
         "start_offset_mm": (off * 1000).round(1).tolist(), "steps": len(A)}
    maxlift, clamped_any, outcome, t0 = 0.0, False, None, time.time()
    for t in range(len(A)):
        a = A[t].copy(); a[:3] += off
        obs, rew, term, trunc, info = env.step(a.astype(np.float32))
        maxlift = max(maxlift, float(info.get("delta_z_obj", 0.0)))
        clamped_any = clamped_any or bool(info.get("is_clamped", False))
        if t == tc + 1:
            sc = np.asarray(obs["observation.state"][-1], float)
            r["tcp_obj_xy_at_close_mm"] = float(np.linalg.norm(tcp(sc[:3], sc[3:7])[:2] - obj0[:2]) * 1000)
            r["dist_tcp_obj_at_close_mm"] = float(info.get("dist_tcp_obj", float("nan")) * 1000)
        if term or trunc:
            outcome = info.get("outcome"); break
    r.update(outcome=outcome or info.get("outcome"), max_lift_m=round(maxlift, 4), clamped=clamped_any,
             task_success=bool(info.get("task_success", False)), wall_s=round(time.time() - t0, 1))
    res.append(r); print(json.dumps(r), flush=True)
out.write_text(json.dumps(res, indent=1))
env.close(); ex.shutdown(); th.join(timeout=5); node.destroy_node(); rclpy.try_shutdown()
