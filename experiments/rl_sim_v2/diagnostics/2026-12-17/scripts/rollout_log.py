"""Rollout determinista de la base registrando, por paso: estado, acción ejecutada, gripper, done y distancia al objeto.

Uso: rollout_log.py POSES_JSON POSE_ID OUT_DIR N_STEPS ACT_STEPS
"""
import csv
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import torch
from rclpy.executors import MultiThreadedExecutor

sys.path.insert(0, "/tmp/envsnap")
sys.path.insert(0, "/ros/tools/sim")
from eval_policies_sim import load_env_config  # noqa: E402
from visuomotor_core.models.dppo_adapter import DPPOConfig, DPPOPolicyAdapter  # noqa: E402
from visuomotor_ros2.gym_ros2_env import GymROS2Env  # noqa: E402

poses_json, pose_id, out, n_steps, act_steps = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
pose = next(p for p in json.load(open(poses_json))["poses"] if p["pose_id"] == pose_id)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

rclpy.init()
node = rclpy.create_node("rollout_log")
cfg = load_env_config(Path("/ros/visuomotor_ros2/config/rl_training_params.yaml"), 2400)
import os
cfg["target_frame_topic"] = os.environ.get("TARGET_TOPIC", cfg["target_frame_topic"])
print("target_frame_topic", cfg["target_frame_topic"], flush=True)
env = GymROS2Env(node=node, config=cfg)
ex = MultiThreadedExecutor()
ex.add_node(node)
th = threading.Thread(target=ex.spin, daemon=False)
th.start()
ad = DPPOPolicyAdapter(pretrained_path=Path("/ros/visuomotor_core/outputs/train_500_dataV7_fixed"), critic_type="vit",
                       device="cuda", dppo_config=DPPOConfig(denoising_steps=10, ft_denoising_steps=10, eta=0.0, act_steps=act_steps))
ad.eval()

obs, info = env.reset(options={"spawn_pose": (pose["x_w"], pose["y_w"], pose["z_w"], pose["yaw"]), "spawn_region": pose["tier"]})
obj = np.asarray(info["initial_obj_pos"], float)
rows, step, macro, t0 = [], 0, 0, time.time()
g = torch.Generator(device="cuda")
g.manual_seed(1)
done_ep = False
def canon(o):
    if os.environ.get("CANON", "0") != "1":
        return o
    s = np.array(o["observation.state"], copy=True)
    neg = s[:, 6] < 0
    s[neg, 3:7] *= -1
    return {**o, "observation.state": s}


while step < n_steps and not done_ep:
    obs = canon(obs)
    with torch.no_grad():
        o = {k: torch.tensor(np.asarray(v))[None].float().cuda() for k, v in obs.items()}
        acts = ad.sample_actions_with_chain(ad.encode_obs(o), deterministic=True, generator=g)["actions"][0].cpu().numpy()
    for j, a in enumerate(acts):
        st = obs["observation.state"][-1]
        if step % 25 == 0:
            img = obs["observation.image"][-1]
            cv2.imwrite(str(out / f"img_{step:04d}.png"),
                        cv2.cvtColor((img.transpose(1, 2, 0) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
        obs, r, term, trunc, info = env.step(a)
        obs = canon(obs)
        rows.append({"step": step, "macro": macro, "j": j,
                     "sx": st[0], "sy": st[1], "sz": st[2], "sqx": st[3], "sqy": st[4], "sqz": st[5], "sqw": st[6], "sgrip": st[7],
                     "ax": a[0], "ay": a[1], "az": a[2], "aqx": a[3], "aqy": a[4], "aqz": a[5], "aqw": a[6], "agrip": a[7], "adone": a[8],
                     "d_state_obj": float(np.linalg.norm(st[:2] - obj[:2])), "obs_dt_sim": info.get("obs_dt_sim"),
                     "outcome": info.get("outcome", "")})
        step += 1
        if term or trunc:
            done_ep = True
            break
    macro += 1
with open(out / "rollout.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(json.dumps({"obj_lb": obj.round(4).tolist(), "steps": step, "wall_s": round(time.time() - t0, 1)}))
ex.shutdown()
th.join(timeout=5)
node.destroy_node()
rclpy.try_shutdown()
