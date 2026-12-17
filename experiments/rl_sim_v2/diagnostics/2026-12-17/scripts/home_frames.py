"""Guarda la vista de la política en el paso 0 (HOME, objeto asentado) para cada pose de un JSON de poses."""
import json, sys, threading
from pathlib import Path
import cv2, numpy as np, rclpy
from rclpy.executors import MultiThreadedExecutor
sys.path.insert(0, "/ros/tools/sim")
from eval_policies_sim import load_env_config  # noqa: E402
from visuomotor_ros2.gym_ros2_env import GymROS2Env  # noqa: E402
poses = json.load(open(sys.argv[1]))["poses"]; out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
rclpy.init(); node = rclpy.create_node("home_frames")
env = GymROS2Env(node=node, config=load_env_config(Path("/ros/visuomotor_ros2/config/rl_training_params.yaml"), 5000))
ex = MultiThreadedExecutor(); ex.add_node(node); th = threading.Thread(target=ex.spin); th.start()
for p in poses:
    obs, info = env.reset(options={"spawn_pose": (p["x_w"], p["y_w"], p["z_w"], p["yaw"]), "spawn_region": "home_frames"})
    im = (np.clip(obs["observation.image"][-1], 0, 1) * 255).round().astype(np.uint8).transpose(1, 2, 0)
    cv2.imwrite(str(out / f"{p['pose_id']}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    print(p["pose_id"], "ok", flush=True)
env.close(); ex.shutdown(); th.join(timeout=5); node.destroy_node(); rclpy.try_shutdown()
