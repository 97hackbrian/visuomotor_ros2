"""Imprime (stdout, un JSON) la configuración REAL de los nodos del ensayo, leída con el servicio de parámetros.

Se guarda como run_config.json en cada intento (run_trial_fast.sh). Un nodo que no responde da null en sus valores;
nunca lanza excepción por eso. Tiempo total acotado a ~8 s. Compatible con Python 3.8 (ROS 2 Humble en la Jetson).
"""
import json
import os
import time
from datetime import datetime

import rclpy
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters

NODES = {
    "/policy_node": ("checkpoint_path", "n_action_steps", "use_temporal_ensemble", "temporal_ensemble_k",
                     "num_inference_steps", "use_cuda_graph", "enable_neural_auto_stop", "neural_auto_stop_threshold",
                     "neural_auto_stop_patience_steps", "inference_hz"),
    "/xarm5_bridge": ("max_linear_speed_m_s", "max_angular_speed_rad_s", "max_linear_speed_limit_m_s",
                      "max_angular_speed_limit_rad_s", "max_target_distance_m", "dry_run"),
    "/pose_smoother": ("min_cutoff", "beta", "d_cutoff"),
}
ENV_FILE = "/tmp/vtrials/policy_server.env"
TOTAL_S = 8.0   # descubrimiento DDS por wlan0 en la Jetson: puede tardar más de 1 s por nodo


def _value(v):
    """Convierte un ParameterValue a Python (None si no está declarado o el tipo no se soporta)."""
    if v.type == ParameterType.PARAMETER_BOOL:
        return bool(v.bool_value)
    if v.type == ParameterType.PARAMETER_INTEGER:
        return int(v.integer_value)
    if v.type == ParameterType.PARAMETER_DOUBLE:
        return float(v.double_value)
    if v.type == ParameterType.PARAMETER_STRING:
        return str(v.string_value)
    return None


def main():
    rclpy.init()
    node = rclpy.create_node("run_config_reader")
    t_end = time.time() + TOTAL_S
    out = {"time": datetime.now().isoformat(timespec="seconds")}
    for name, params in NODES.items():
        vals = {p: None for p in params}
        try:
            left = max(t_end - time.time(), 0.2)
            cli = node.create_client(GetParameters, name + "/get_parameters")
            if cli.wait_for_service(timeout_sec=min(left, 3.0)):
                req = GetParameters.Request()
                req.names = list(params)
                fut = cli.call_async(req)
                rclpy.spin_until_future_complete(node, fut, timeout_sec=max(t_end - time.time(), 0.5))
                if fut.result() is not None:
                    for p, v in zip(params, fut.result().values):
                        vals[p] = _value(v)
        except Exception:
            pass
        out[name.strip("/")] = vals
    out["policy_server_env"] = None
    try:
        if os.path.exists(ENV_FILE):
            env = {}
            for line in open(ENV_FILE).read().splitlines():
                if "=" in line:
                    k, _, v = line.partition("=")
                    env[k] = v
            out["policy_server_env"] = env
    except OSError:
        pass
    print(json.dumps(out, ensure_ascii=False))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
