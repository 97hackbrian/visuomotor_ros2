"""Llamadas a servicios del entorno con nodo interno propio: funcionan con el nodo principal sin ejecutor y girando.

Usa ROS_DOMAIN_ID=99 y ROS_LOCALHOST_ONLY=1 (nunca el dominio de la simulación); se salta si no hay rclpy."""
import os
import sys
import threading
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("cv_bridge")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visuomotor_ros2"))


def test_service_calls_with_and_without_executor():
    os.environ["ROS_DOMAIN_ID"] = "99"
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from visuomotor_ros2.gym_ros2_env import GymROS2Env

    names = ["solver.error_scale", "pd_gains.trans_x.p", "pd_gains.rot_z.p"]
    rclpy.init()
    srv = Node("cartesian_motion_controller")
    for n in names:
        srv.declare_parameter(n, 0.1)
    srv_ex = MultiThreadedExecutor()
    srv_ex.add_node(srv)
    th = threading.Thread(target=srv_ex.spin, daemon=True)
    th.start()
    node = Node("env_test")
    env = None
    try:
        cfg = {"controller_node": "/cartesian_motion_controller", "controller_param_names": names,
               "controller_param_values": [0.25, 10.0, 5.0], "controller_service_timeout_s": 5.0}
        env = GymROS2Env(node=node, config=cfg)          # aplica los parámetros sin ejecutor propio
        assert env.read_controller_params() == {"solver.error_scale": 0.25, "pd_gains.trans_x.p": 10.0,
                                                "pd_gains.rot_z.p": 5.0}
        main_ex = MultiThreadedExecutor()
        main_ex.add_node(node)
        mth = threading.Thread(target=main_ex.spin, daemon=True)
        mth.start()
        srv.set_parameters([rclpy.parameter.Parameter(names[0], value=0.5)])
        assert env._ensure_controller_params() is True   # nodo principal girando
        main_ex.shutdown()
        mth.join(timeout=5.0)
        main_ex.remove_node(node)
        srv.set_parameters([rclpy.parameter.Parameter(names[0], value=0.5)])
        assert env._ensure_controller_params() is True   # otra vez sin ejecutor
    finally:
        if env is not None:
            env.close()
            env.close()                                  # idempotente
        srv_ex.shutdown()
        node.destroy_node()
        srv.destroy_node()
        rclpy.try_shutdown()
