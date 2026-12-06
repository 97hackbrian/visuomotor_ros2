"""``policy_node`` con nube de puntos de entrada (5b): suscripciones, emparejamiento por sello y paridad con el dataset.

Requiere ROS 2 cargado (``source /opt/ros/jazzy/setup.bash``) y ``visuomotor_msgs`` (``install/setup.bash``). El modelo es
diminuto y con pesos al azar, en CPU; no se publica ningún tópico real ni se toca hardware. Se llama a los callbacks
directamente, sin ``spin``.
"""

import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("visuomotor_msgs")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "visuomotor_core"))      # el código fuente manda sobre install/
sys.path.insert(0, str(ROOT / "visuomotor_ros2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from builtin_interfaces.msg import Time  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402

from test_state_conditioning_aux import tiny_config, tiny_stats  # noqa: E402
from visuomotor_core.geometry import pointcloud as pc  # noqa: E402
from visuomotor_core.models.diffusion_policy import DiffusionPolicy  # noqa: E402
from visuomotor_ros2.policy_node import PolicyNode  # noqa: E402

K640 = [606.76, 0.0, 321.99, 0.0, 606.48, 254.72, 0.0, 0.0, 1.0]
STAMP = Time(sec=100, nanosec=500_000_000)


def tiny_checkpoint(directory: str, cloud: bool) -> str:
    """Checkpoint diminuto de pesos al azar con imagen de 256 (la nube exige image_size = 256)."""
    extra = dict(point_cloud_input=True, point_cloud_n_points=256, point_cloud_min_points=16,
                 point_cloud_hidden_dims=[8, 16, 32]) if cloud else {}
    cfg = tiny_config(input_shapes={"observation.image": [3, 256, 256], "observation.state": [8]},
                      crop_shape=(224, 224), **extra)
    DiffusionPolicy(cfg, dataset_stats=tiny_stats(cfg)).save_pretrained(directory)
    return directory


def depth_msg(depth: np.ndarray, stamp: Time) -> Image:
    msg = Image()
    msg.header.stamp = stamp
    msg.height, msg.width, msg.encoding, msg.step = depth.shape[0], depth.shape[1], "16UC1", depth.shape[1] * 2
    msg.data = depth.tobytes()
    return msg


@contextmanager
def policy_node(ckpt: str):
    """``PolicyNode`` en modo servicio (queda en IDLE: no publica nada) con el checkpoint dado; lo destruye al salir."""
    rclpy.init(args=["--ros-args", "-p", f"checkpoint_path:={ckpt}", "-p", "episode_mode:=service"])
    node = PolicyNode()
    try:
        yield node
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_node_without_cloud_does_not_subscribe_to_depth():
    with tempfile.TemporaryDirectory() as td:
        with policy_node(tiny_checkpoint(td, cloud=False)) as node:
            assert node.use_point_cloud is False
            assert not node.get_subscriptions_info_by_topic(node.get_parameter("depth_topic").value)
            assert len(node._depth_buffer) == 0


def test_node_cloud_matches_dataset_path_and_handles_missing_depth():
    rng = np.random.default_rng(0)
    depth640 = rng.integers(200, 900, (480, 640)).astype(np.uint16)
    with tempfile.TemporaryDirectory() as td:
        with policy_node(tiny_checkpoint(td, cloud=True)) as node:
            assert node.use_point_cloud is True
            assert node.get_subscriptions_info_by_topic(node.get_parameter("depth_topic").value)
            info = CameraInfo()
            info.height, info.width, info.k = 480, 640, K640
            node._depth_info_cb(info)
            # sin profundidad: nube vacía (indicador 0), la política sigue
            node.latest_img_stamp = 100.5
            pts, valid = node._cloud_observation()
            assert tuple(pts.shape) == (1, 256, 3) and not bool(valid.any())
            # con profundidad emparejada por sello: mismo resultado que la función del dataset con la misma semilla
            node._cloud_rng = np.random.default_rng(7)
            node._depth_cb(depth_msg(depth640, STAMP))
            pts, valid = node._cloud_observation()
            expected = pc.build_cloud_frame(pc.resize_depth(depth640), pc.scale_intrinsics(K640, 640, 480, 256),
                                            node.cloud_params, np.random.default_rng(7))
            np.testing.assert_array_equal(pts[0].cpu().numpy(), expected[0])
            np.testing.assert_array_equal(valid[0].cpu().numpy(), expected[1])
            assert bool(valid.any())
            # sello fuera de tolerancia: vuelve a ser nube vacía
            node.latest_img_stamp = 101.0
            assert not bool(node._cloud_observation()[1].any())
            # un episodio nuevo limpia la profundidad vieja
            node._start_episode_cb(None, type("R", (), {})())
            assert len(node._depth_buffer) == 0 and node.latest_img_stamp is None
