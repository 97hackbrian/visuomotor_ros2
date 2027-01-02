"""``policy_node`` with a tool selector: it asks the model for the tool of its ``tool`` parameter, read when each episode starts. Needs ROS 2 loaded; a tiny network with weights at random, on the CPU. Nothing is
published and no hardware is touched."""
import tempfile

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("visuomotor_msgs")
from test_point_cloud_policy_node import policy_node  # noqa: E402
from test_state_conditioning_aux import tiny_config, tiny_stats  # noqa: E402

import rclpy.parameter  # noqa: E402
from visuomotor_core.models.diffusion_policy import DiffusionPolicy  # noqa: E402

TOOLS = ["fruit_picker", "sickle"]


def checkpoint(directory, tools):
    cfg = tiny_config(input_shapes={"observation.image": [3, 256, 256], "observation.state": [8]}, crop_shape=(224, 224), selector_tools=tools)
    DiffusionPolicy(cfg, dataset_stats=tiny_stats(cfg)).save_pretrained(directory)
    return directory


def ask(node, tool):
    node.set_parameters([rclpy.parameter.Parameter("tool", value=tool)])
    return node._start_episode_cb(None, type("R", (), {})())


def test_the_tool_is_read_when_an_episode_starts():
    with tempfile.TemporaryDirectory() as td:
        with policy_node(checkpoint(td, TOOLS)) as node:
            now = lambda: node.selector["observation.selector"].tolist()  # noqa: E731
            assert now() == [[0.0, 0.0]]                                         # nothing asked for
            assert ask(node, "sickle").success and now() == [[0.0, 1.0]]
            busy = ask(node, "fruit_picker")                                     # in the middle of an episode it does not change
            assert not busy.success and now() == [[0.0, 1.0]]
            node._stop_episode_cb(None, type("R", (), {})())
            bad = ask(node, "hammer")
            assert not bad.success and "hammer" in bad.message and "sickle" in bad.message and node.state == "IDLE"
            assert ask(node, "fruit_picker").success and now() == [[1.0, 0.0]]


def test_without_selector_nothing_changes():
    with tempfile.TemporaryDirectory() as td:
        with policy_node(checkpoint(td, [])) as node:
            assert node.tools == [] and ask(node, "sickle").success and node.selector is None
