"""The fingerprint of the world changes with any file it uses, not only with the .usda (tools/sim/celda_xarm5/world_fingerprint.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "sim" / "celda_xarm5"))
from world_fingerprint import world_fingerprint  # noqa: E402


def test_it_changes_with_the_texture_of_a_tool(tmp_path):
    world, d = tmp_path / "celda_xarm5.usda", tmp_path / "celda_xarm5" / "herramientas" / "sickle"
    d.mkdir(parents=True)
    world.write_text("#usda 1.0")
    (d / "textura.png").write_bytes(b"one")
    before = world_fingerprint(world)
    assert world_fingerprint(world) == before
    (d / "textura.png").write_bytes(b"another")
    after = world_fingerprint(world)
    assert after != before
    (d / "textura.png").rename(d / "orm.png")
    assert world_fingerprint(world) not in (before, after)


def test_comparing_worlds_shows_the_grasping_rule_that_was_lost(tmp_path):
    from compare_worlds import differences, tools
    for name, facing in (("a", "[0.0, 0.1, -0.99]"), ("b", "null")):
        (tmp_path / name).write_text('x = {"color": 1, "tools": {"/World/Herramientas/fruit_picker": {"facing": %s, "yaw": 90.0, "rest_poses": [{"roll_deg": 7.9}]}}, "y": 2}' % facing)
    a, b = tools(tmp_path / "a"), tools(tmp_path / "b")
    assert differences(a, b) == [(".fruit_picker.facing", [0.0, 0.1, -0.99], None)]
    assert differences(a, a) == []
