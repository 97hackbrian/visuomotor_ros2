"""The fingerprint of the world changes with any file it uses, not only with the .usda, and with no other (tools/sim/celda_xarm5/world_fingerprint.py)."""
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "sim" / "celda_xarm5"
sys.path.insert(0, str(TOOLS))
from world_fingerprint import world_fingerprint  # noqa: E402


def test_it_changes_with_the_texture_of_a_tool_and_not_with_a_file_nobody_uses(tmp_path):
    world, d = tmp_path / "celda_xarm5.usda", tmp_path / "celda_xarm5" / "herramientas" / "sickle"
    d.mkdir(parents=True)
    world.write_text("#usda 1.0")
    (d / "textura.png").write_bytes(b"one")
    used = ["celda_xarm5.usda", "celda_xarm5/herramientas/sickle/textura.png"]
    before = world_fingerprint(world, used)
    (d / "notes.txt").write_text("only on this computer")
    assert world_fingerprint(world, used) == before
    (d / "textura.png").write_bytes(b"another")
    after = world_fingerprint(world, used)
    assert after != before
    (d / "textura.png").rename(d / "orm.png")
    assert world_fingerprint(world, [used[0], used[1].replace("textura", "orm")]) not in (before, after)


@pytest.mark.skipif(subprocess.run([sys.executable, "-c", "from pxr import UsdUtils"], capture_output=True).returncode != 0, reason="needs USD (image visuomotor_scan_refine)")
def test_the_list_has_what_the_world_uses_even_if_it_is_only_named_in_a_text(tmp_path):
    def listed():
        return subprocess.run([sys.executable, str(TOOLS / "world_fingerprint.py"), str(world)], capture_output=True, text=True)

    world, d = tmp_path / "celda_xarm5.usda", tmp_path / "celda_xarm5"
    for f in ("sickle/textura.png", "sickle/notes.txt", "skies/noon.hdr", "skies/unused.hdr"):
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_bytes(b"x")
    (d / "sickle" / "tool.usda").write_text('#usda 1.0\n(\n    defaultPrim = "Tool"\n)\ndef Xform "Tool"\n{\n    asset color = @./textura.png@\n}\n')
    world.write_text('#usda 1.0\ndef Xform "World"\n{\n    custom string code = "sky = celda_xarm5/skies/noon.hdr"\n    def "Sickle" (\n        references = @celda_xarm5/sickle/tool.usda@\n    )\n    {\n    }\n}\n')
    assert listed().stdout.split() == ["celda_xarm5.usda", "celda_xarm5/sickle/textura.png", "celda_xarm5/sickle/tool.usda", "celda_xarm5/skies/noon.hdr"]
    (d / "skies" / "noon.hdr").unlink()
    gone = listed()
    assert gone.returncode != 0 and "noon.hdr" in gone.stderr


def test_comparing_worlds_shows_the_grasping_rule_that_was_lost(tmp_path):
    from compare_worlds import differences, tools
    for name, facing in (("a", "[0.0, 0.1, -0.99]"), ("b", "null")):
        (tmp_path / name).write_text('x = {"color": 1, "tools": {"/World/Herramientas/fruit_picker": {"facing": %s, "yaw": 90.0, "rest_poses": [{"roll_deg": 7.9}]}}, "y": 2}' % facing)
    a, b = tools(tmp_path / "a"), tools(tmp_path / "b")
    assert differences(a, b) == [(".fruit_picker.facing", [0.0, 0.1, -0.99], None)]
    assert differences(a, a) == []
