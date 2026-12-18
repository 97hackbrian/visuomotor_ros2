"""Robustez ante cortes de energía: fsync, selección de reanudación y reparación de CSV truncados."""
import csv
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "visuomotor_ros2"))
sys.path.insert(0, str(REPO / "tools" / "sim"))

from visuomotor_ros2.io_utils import fsync_tree, pick_resume_dir, repair_csv_tail  # noqa: E402


def test_fsync_tree(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "x.bin").write_bytes(b"1")
    (tmp_path / "a" / "b" / "y.bin").write_bytes(b"2")
    fsync_tree(tmp_path)
    fsync_tree(tmp_path / "a")


def _mk(d, text="ok"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "rl_state.pt").write_text(text)


def _load(p):
    t = Path(p).read_text()
    if t == "bad":
        raise RuntimeError("truncado")
    return t


def test_pick_last_then_old_then_iter(tmp_path):
    msgs = []
    _mk(tmp_path / "last", "bad")
    _mk(tmp_path / "last.old", "old")
    _mk(tmp_path / "checkpoints" / "iter_10", "i10")
    _mk(tmp_path / "checkpoints" / "iter_20", "i20")
    d, src, st = pick_resume_dir(tmp_path, _load, msgs.append)
    assert (src, st) == ("last.old", "old") and msgs
    _mk(tmp_path / "last.old", "bad")
    d, src, st = pick_resume_dir(tmp_path, _load, msgs.append)
    assert (src, st) == ("checkpoints/iter_20", "i20")
    _mk(tmp_path / "checkpoints" / "iter_20", "bad")
    assert pick_resume_dir(tmp_path, _load)[1] == "checkpoints/iter_10"
    (tmp_path / "last" / "rl_state.pt").write_text("ok")
    assert pick_resume_dir(tmp_path, _load)[1] == "last"


def test_pick_nothing_raises(tmp_path):
    with pytest.raises(RuntimeError):
        pick_resume_dir(tmp_path, _load)
    _mk(tmp_path / "last", "bad")
    with pytest.raises(RuntimeError):
        pick_resume_dir(tmp_path, _load)


@pytest.mark.parametrize("tail", ["3,c", "3,c,9,", "3"])
def test_repair_truncated_tail(tmp_path, tail):
    p = tmp_path / "a.csv"
    p.write_text("a,b,c\n1,2,3\n" + tail)
    msgs = []
    assert repair_csv_tail(p, msgs.append) == 1 and msgs
    assert p.read_text() == "a,b,c\n1,2,3\n"
    assert list(tmp_path.glob("a.pre_repair_*.csv"))
    assert repair_csv_tail(p) == 0


def test_repair_complete_line_without_newline_and_wrong_fields(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("a,b,c\n1,2,3\n4,5,6")  # completa pero sin salto final: se descarta
    assert repair_csv_tail(p) == 1
    assert p.read_text() == "a,b,c\n1,2,3\n"
    p.write_text("a,b,c\n1,2,3\n4,5\n")  # con salto pero faltan campos
    assert repair_csv_tail(p) == 1


def test_repair_intact_and_header_only(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("a,b,c\n1,2,3\n")
    assert repair_csv_tail(p) == 0
    p.write_text("a,b,c\n")
    assert repair_csv_tail(p) == 0
    assert not list(tmp_path.glob("*.pre_repair_*"))


def test_eval_load_done_keys_repairs(tmp_path):
    import eval_policies_sim as ev
    p = tmp_path / "e.csv"
    row = {c: "0" for c in ev.COLUMNS}
    row.update(model_id="m", pose_set="s", pose_id="p1", seed="1")
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ev.COLUMNS)
        w.writeheader()
        w.writerow(row)
    with open(p, "a") as fh:
        fh.write("m,s,p2,2,tru")
    assert ev.load_done_keys(p) == {("m", "s", "p1", 1)}
    ev.append_row(p, dict(row, pose_id="p3", seed="3"))
    assert len(ev.load_done_keys(p)) == 2


def test_node_trim_uses_repair():
    src = (REPO / "visuomotor_ros2/visuomotor_ros2/rl_train_node.py").read_text()
    assert "repair_csv_tail(path" in src and "fsync_tree(tmp)" in src
