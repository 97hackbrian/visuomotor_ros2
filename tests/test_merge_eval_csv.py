"""Pruebas de tools/sim/merge_eval_csv.py y de eval_sharded.sh --dry-run (sin ROS ni simulación)."""
import csv
import os
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "tools", "sim"))
import merge_eval_csv as M  # noqa: E402

H1 = ["model_id", "pose_set", "pose_id", "seed", "host"]


def _w(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def _r(pid, **kw):
    return {"model_id": "m", "pose_set": "s", "pose_id": pid, "seed": "0", "host": "h", **kw}


def test_merge_union_of_columns(tmp_path):
    a, b, out = tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "o.csv"
    _w(a, H1, [_r("p0"), _r("p1")])
    _w(b, H1 + ["n_sim_instances"], [_r("p1"), _r("p2", n_sim_instances="2")])   # p1 duplicado (n vacío = igual)
    n, d = M.merge_eval_csvs([a, b], out)
    assert (n, d) == (3, 1)
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0].keys()) == H1 + ["n_sim_instances"]
    assert [r["n_sim_instances"] for r in rows] == ["", "", "2"]


def test_merge_conflict_still_fails(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _w(a, H1, [_r("p0")])
    _w(b, H1, [_r("p0", host="otro")])
    with pytest.raises(ValueError):
        M.merge_eval_csvs([a, b], tmp_path / "o.csv")


def test_eval_sharded_passes_n_and_rejects_flag():
    sh = os.path.join(REPO, "tools", "sim", "eval_sharded.sh")
    r = subprocess.run(["bash", sh, "--out-dir", "x", "--instances", "3", "--dry-run", "--models", "a=b"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.count("--n-sim-instances 3") == 3
    r = subprocess.run(["bash", sh, "--out-dir", "x", "--n-sim-instances", "2", "--dry-run"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "n-sim-instances" in r.stderr
