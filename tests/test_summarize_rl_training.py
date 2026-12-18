"""Pruebas sin ROS de tools/sim/summarize_rl_training.py."""

import csv
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "sim"))

import analyze_rl_eval as A  # noqa: E402
import summarize_rl_training as S  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "visuomotor_core/outputs/smoke2_dppo_v2_20261217"

# casco x 0.2-0.3, y -0.1-0.1; caja x 0.15-0.35, y -0.2-0.2; margen 0.01
POSES = {
    "hull_xy_link_base": [[0.2, -0.1], [0.3, -0.1], [0.3, 0.1], [0.2, 0.1]],
    "action_box_base_link_base": {"x": [0.15, 0.35], "y": [-0.2, 0.2]},
    "params": {"id_margin_m": 0.01},
}
# (x, y, nivel esperado)
PTS = {
    "id": (0.25, 0.0),          # d = -0.05
    "margin": (0.305, 0.0),     # d = +0.005 -> 0 >= d? no: fuera; ver abajo
    "ood_near": (0.32, 0.0),    # fuera del casco, dentro de la caja
    "ood_far": (0.45, 0.0),     # fuera de la caja
}
# punto en la franja 0 >= d > -margen: dentro del casco a 5 mm del borde
PTS["margin"] = (0.295, 0.0)


def _write(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (tmp_path / "poses.json").write_text(json.dumps(POSES))
    (d / "run_config.json").write_text(json.dumps({
        "params": {"n_iterations": 12, "n_steps_per_iteration": 100, "n_action_steps": 8,
                   "n_critic_warmup_itr": 5, "target_kl": 0.05, "control_period_s": 0.05,
                   "max_episode_steps": 2400},
        "n_sim_instances": 2, "resumes": [{"from_iteration": 7}], "host": "h", "gpu": "g", "git_commit": "abc"}))
    h = ["iteration", "timestamp_utc", "wall_rollout_s", "wall_update_s", "env_steps_total", "macro_steps_total",
         "approx_kl_mean", "approx_kl_max", "clipfrac_mean", "n_minibatches_applied", "n_minibatches_planned",
         "kl_early_stop", "explained_variance", "is_warmup", "gpu_mem_peak_mb"]
    rows = []
    for i in range(1, 13):
        rows.append([i, f"2026-12-18T{i:02d}:00:00Z", 100, 10, 1000 * i, 100 * i,
                     0.01 * i, 0.02 * i, 0.1, 8, 8, int(i == 12), 0.1 * i, str(i <= 5), 300 + i])
    rows.append([4, "2026-12-18T04:30:00Z", 100, 10, 4000, 400, 0.01, 0.02, 0.1, 8, 8, 0, 0.4, "True", 304])
    _write(d / "rl_iterations.csv", h, rows)
    # archivos que deben ignorarse
    _write(d / "rl_iterations.pre_resume_x.csv", h, [[99] + [""] * (len(h) - 1)])
    _write(d / "rl_episodes.pre_repair_x.csv", ["episode_id"], [[999]])
    he = ["episode_id", "iteration_start", "iteration_end", "timestamp_utc", "spawn_region", "obj_init_x",
          "obj_init_y", "outcome", "success", "spawn_rejections"]
    tiers = ["id", "ood_near", "ood_far", "margin"]
    erows = []
    for n in range(40):
        t = tiers[n % 4]
        x, y = PTS[t]
        erows.append([n + 1, 1, 1 + n // 4, f"2026-12-18T00:{n:02d}:00Z", "ring", x, y,
                      "success" if n % 3 == 0 else "time_limit", int(n % 3 == 0), n % 2])
    erows.append(list(erows[0]))  # episodio duplicado
    _write(d / "rl_episodes.csv", he, erows)
    return d, tmp_path / "poses.json"


def _hash_tree(d):
    return {str(p): p.stat().st_mtime_ns for p in d.rglob("*")}


def test_tiers_and_summary(run, tmp_path):
    d, poses = run
    before = _hash_tree(d)
    out = tmp_path / "out"
    assert S.main(["--run-dir", str(d), "--poses", str(poses), "--out-dir", str(out)]) == 0
    assert _hash_tree(d) == before  # no se escribió nada en run_dir
    j = json.load(open(out / "training_summary.json"))
    e = j["episodes"]
    assert e["total"] == 40  # dedup
    assert {t: b["n"] for t, b in e["by_tier"].items()} == {"id": 10, "ood_near": 10, "ood_far": 10, "margin": 10}
    assert j["warmup_iterations"] == 5
    assert j["iterations_completed"] == 12
    assert j["n_resumes"] == 1 and j["n_sim_instances"] == 2
    p, lo, hi = A.wilson(e["successes"], e["total"])
    assert (e["rate"], e["lo"], e["hi"]) == pytest.approx((p, lo, hi))
    assert j["sim_time_total_s"] == pytest.approx(12000 * 0.05)
    tex = (out / "training_numbers.tex").read_text()
    for m in ("TrainIters", "TrainSuccessPct", "TrainIdN", "TrainOodNearPct", "TrainMarginN", "TrainKLMedian"):
        assert "\\newcommand{\\" + m + "}" in tex
    assert "{,}" in tex
    assert (out / "training_curves_report.png").exists()
    assert (out / "training_curves_report.pdf").exists()


def test_tier_assignment(run):
    d, poses = run
    eps = S.load_episodes(d)
    S.assign_tiers(eps, json.load(open(poses)))
    for e in eps:
        want = ["id", "ood_near", "ood_far", "margin"][(e["episode_id"] - 1) % 4]
        assert e["tier"] == want


@pytest.mark.skipif(not SMOKE.exists(), reason="sin corrida de humo")
def test_smoke_real(tmp_path):
    poses = REPO / "experiments/rl_sim_v2/eval_poses/v1/eval_poses.json"
    if not poses.exists():
        pytest.skip("sin eval_poses.json")
    assert S.main(["--run-dir", str(SMOKE), "--poses", str(poses), "--out-dir", str(tmp_path)]) == 0
    for f in ("training_summary.json", "training_numbers.tex", "training_curves_report.png",
              "training_curves_report.pdf"):
        assert (tmp_path / f).exists()
