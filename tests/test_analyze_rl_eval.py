"""Pruebas de tools/sim/analyze_rl_eval.py con CSV sintéticos (sin simulación)."""
import csv
import json
import math
import os
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "tools", "sim"))
import analyze_rl_eval as ar  # noqa: E402

COLS = ["schema_version", "model_id", "model_path", "model_sha256", "pose_set", "pose_id",
        "tier", "split", "spawn_x", "spawn_y", "spawn_z", "spawn_yaw", "obj_init_x_lb",
        "obj_init_y_lb", "obj_init_z_lb", "ood_dist_m", "seed", "outcome", "success",
        "env_steps", "sim_time_s", "time_to_success_s", "grasped", "lifted",
        "min_dist_tcp_obj_m", "max_lift_m", "done_first_step", "done_at_success",
        "false_done_count", "path_length_m", "wall_s", "timestamp_utc", "host",
        "git_commit", "instance_id", "n_sim_instances"]
LIMIT = 60.0
TIER_OOD = {"id": -0.02, "ood_near": 0.05, "ood_far": 0.15}


def make_rows(model, p_by_tier, n_per_tier=200, time_scale=1.0, seed=0,
              pose_seed=0, split="test", pose_set="synthetic_set", host="hostA", n_sim=2):
    """Filas sintéticas. Los éxitos de una pose son monótonos en una latente u
    compartida entre modelos (pareado realista): éxito si u < p."""
    rng_pose = np.random.default_rng(pose_seed)   # latentes compartidas
    rng = np.random.default_rng(seed)
    rows = []
    for tier, p in p_by_tier.items():
        for i in range(n_per_tier):
            u = rng_pose.random()
            base_t = 10 + 20 * rng_pose.random()
            ok = u < p
            r = dict.fromkeys(COLS, "")
            r.update(schema_version=2, host=host, n_sim_instances=n_sim, model_id=model, pose_set=pose_set,
                     pose_id=f"{tier}_{i}", tier=tier, split=split, seed=7,
                     ood_dist_m=TIER_OOD[tier] + 0.02 * rng.standard_normal(),
                     outcome="success" if ok else "time_limit", success=int(ok),
                     sim_time_s=base_t * time_scale if ok else LIMIT,
                     time_to_success_s=base_t * time_scale if ok else "",
                     grasped=int(ok), lifted=int(ok), min_dist_tcp_obj_m=0.01 + 0.01 * rng.random(),
                     done_at_success=int(ok and rng.random() < 0.9),
                     false_done_count=int(rng.integers(0, 3)),
                     path_length_m=0.5 + rng.random())
            rows.append(r)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


def test_wilson_reference_values():
    p, lo, hi = ar.wilson(8, 10)
    assert p == 0.8
    assert lo == pytest.approx(0.490, abs=1e-3)
    assert hi == pytest.approx(0.943, abs=1e-3)
    _, lo0, hi0 = ar.wilson(0, 10)
    assert lo0 == 0.0 and hi0 == pytest.approx(0.2775, abs=1e-3)
    assert math.isnan(ar.wilson(0, 0)[0])


def test_mcnemar_exact_hand_computed():
    # b=1, c=6 -> p = 2 * P(X<=1 | n=7, 0.5) = 2 * 8/128 = 0.125
    assert ar.mcnemar_exact(1, 6) == pytest.approx(0.125)
    assert ar.mcnemar_exact(0, 0) == 1.0
    assert ar.mcnemar_exact(5, 5) == 1.0
    # b=0, c=8 -> 2 * (1/256) = 0.0078125
    assert ar.mcnemar_exact(0, 8) == pytest.approx(2 / 256)


def test_newcombe_symmetry_and_no_discordant():
    d, lo, hi = ar.newcombe_paired(10, 0, 0, 10)
    assert d == 0 and lo < 0 < hi
    d, lo, hi = ar.newcombe_paired(5, 6, 1, 8)
    assert d == pytest.approx(5 / 20) and lo < d < hi
    d2, lo2, hi2 = ar.newcombe_paired(5, 1, 6, 8)
    assert (d2, lo2, hi2) == pytest.approx((-d, -hi, -lo))


def test_holm():
    adj = ar.holm([0.01, 0.04, 0.03, 0.005])
    # ordenados: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> monótono .06
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert ar.holm([None, 0.2]) == [None, pytest.approx(0.2)]


# Freireich 6-MP (Kleinbaum): tiempos con * = censura
SIX_MP_T = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35]
SIX_MP_E = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
PLACEBO = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]


def test_kaplan_meier_textbook():
    km = ar.kaplan_meier(SIX_MP_T, SIX_MP_E)
    s = dict(zip(km["times"].tolist(), km["surv"].tolist()))
    assert s[6] == pytest.approx(0.857, abs=1e-3)
    assert s[7] == pytest.approx(0.807, abs=1e-3)
    assert s[10] == pytest.approx(0.753, abs=1e-3)
    assert s[13] == pytest.approx(0.690, abs=1e-3)
    assert s[16] == pytest.approx(0.628, abs=1e-3)
    assert s[22] == pytest.approx(0.538, abs=1e-3)
    assert s[23] == pytest.approx(0.448, abs=1e-3)
    assert ar.km_median(km)[0] == 23.0
    # placebo: mediana 8
    kp = ar.kaplan_meier(PLACEBO, [1] * len(PLACEBO))
    assert ar.km_median(kp)[0] == 8.0


def test_logrank_textbook():
    chi, p = ar.logrank(SIX_MP_T, SIX_MP_E, PLACEBO, [1] * len(PLACEBO))
    assert chi == pytest.approx(16.79, abs=0.05)   # Kleinbaum, 6-MP vs placebo
    assert p < 1e-3
    chi0, p0 = ar.logrank(PLACEBO, [1] * 21, PLACEBO, [1] * 21)
    assert chi0 == pytest.approx(0.0) and p0 == pytest.approx(1.0)


def test_hodges_lehmann_and_wilcoxon():
    d = [-1.0, -2.0, -1.5, -0.5, -3.0, -2.5, -1.2, -0.8, -2.2, -1.9]
    hl, lo, hi = ar.hodges_lehmann(d)
    assert lo <= hl <= hi < 0
    assert ar.wilcoxon_p(d) < 0.01
    assert ar.wilcoxon_p([0.0, 0.0]) == 1.0
    # cobertura nominal: sobre datos simétricos en 0 el IC contiene 0 casi siempre
    rng = np.random.default_rng(1)
    hits = sum(ar.hodges_lehmann(rng.standard_normal(15))[1] <= 0 <=
               ar.hodges_lehmann(rng.standard_normal(15))[2] for _ in range(1)) + 0
    assert hits in (0, 1)
    cover = 0
    for _ in range(300):
        x = rng.standard_normal(15)
        _, a, b = ar.hodges_lehmann(x)
        cover += a <= 0 <= b
    assert cover / 300 > 0.92


def test_logistic_recovers_slope_and_declines_small_data():
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 3, 800)
    y = (rng.random(800) < 1 / (1 + np.exp(-(1.0 - 1.5 * x)))).astype(int)
    f = ar.logistic_fit(x, y)
    assert f["coef"] == pytest.approx(-1.5, abs=0.3)
    assert f["ci_lo"] < -1.5 < f["ci_hi"]
    assert ar.logistic_fit(x[:10], y[:10]) is None


def run_main(tmp_path, csvs, extra=()):
    out = tmp_path / "out"
    rc = ar.main(["--csv", *map(str, csvs), "--out-dir", str(out), *extra])
    assert rc == 0
    return out, json.load(open(out / "summary.json"))


def test_known_effect_and_outputs(tmp_path):
    base = make_rows("base", {"id": 0.80, "ood_near": 0.60, "ood_far": 0.30}, seed=1)
    rl = make_rows("rl", {"id": 0.80, "ood_near": 0.70, "ood_far": 0.45}, seed=2,
                   time_scale=0.9)
    p = tmp_path / "e.csv"
    write_csv(p, base + rl)
    out, s = run_main(tmp_path, [p])
    far = s["paired"]["rl"]["ood_far"]
    assert far["delta"] == pytest.approx(0.15, abs=0.04)
    assert far["delta_lo"] > 0 and far["p_holm"] < 0.05
    assert "diferencia en la tasa" in far["verdict"]
    idd = s["paired"]["rl"]["id"]
    assert idd["delta"] == 0 and idd["verdict"].startswith("sin evidencia de diferencia")
    # tiempos 10 % menores: Hodges-Lehmann negativo
    t = s["time"]["rl"]["id"]
    assert t["hl_lo"] < t["hl_diff_s"] < t["hl_hi"] < 0
    assert t["hl_diff_s"] == pytest.approx(-0.1 * 20, abs=1.0)
    for f in ("summary.md", "table_success.tex", "table_time.tex"):
        assert (out / f).exists()
    tex = (out / "table_success.tex").read_text()
    assert "booktabs" not in tex and "\\toprule" in tex and "\\bottomrule" in tex
    for ext in ("png", "pdf"):
        for n in ("fig_success_by_tier", "fig_km_time_to_success",
                  "fig_success_vs_ood_dist", "fig_outcomes"):
            assert (out / f"{n}.{ext}").stat().st_size > 1000
    assert "synthetic_set" in (out / "summary.md").read_text()


def test_null_effect_says_no_evidence(tmp_path):
    base = make_rows("base", {"id": 0.7, "ood_near": 0.5, "ood_far": 0.3}, seed=1)
    same = make_rows("same", {"id": 0.7, "ood_near": 0.5, "ood_far": 0.3}, seed=2)
    p = tmp_path / "e.csv"
    write_csv(p, base + same)
    out, s = run_main(tmp_path, [p])
    md = (out / "summary.md").read_text()
    sec = md.split("## 2.")[1].split("## 3.")[0]
    assert "sin evidencia de diferencia" in sec
    assert "diferencia en la tasa de éxito" not in sec
    assert all(v["verdict"].startswith("sin evidencia") for v in s["paired"]["same"].values())


def test_sim_timeout_excluded_and_pairs_dropped(tmp_path):
    base = make_rows("base", {"id": 0.7}, n_per_tier=50, seed=1)
    rl = make_rows("rl", {"id": 0.7}, n_per_tier=50, seed=2)
    for r in rl[:5]:
        r["outcome"], r["success"], r["time_to_success_s"] = "sim_timeout", 0, ""
    p = tmp_path / "e.csv"
    write_csv(p, base + rl)
    _, s = run_main(tmp_path, [p])
    assert s["meta"]["sim_timeout_by_model"] == {"base": 0, "rl": 5}
    assert s["per_model"]["rl"]["id"]["success"]["n"] == 45
    assert s["per_model"]["base"]["id"]["success"]["n"] == 50
    pr = s["paired"]["rl"]["id"]
    assert pr["n_pairs"] == 45 and pr["poses_dropped_sim_timeout"] == 5


def test_duplicates_keep_last(tmp_path):
    base = make_rows("base", {"id": 0.5}, n_per_tier=10, seed=1)
    dup = [dict(base[0])]
    dup[0]["outcome"], dup[0]["success"] = ("success", 1) if base[0]["success"] == 0 else ("time_limit", 0)
    dup[0]["time_to_success_s"] = 5.0 if dup[0]["success"] else ""
    rl = make_rows("rl", {"id": 0.5}, n_per_tier=10, seed=2)
    rows, n = ar.dedupe(base + dup + rl)
    assert n == 1 and len(rows) == 20
    kept = [r for r in rows if r["model_id"] == "base" and r["pose_id"] == base[0]["pose_id"]][0]
    assert kept["success"] == dup[0]["success"]
    p = tmp_path / "e.csv"
    write_csv(p, base + dup + rl)
    _, s = run_main(tmp_path, [p])
    assert s["meta"]["duplicates_removed"] == 1


def test_split_filter_and_models_order(tmp_path):
    base = make_rows("base", {"id": 0.7}, n_per_tier=20, seed=1)
    a = make_rows("a", {"id": 0.7}, n_per_tier=20, seed=2)
    b = make_rows("b", {"id": 0.7}, n_per_tier=20, seed=3)
    val = make_rows("base", {"id": 0.7}, n_per_tier=20, seed=4, split="val")
    for r in val:
        r["pose_id"] = "v_" + r["pose_id"]
    p1, p2 = tmp_path / "1.csv", tmp_path / "2.csv"
    write_csv(p1, base + val + a)
    write_csv(p2, b)
    _, s = run_main(tmp_path, [p1, p2], ["--models", "b,a"])
    assert s["meta"]["models"] == ["base", "b", "a"]
    assert s["per_model"]["base"]["global"]["success"]["n"] == 20


# ---- condiciones (host, n_sim_instances) y --train-run
def _two_models(tmp_path, n_a=2, n_b=2, host_b="hostA", blank_b=False):
    ra = make_rows("base", {"id": 0.5}, 30, n_sim=n_a)
    rb = make_rows("rl", {"id": 0.6}, 30, host=host_b, n_sim=n_b)
    if blank_b:
        for r in rb:
            r["n_sim_instances"] = ""
            r["schema_version"] = 1
    p = tmp_path / "e.csv"
    write_csv(p, ra + rb)
    return p


def test_same_condition_ok_and_reported(tmp_path):
    _, s = run_main(tmp_path, [_two_models(tmp_path)])
    assert s["meta"]["condition_warnings"] == []
    assert s["meta"]["conditions_by_model"]["rl"] == [{"host": "hostA", "n_sim_instances": 2}]


@pytest.mark.parametrize("kw", [{"n_b": 4}, {"host_b": "hostB"}, {"blank_b": True}])
def test_mixed_conditions_error_and_allow(tmp_path, kw):
    p = _two_models(tmp_path, **kw)
    with pytest.raises(SystemExit) as e:
        ar.main(["--csv", str(p), "--out-dir", str(tmp_path / "o1")])
    assert "condici" in str(e.value)
    out, s = run_main(tmp_path, [p], ["--allow-mixed-conditions"])
    assert s["meta"]["condition_warnings"]
    assert "ADVERTENCIA" in (out / "summary.md").read_text()


def _run_cfg(tmp_path, n, key="n_sim_instances", host="hostA"):
    d = tmp_path / f"run{n}{key}{host}"
    d.mkdir()
    cfg = {key: n} if key == "n_sim_instances" else {"params": {"n_envs": n}}
    cfg["host"] = host
    (d / "run_config.json").write_text(json.dumps(cfg))
    return d


def test_train_run_check(tmp_path):
    p = _two_models(tmp_path)
    ok = _run_cfg(tmp_path, 2)
    _, s = run_main(tmp_path, [p], ["--train-run", f"rl={ok}"])
    assert s["meta"]["train_runs_used"][0]["n_envs_train"] == 2
    bad = _run_cfg(tmp_path, 3)
    with pytest.raises(SystemExit):
        ar.main(["--csv", str(p), "--out-dir", str(tmp_path / "o2"), "--train-run", f"rl={bad}"])
    _, s = run_main(tmp_path, [p], ["--train-run", f"rl={bad}", "--allow-mixed-conditions"])
    assert s["meta"]["condition_warnings"]
    # run_config antiguo sin n_sim_instances: cae en params.n_envs
    old = _run_cfg(tmp_path, 2, key="params")
    run_main(tmp_path, [p], ["--train-run", f"rl={old}"])
    # entrenado en otra máquina: mismo N pero otro host -> error
    other = _run_cfg(tmp_path, 2, host="hostZ")
    with pytest.raises(SystemExit):
        ar.main(["--csv", str(p), "--out-dir", str(tmp_path / "o3"), "--train-run", f"rl={other}"])
