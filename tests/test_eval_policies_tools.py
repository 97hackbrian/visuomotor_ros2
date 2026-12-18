"""Pruebas sin ROS ni simulación de make_eval_poses.py y eval_policies_sim.py."""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "sim"))

import eval_policies_sim as E  # noqa: E402
import make_eval_poses as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

REPO = Path(__file__).resolve().parents[1]
FEAS = REPO / "experiments/rl_sim_v2/feasibility/2026-12-17"
COV = REPO / "experiments/rl_sim_v2/v7_coverage/coverage.json"
BASE = REPO / "visuomotor_core/outputs/train_500_dataV7_fixed"
REGIONS = REPO / "visuomotor_ros2/config/rl_spawn_regions.yaml"
HAVE_REAL = all(p.exists() for p in (FEAS / "world_to_link_base.json", FEAS / "edges.json", FEAS / "reach.csv", COV,
                                     BASE / "model.safetensors", REGIONS))

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


@pytest.fixture(autouse=True)
def _restore_cudnn_tf32():
    """``load_models`` apaga TF32 (FP32 estricto, como el nodo RL): se restaura para no cambiar las pruebas siguientes."""
    try:
        import torch
    except ImportError:
        yield
        return
    prev = torch.backends.cudnn.allow_tf32
    yield
    torch.backends.cudnn.allow_tf32 = prev


def synthetic_geo(with_flags=True):
    """Polígono 0.6 x 0.6, casco centrado de 0.3 x 0.3 y alcance/visibilidad en todo el plano."""
    poly = np.array([[0.0, 0.0], [0.6, 0.0], [0.6, 0.6], [0.0, 0.6]])
    hull = np.array([[0.15, 0.15], [0.45, 0.15], [0.45, 0.45], [0.15, 0.45]])
    gx, gy = np.meshgrid(np.arange(0, 0.601, 0.02), np.arange(0, 0.601, 0.02))
    t = M.FlagTable(gx.ravel(), gy.ravel(), np.zeros(gx.size), np.ones(gx.size, bool)) if with_flags else None
    mapping = {"theta_rad": 0.3, "tx": 0.5, "ty": -0.2}
    return M.Geometry(mapping, poly, hull, {"x": [0.1, 0.5], "y": [0.1, 0.5]}, t, t, 0.44)


def test_signed_distance_inside_outside():
    assert M.signed_distance_to_polygon((0.5, 0.5), SQUARE) == pytest.approx(-0.5)
    assert M.signed_distance_to_polygon((0.9, 0.5), SQUARE) == pytest.approx(-0.1)
    assert M.signed_distance_to_polygon((1.3, 0.5), SQUARE) == pytest.approx(0.3)
    assert M.signed_distance_to_polygon((2.0, 2.0), SQUARE) == pytest.approx(math.sqrt(2))


def test_tier_of_membership():
    assert M.tier_of(-0.02, True, 0.01) == "id"
    assert M.tier_of(-0.005, True, 0.01) is None
    assert M.tier_of(0.01, True, 0.01) == "ood_near"
    assert M.tier_of(0.5, True, 0.01) == "ood_near"       # sin umbral de distancia: manda la caja
    assert M.tier_of(0.01, False, 0.01) == "ood_far"
    box = {"x": [0.1, 0.5], "y": [0.1, 0.5]}
    assert M.in_box(0.1, 0.5, box) and not M.in_box(0.09, 0.3, box)


def test_world_linkbase_roundtrip():
    m = {"theta_rad": -0.0029, "tx": 0.6387, "ty": 0.8388}
    w = np.array([[-0.4, -0.825], [-0.7, -1.0]])
    assert np.allclose(M.lb_to_world(m, M.world_to_lb(m, w)), w, atol=1e-12)


def test_flag_table_lookup():
    t = M.FlagTable([0, 0, 1], [0, 0, 0], [0.0, math.pi / 2, 0.0], [True, False, True])
    assert t.lookup(0.001, 0, 0.1, 0.04) is True
    assert t.lookup(0.001, 0, math.pi / 2 + 0.1, 0.04) is False     # mismo xy: manda el yaw
    assert t.lookup(0.5, 0.5, 0.0, 0.04) is None                    # sin dato
    assert t.lookup(0.0, 0.0, math.pi + 0.05, 0.04) is True         # yaw módulo pi


def test_generate_poses_tiers_sep_seed():
    geo = synthetic_geo()
    kw = dict(n_test=6, n_val=3, seed=7, min_sep=0.03, min_x_lb=0.05, reach_radius=0.04, vis_radius=0.03)
    poses, cnt = M.generate_poses(geo, **kw)
    poses2, _ = M.generate_poses(geo, **kw)
    assert poses == poses2                                              # semilla reproducible
    assert poses != M.generate_poses(geo, **{**kw, "seed": 8})[0]
    assert len(poses) == 27
    for t in M.TIERS:
        for s, n in (("test", 6), ("val", 3)):
            assert sum(p["tier"] == t and p["split"] == s for p in poses) == n
    for p in poses:
        d = M.signed_distance_to_polygon((p["x_lb"], p["y_lb"]), geo.hull)
        assert d == pytest.approx(p["d_hull_m"])
        assert M.tier_of(d, M.in_box(p["x_lb"], p["y_lb"], geo.box), 0.01) == p["tier"]
        assert p["x_lb"] >= 0.05
        assert -math.pi <= p["yaw"] < math.pi and p["z_w"] == 0.44
        assert M.point_in_polygon((p["x_lb"], p["y_lb"]), geo.poly_lb)
        assert np.allclose(M.world_to_lb(geo.mapping, [p["x_w"], p["y_w"]]), [p["x_lb"], p["y_lb"]])
    xy = np.array([[p["x_lb"], p["y_lb"]] for p in poses])
    dd = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(xy))
    assert dd.min() >= 0.03
    assert len({p["pose_id"] for p in poses}) == len(poses)


def test_generate_poses_excludes_without_reach_data():
    geo = synthetic_geo()
    # alcance solo en la mitad x < 0.3: lo demás cuenta como sin dato y se excluye
    keep = geo.reach.xy[:, 0] < 0.3
    geo.reach = M.FlagTable(geo.reach.xy[keep, 0], geo.reach.xy[keep, 1], geo.reach.yaw[keep], geo.reach.flag[keep])
    poses, cnt = M.generate_poses(geo, 4, 2, 1, min_sep=0.02, min_x_lb=0.0, max_draws=50000)
    assert all(p["x_lb"] < 0.3 + 0.04 for p in poses)
    assert sum(c["no_reach_data"] for c in cnt.values()) > 0
    # una pose no alcanzable (bandera False) también se rechaza
    geo2 = synthetic_geo()
    geo2.reach.flag[:] = False
    with pytest.raises(RuntimeError):
        M.generate_poses(geo2, 2, 1, 1, min_x_lb=0.0, max_draws=2000)


def test_generate_poses_tier_counts_override():
    poses, _ = M.generate_poses(synthetic_geo(), 4, 2, 3, min_sep=0.02, min_x_lb=0.0, tier_counts={"ood_near": (3, 1)})
    assert sum(p["tier"] == "ood_near" for p in poses) == 4 and sum(p["tier"] == "id" for p in poses) == 6
    assert M.parse_tier_counts("ood_near=60/20") == {"ood_near": (60, 20)}


# --------------------------------------------------------------------------- evaluación
def test_candidates_then_validated(tmp_path):
    geo = synthetic_geo()
    cand, _ = M.generate_poses(geo, 4, 2, 5, min_sep=0.02, min_x_lb=0.0,
                               tier_counts={t: (7, 5) for t in M.TIERS})
    doc = {"targets": {t: [4, 2] for t in M.TIERS}, "poses": cand}
    # primer candidato de cada (nivel, split): inestable; segundo: invisible; el resto válido
    val, seen = {}, {}
    for p in cand:
        k = (p["tier"], p["split"])
        seen[k] = seen.get(k, 0) + 1
        val[p["pose_id"]] = (seen[k] != 1, seen[k] != 2)
    del val[cand[-1]["pose_id"]]                                          # uno sin validar
    poses, disc = M.select_validated(doc, val)
    assert len(poses) == 18
    assert disc["id/test"]["unstable"] == 1 and disc["id/test"]["not_visible"] == 1 and disc["id/test"]["kept"] == 4
    ids_test = [p["pose_id"] for p in cand if p["tier"] == "id" and p["split"] == "test"]
    assert [p["pose_id"] for p in poses if p["tier"] == "id" and p["split"] == "test"] == ids_test[2:6]   # primeros válidos
    bad = {k: (False, True) for k in val}
    with pytest.raises(RuntimeError):
        M.select_validated(doc, bad)
    f = tmp_path / "v.csv"
    f.write_text("pose_id,stable,visible\n" + "\n".join(f"{k},{s},{v}" for k, (s, v) in val.items()) + "\n")
    assert M.read_validation_csv(f)[cand[0]["pose_id"]] == (False, True)


def test_common_noise_seed_stable():
    s = E.common_noise_seed(0, "id_test_000", 5)
    assert s == E.common_noise_seed(0, "id_test_000", 5)
    assert 0 <= s < 2 ** 32      # crc32: no depende de PYTHONHASHSEED
    assert len({E.common_noise_seed(0, "id_test_000", 5), E.common_noise_seed(1, "id_test_000", 5),
                E.common_noise_seed(0, "id_test_001", 5), E.common_noise_seed(0, "id_test_000", 6)}) == 4


def test_common_noise_generator_same_and_different():
    import torch
    a = torch.randn(4, 16, 9, generator=E.make_generator("cpu", 0, "p", 3))
    b = torch.randn(4, 16, 9, generator=E.make_generator("cpu", 0, "p", 3))
    c = torch.randn(4, 16, 9, generator=E.make_generator("cpu", 0, "p", 4))
    d = torch.randn(4, 16, 9, generator=E.make_generator("cpu", 0, "q", 3))
    assert torch.equal(a, b) and not torch.equal(a, c) and not torch.equal(a, d)


def test_parse_models_and_ids():
    assert E.parse_models("base=/a,rl1=/b") == [("base", "/a"), ("rl1", "/b")]
    with pytest.raises(ValueError):
        E.parse_models("base=/a,base=/b")
    with pytest.raises(ValueError):
        E.parse_models("sin_ruta")
    assert E.effective_model_id("base", 1.8, 1.0) == "base_clip1.8"
    assert E.effective_model_id("base", 1.0, 1.0) == "base"
    assert E.effective_model_id("base", -1.0, 1.0) == "base"


def _row(model, pose, seed=0, **kw):
    r = {c: "" for c in E.COLUMNS}
    r.update(schema_version=1, model_id=model, pose_set="ps", pose_id=pose, seed=seed, outcome="success", success=1)
    r.update(kw)
    return r


def test_csv_resume(tmp_path):
    p = tmp_path / "eval_episodes.csv"
    assert E.load_done_keys(p) == set()
    E.append_row(p, _row("base", "id_test_000"))
    E.append_row(p, _row("rl1", "id_test_000"))
    done = E.load_done_keys(p)
    assert E.row_key("base", "ps", "id_test_000", 0) in done and len(done) == 2
    with open(p) as f:
        assert f.readline().strip().split(",") == E.COLUMNS
    doc = {"poses": [{"pose_id": f"id_test_{i:03d}", "tier": "id", "split": "test"} for i in range(3)]}
    poses = E.select_poses(doc, "test", [], 0, 1)
    work = E.pending_work(poses, ["base", "rl1"], "ps", 0, done)
    assert [(p["pose_id"], m) for p, m in work] == [("id_test_001", "base"), ("id_test_001", "rl1"),
                                                    ("id_test_002", "base"), ("id_test_002", "rl1")]
    assert [p["pose_id"] for p in E.select_poses(doc, "test", [], 1, 2)] == ["id_test_001"]
    assert E.select_poses(doc, "val", [], 0, 1) == []
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        E.load_done_keys(p)


def test_n_sim_instances_column_and_schema():
    assert E.SCHEMA_VERSION == 2 and E.COLUMNS[-1] == "n_sim_instances"


def test_old_header_resume_refused(tmp_path):
    """Un CSV de schema 1 (sin la columna) no se reanuda ni se migra: main sale con mensaje claro."""
    p = tmp_path / "old.csv"
    old = E.COLUMNS[:-1]
    p.write_text(",".join(old) + "\n" + ",".join("1" for _ in old) + "\n")
    before = p.read_text()
    with pytest.raises(ValueError, match="merge_eval_csv"):
        E.load_done_keys(p)
    assert p.read_text() == before


def test_n_sim_instances_required_except_dry_run(tmp_path):
    poses = tmp_path / "p.json"
    poses.write_text(json.dumps({"pose_set": "t", "poses": []}))
    with pytest.raises(SystemExit) as e:
        E.main(["--models", "b=/x", "--poses", str(poses), "--out-csv", str(tmp_path / "o.csv")])
    assert "--n-sim-instances" in str(e.value)
    with pytest.raises(SystemExit):
        E.main(["--models", "b=/x", "--poses", str(poses), "--n-sim-instances", "0"])
    a = E.build_parser().parse_args(["--models", "b=/x", "--poses", "p", "--dry-run"])
    assert a.n_sim_instances is None   # en dry-run main() lo fija en 1


def test_episode_tracker():
    t = E.EpisodeTracker(0.5, 0.079, sim_t0=10.0, tcp0=np.array([0.0, 0.0, 0.0]))
    q_down = [1.0, 0.0, 0.0, 0.0]   # giro de 180° en x: el eje z de la brida mira hacia abajo
    s0 = np.array([0, 0, 0.3] + q_down + [0.0])
    t.update({"dist_tcp_obj": 0.2, "delta_z_obj": 0.0, "done_flag": 0.6}, s0, 10.1)       # done falso
    s1 = np.array([0.1, 0, 0.3] + q_down + [0.0])
    t.update({"dist_tcp_obj": 0.1, "delta_z_obj": 0.09, "is_clamped": True, "done_flag": 0.1}, s1, 10.2)
    t.update({"dist_tcp_obj": 0.05, "delta_z_obj": 0.1, "done_flag": 0.9, "task_success": True,
              "outcome": "success"}, s1, 10.3)
    f = t.row_fields(10.3)
    assert f["success"] == 1 and f["grasped"] == 1 and f["lifted"] == 1
    assert f["done_first_step"] == 1 and f["done_at_success"] == 1 and f["false_done_count"] == 1
    assert f["min_dist_tcp_obj_m"] == 0.05 and f["env_steps"] == 3
    assert f["time_to_success_s"] == pytest.approx(0.3) and f["sim_time_s"] == pytest.approx(0.3)
    # TCP = brida + 0.079 hacia abajo: primer tramo desde (0,0,0) a (0,0,0.3-0.079)
    assert f["path_length_m"] == pytest.approx(0.221 + 0.1, abs=1e-3)
    t2 = E.EpisodeTracker(0.5, 0.079, 0.0)
    t2.update({"dist_tcp_obj": 0.3, "done_flag": 0.0}, None, 0.1)
    f2 = t2.row_fields(1.0)
    assert f2["success"] == 0 and f2["time_to_success_s"] == "" and f2["done_first_step"] == -1


# --------------------------------------------------------------------------- con archivos reales
@pytest.mark.skipif(not HAVE_REAL, reason="faltan archivos de factibilidad / modelo base")
def test_real_generation_and_json(tmp_path):
    geo, src = M.load_geometry(FEAS, COV, BASE, REGIONS)
    assert geo.box["x"][0] == pytest.approx(0.1705, abs=1e-3) and geo.box["y"][1] == pytest.approx(0.2956, abs=1e-3)
    nm = M.default_near_max(geo.poly_lb, geo.hull, geo.box)
    assert 0.02 < nm < 0.05
    out = tmp_path / "poses"
    rc = M.main(["--out-dir", str(out), "--pose-set", "t", "--n-test", "10", "--n-val", "4"])
    assert rc == 0
    doc = json.loads((out / "eval_poses.json").read_text())
    assert all(p["x_lb"] >= 0.13 for p in doc["poses"])
    assert len(doc["poses"]) == 42 and doc["pose_set"] == "t" and len(doc["sources"]["edges"]["sha256"]) == 64
    assert not (out / "exclude_points_for_training.json").exists()      # por defecto no se excluye
    assert doc["training_exclusion"]["exclusion_radius_m"] == 0.0
    out2 = tmp_path / "poses2"
    M.main(["--out-dir", str(out2), "--pose-set", "t", "--n-test", "10", "--n-val", "4", "--exclusion-radius-m", "0.02"])
    ex = json.loads((out2 / "exclude_points_for_training.json").read_text())
    assert len(ex) == 42 and set(ex[0]) == {"x", "y"}
    assert M.build_parser().parse_args(["--out-dir", "x", "--pose-set", "y", "--candidates-factor"]).candidates_factor == 1.45
    assert (out / "eval_poses.png").exists() and (out / "eval_poses.pdf").exists()


@pytest.mark.skipif(not (BASE / "model.safetensors").exists(), reason="falta el modelo base")
@pytest.mark.parametrize("clip", [1.0, 1.8])
def test_real_model_act_synthetic(clip):
    torch = pytest.importorskip("torch")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ms = E.load_models([("base", str(BASE))], clip, 10, 3, dev)
    m = ms[0]
    assert m.clip_effective == pytest.approx(clip) and len(m.sha256) == 64
    assert m.model_id == ("base" if clip == 1.0 else "base_clip1.8")
    obs = E.synthetic_obs()
    a1 = E.act_macro(m, obs, 0, "p", 0)
    a2 = E.act_macro(m, obs, 0, "p", 0)
    a3 = E.act_macro(m, obs, 0, "p", 1)
    assert a1.shape == (3, 9) and np.isfinite(a1).all()
    assert np.array_equal(a1, a2) and not np.array_equal(a1, a3)
    lo, hi = M.action_box_from_safetensors(BASE / "model.safetensors")["x"]
    assert a1[:, 0].min() >= lo - 1e-4 and a1[:, 0].max() <= hi + 1e-4 or clip > 1.0


@pytest.mark.skipif(not (BASE / "model.safetensors").exists(), reason="falta el modelo base")
def test_shadow_clip_matches_and_restores():
    torch = pytest.importorskip("torch")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = E.load_models([("base", str(BASE))], 1.0, 10, 3, dev)[0]
    obs = E.synthetic_obs()
    a1, sh0 = E.act_macro_shadow(m, obs, 0, "p", 0, 1.0)
    assert sh0["max_abs_diff_xyz_m"] == 0.0 and sh0["max_abs_diff_norm"] == 0.0      # mismo recorte = idéntico
    a2, sh = E.act_macro_shadow(m, obs, 0, "p", 0, 1.8)
    assert np.array_equal(a1, a2) and sh["max_abs_diff_xyz_m"] >= 0.0 and np.isfinite(sh["max_abs_diff_norm"])
    assert float(m.adapter.actor.noise_scheduler.config.clip_sample_range) == 1.0    # se restaura
    assert np.array_equal(a1, E.act_macro(m, obs, 0, "p", 0))
    assert E.act_macro_shadow(m, obs, 0, "p", 0)[1] is None
    assert E.shadow_csv_path(Path("/x/eval_episodes.csv")).name == "eval_episodes_shadow_clip.csv"


def test_model_id_per_dim_suffix():
    f = E.effective_model_id
    assert f("base", -1, 1.0, [1.8, 1.8] + [1.0] * 7) == "base_clipxy1.8"
    assert f("base", -1, 1.0, [1.8, 1.5] + [1.0] * 7) == "base_clipd1.8-1.5-1-1-1-1-1-1-1"
    assert f("base", -1, 1.0, [1.8, 1.8, 1.8] + [1.0] * 6) == "base_clipd1.8-1.8-1.8-1-1-1-1-1-1"
    assert f("base", -1, 1.0, [1.0] * 9) == "base"
    assert E.parse_float_list("1.8, 1.8,1") == [1.8, 1.8, 1.0] and E.parse_float_list("") == []


def test_per_dim_options_exclusive():
    with pytest.raises(SystemExit):
        E.main(["--models", "b=/x", "--poses", "p.json", "--clip-sample-range", "1.8",
                "--clip-sample-range-per-dim", "1.8,1.8,1,1,1,1,1,1,1"])
    with pytest.raises(SystemExit):
        E.main(["--models", "b=/x", "--poses", "p.json", "--shadow-clip-range", "1.8",
                "--shadow-clip-range-per-dim", "1.8,1.8,1,1,1,1,1,1,1"])


def _has_per_dim():
    import dataclasses
    from visuomotor_core.models.dppo_adapter import DPPOConfig
    return "clip_sample_range_per_dim" in {f.name for f in dataclasses.fields(DPPOConfig)}


@pytest.mark.skipif(not (BASE / "model.safetensors").exists(), reason="falta el modelo base")
def test_real_model_per_dim_and_shadow():
    torch = pytest.importorskip("torch")
    if not _has_per_dim():
        pytest.skip("DPPOConfig aún no tiene clip_sample_range_per_dim")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pd = [1.8, 1.8] + [1.0] * 7
    m = E.load_models([("base", str(BASE))], -1.0, 10, 3, dev, pd)[0]
    assert m.model_id == "base_clipxy1.8"
    obs = E.synthetic_obs()
    a1, sh = E.act_macro_shadow(m, obs, 0, "p", 0, None, [1.0] * 9)
    assert a1.shape == (3, 9) and np.isfinite(sh["max_abs_diff_norm"])
    _, sh0 = E.act_macro_shadow(m, obs, 0, "p", 0, None, pd)
    assert sh0["max_abs_diff_xyz_m"] == 0.0


@pytest.mark.skipif(not (BASE / "model.safetensors").exists(), reason="falta el modelo base")
def test_stochastic_sampling_differs_and_repeatable():
    torch = pytest.importorskip("torch")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    samp = {"eta": 0.5, "min_sampling_std": 0.04, "min_logprob_std": 0.04, "explore_dims": [0, 1, 2, 7]}
    det = E.load_models([("base", str(BASE))], -1.0, 10, 3, dev)[0]
    sto = E.load_models([("base", str(BASE))], -1.0, 10, 3, dev, None, samp)[0]
    assert sto.model_id == "base_stoch_eta0.5_std0.04"
    obs = E.synthetic_obs()
    d = E.act_macro(det, obs, 0, "p", 0)
    s1 = E.act_macro(sto, obs, 0, "p", 0)
    s2 = E.act_macro(sto, obs, 0, "p", 0)
    s3 = E.act_macro(sto, obs, 0, "p", 1)
    assert np.array_equal(s1, s2) and not np.array_equal(s1, d) and not np.array_equal(s1, s3)
    ns = E.build_parser().parse_args(["--models", "b=x", "--poses", "p", "--sampling", "stochastic"])
    sm = E.sampling_from_args(ns)
    assert sm["eta"] == 0.5 and sm["min_sampling_std"] == 0.04 and sm["explore_dims"] == [0, 1, 2, 7]
    assert E.sampling_from_args(E.build_parser().parse_args(["--models", "b=x", "--poses", "p"])) is None


def test_visibility_status_final_validated_overrides_candidate_flag():
    disc = {"id/test": {"not_visible": 0, "unstable": 1}, "ood_far/test": {"not_visible": 2, "unstable": 20}}
    doc = {"stage": "final", "visibility_unknown": True, "validation": {"discards": disc}}
    assert E.visibility_status(doc) == ("validated_in_sim", 2)


def test_visibility_status_unknown_and_prefiltered():
    assert E.visibility_status({"stage": "candidates", "visibility_unknown": True}) == ("unknown", None)
    assert E.visibility_status({"stage": "final", "visibility_unknown": True}) == ("unknown", None)
    assert E.visibility_status({"stage": "final", "visibility_unknown": False}) == ("prefiltered", None)


def test_visibility_status_real_pose_set():
    p = ROOT / "experiments/rl_sim_v2/eval_poses/v1/eval_poses.json"
    if not p.exists():
        pytest.skip("conjunto de poses no disponible")
    state, n = E.visibility_status(json.loads(p.read_text()))
    assert state == "validated_in_sim" and n == 0
