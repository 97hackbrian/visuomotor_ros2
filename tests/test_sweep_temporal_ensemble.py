"""Pruebas de tools/xarm5/sweep_temporal_ensemble.py (matemática pura; sin GPU, sin checkpoint, sin ROS)."""

import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "xarm5"))

import sweep_temporal_ensemble as st  # noqa: E402


def test_weights_uniform_for_k0_and_decay():
    w = st.ensemble_weights(0.0, [0, 3, 6])
    assert np.allclose(w, 1 / 3)
    w = st.ensemble_weights(0.5, [0, 2])
    assert np.isclose(w.sum(), 1.0) and w[0] > w[1]
    assert np.isclose(w[1] / w[0], np.exp(-1.0))


def test_chunks_with_age_ge_length_excluded():
    calls = [0, 3, 6, 9, 12, 15]
    idx = st.active_chunks_at(calls, 15, 15)
    assert 0 not in idx and idx == [1, 2, 3, 4, 5]  # el trozo de t=0 tiene edad 15 = L: fuera


def test_ensemble_position_matches_manual_average():
    L = 15
    chunks = [np.full((L, 3), float(i)) for i in range(4)]
    calls = [0, 3, 6, 9]
    # k = 0 en t = 10: activos 0..3 con peso uniforme -> media de 0,1,2,3
    p = st.ensemble_position(calls, chunks, 11, 0.0, L)
    assert np.allclose(p[10], 1.5)
    # ensamble apagado: trozo más nuevo
    p = st.ensemble_position(calls, chunks, 11, None, L)
    assert np.allclose(p[10], 3.0) and np.allclose(p[2], 0.0) and np.allclose(p[3], 1.0)


def test_step_response_k0_n3_L15():
    wait, fr = st.step_fractions(3, 0.0, 15, phase=0, n_after=13)
    assert wait == 0
    assert np.allclose([fr[0], fr[3], fr[6], fr[9], fr[12]], [0.2, 0.4, 0.6, 0.8, 1.0])
    assert np.allclose(fr[0:3], 0.2) and np.allclose(fr[3:6], 0.4)
    r = st.step_response(3, 0.0, 15, 20.0)
    assert r["t50_steps"] == 6 and r["t90_steps"] == 12
    assert np.isclose(r["t90_s"], 0.6)
    # desde el cambio: promedio de esperas 0,2,1 pasos = 1
    assert np.isclose(r["t90_from_change_steps"], 13.0)


def test_step_response_off_is_immediate():
    r = st.step_response(3, None, 15, 20.0)
    assert r["t50_steps"] == 0 and r["t90_steps"] == 0


def test_step_response_larger_k_is_faster():
    slow = st.step_response(3, 0.0, 15, 20.0)["t90_steps"]
    fast = st.step_response(3, 0.5, 15, 20.0)["t90_steps"]
    assert fast < slow


def _original_one_euro():
    """Compila la clase OneEuroFilter del nodo real sin importar rclpy."""
    src = (ROOT / "visuomotor_bringup/scripts/pose_smoother.py").read_text()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "OneEuroFilter")
    ns = {"np": np}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "pose_smoother", "exec"), ns)
    return ns["OneEuroFilter"]


def test_one_euro_matches_original_class():
    Orig = _original_one_euro()
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=(200, 3)) * 0.01, axis=0)
    a, b = Orig(1.5, 0.007, 1.0), st.OneEuro(1.5, 0.007, 1.0)
    for i, p in enumerate(x):
        assert np.allclose(a.filter(p, i * 0.05), b.filter(p, i * 0.05), atol=1e-12, rtol=0)


def test_one_euro_hand_value():
    f = st.OneEuro(1.0, 0.0, 1.0)
    assert np.allclose(f.filter(np.zeros(3), 0.0), 0.0)
    dt = 0.05
    alpha = 1.0 / (1.0 + (1.0 / (2 * np.pi)) / dt)  # cutoff 1 Hz (beta 0)
    assert np.allclose(f.filter(np.ones(3), dt), alpha)


def test_smooth_positions_uses_params():
    sp = {"min_cutoff": 1.5, "beta": 0.007, "d_cutoff": 1.0}
    x = np.zeros((10, 3))
    x[5:] = 1.0
    y = st.smooth_positions(x, 0.05, sp)
    assert y[4, 0] == 0.0 and 0.0 < y[5, 0] < 1.0 and y[-1, 0] < 1.0


def test_jerk_of_cubic():
    fs = 20.0
    t = np.arange(40) / fs
    pos = np.stack([t ** 3, np.zeros_like(t), np.zeros_like(t)], axis=1)  # jerk = 6 m/s^3
    assert np.isclose(st.jerk_rms(pos, fs), 6.0, rtol=1e-9)
    pos2 = 2.0 * pos
    assert np.isclose(st.jerk_rms(pos2, fs), 12.0, rtol=1e-9)


def test_effective_lag_recovers_shift():
    fs = 20.0
    t = np.arange(120) / fs
    demo = np.stack([0.3 * np.sin(2 * np.pi * 0.4 * t), 0.2 * t, np.zeros_like(t)], axis=1)
    cmd = np.roll(demo, 4, axis=0)  # el comando va 4 pasos detrás: c_t = d_{t-4}
    cmd[:4] = demo[0]
    assert st.effective_lag(cmd, demo, fs) == -4


def test_bootstrap_ci_contains_mean():
    x = np.arange(20, dtype=float)
    lo, hi = st.bootstrap_ci(x, np.mean, 500, 1)
    assert lo < x.mean() < hi
