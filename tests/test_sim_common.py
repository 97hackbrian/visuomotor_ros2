"""Pruebas de tools/sim/sim_common.py: equivalencia con las copias que reemplazó (se conservan aquí como referencia)."""

import hashlib
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "sim"))

import sim_common as sc  # noqa: E402


# --- copias de las implementaciones anteriores (referencia) ---
def _f_analyze(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _f_summarize(v):
    if v is None:
        return float("nan")
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _wilson_old(k, n, z=1.959963984540054):
    if n <= 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


def _same(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == b


def test_to_float_equivale_a_las_dos_copias():
    for v in ["", None, "nan", "1,5", "abc", 3, " 2.5 ", "inf", "-1e-3", 0, [], {}]:
        r = sc.to_float(v)
        assert _same(r, _f_analyze(v)), v
        assert _same(r, _f_summarize(v)), v
    assert sc.to_float(3) == 3.0 and math.isnan(sc.to_float("1,5"))


def test_z95_y_wilson():
    from scipy import stats
    assert sc.Z95 == float(stats.norm.ppf(0.975))
    for k, n in [(0, 0), (0, 10), (5, 10), (10, 10), (3, 7), (1, 1), (0, -2)]:
        a, b = sc.wilson(k, n), _wilson_old(k, n)
        assert all(_same(x, y) or abs(x - y) < 1e-12 for x, y in zip(a, b)), (k, n)
    assert all(math.isnan(x) for x in sc.wilson(0, 0))
    # Límites exactos en los extremos (antes ~1e-18 con k = 0: yerr negativo en matplotlib)
    for n in (10, 98, 100, 300):
        assert sc.wilson(0, n)[1] == 0.0 and sc.wilson(n, n)[2] == 1.0


def test_wilson_ci_de_rl_status_conserva_su_contrato():
    import rl_status as rs
    assert rs.wilson_ci(0, 0) == (None, None)
    for k, n in [(5, 10), (0, 10), (10, 10), (3, 7)]:
        _, lo, hi = _wilson_old(k, n, 1.96)
        assert rs.wilson_ci(k, n) == (lo, hi)


def test_alias_en_los_modulos():
    import analyze_rl_eval as a
    import summarize_rl_training as s
    assert a._f is sc.to_float and s._f is sc.to_float and a.wilson is sc.wilson


def test_mtime(tmp_path):
    f = tmp_path / "a.txt"
    assert sc.mtime(str(f)) is None
    f.write_text("x")
    assert sc.mtime(str(f)) == os.path.getmtime(f)


def test_sha256_file(tmp_path):
    f = tmp_path / "b.bin"
    data = os.urandom(3 * (1 << 20) + 17)
    f.write_bytes(data)
    assert sc.sha256_file(f) == hashlib.sha256(data).hexdigest()
    assert sc.sha256_file(str(f)) == sc.sha256_file(f)


def _tcp_old(state8, off):
    qx, qy, qz, qw = [float(v) for v in state8[3:7]]
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n > 1e-6:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    vz = np.array([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)])
    return np.asarray(state8[:3], float) + vz * off


def test_tcp_from_pose_identico_al_anterior():
    rng = np.random.default_rng(0)
    for _ in range(20):
        st = np.concatenate([rng.normal(size=3), rng.normal(size=4) * 2, [0.0]])
        assert np.array_equal(sc.tcp_from_pose(st[:3], st[3:7], 0.079), _tcp_old(st, 0.079))
    assert np.allclose(sc.tcp_from_pose([0, 0, 0.5], [0, 0, 0, 1], 0.079), [0, 0, 0.579])
    assert np.allclose(sc.tcp_from_pose([0, 0, 0], [0, 0, 0, 0], 0.1), [0, 0, 0.1])  # norma nula: sin normalizar


def test_tcp_de_eval_policies_sim_usa_sim_common():
    import eval_policies_sim as ev
    tr = ev.EpisodeTracker.__new__(ev.EpisodeTracker)
    tr.tcp_offset = 0.079
    st = np.array([0.1, 0.2, 0.3, 1, 0, 0, 0, 0.0])
    assert np.array_equal(tr.tcp_from_state(st), _tcp_old(st, 0.079))
