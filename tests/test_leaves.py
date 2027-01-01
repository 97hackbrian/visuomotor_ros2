"""Las hojas del ambiente se apoyan y no atraviesan nada (tools/sim/celda_xarm5/leaves.py)."""
import ast
import math
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "sim" / "celda_xarm5"))
import leaves as H  # noqa: E402


def caja(x, y, z):
    """Una caja maciza vista desde arriba: puntos cada 2 mm."""
    a, b = np.meshgrid(np.arange(*x, 0.002), np.arange(*y, 0.002))
    return np.c_[a.ravel(), b.ravel(), np.full(a.size, z)]


def test_en_la_mesa_queda_casi_plana_y_la_toca():
    L = H.leaf_shape()[0] * 0.06
    lugar, R, P, grados = H.drop(H.HeightMap(), L, np.array([0.7, 0.0]), 0.8)
    assert grados < 15                                                         # en V: se recuesta un poco sobre un costado
    assert 0 < P[:, 2].min() < 0.0012


def test_boca_abajo_se_apoya_en_un_costado():
    """Dada vuelta descansa sobre el lomo y un borde, como una hoja de verdad: no flota ni se hunde."""
    P = H.drop(H.HeightMap(), H.leaf_shape()[0] * 0.06, np.array([0.7, 0.0]), 0.8, flipped=True)[2]
    assert 0 < P[:, 2].min() < 0.0012


def test_sobre_una_barra_se_inclina_hasta_la_mesa():
    m = H.HeightMap()
    m.paint(caja((0.690, 0.700), (-0.1, 0.1), 0.015))
    _, R, P, grados = H.drop(m, H.leaf_shape(bend=0.0, fold=0.0)[0] * 0.07, np.array([0.705, 0.0]), 0.0)
    assert 8 < grados < 35
    assert P[:, 2].min() < 0.002 and P[:, 2].max() > 0.015


@pytest.mark.parametrize("semilla", range(12))
def test_ninguna_atraviesa_lo_que_tiene_debajo(semilla):
    r, m = np.random.default_rng(semilla), H.HeightMap()
    piezas = [caja((x, x + r.uniform(0.004, 0.03)), (y, y + r.uniform(0.03, 0.15)), r.uniform(0.004, 0.04)) for x, y in zip(r.uniform(0.6, 0.8, 4), r.uniform(-0.12, 0.05, 4))]
    for q in piezas:
        m.paint(q)
    puestas = []
    for _ in range(12):
        L = H.leaf_shape(bend=r.uniform(0.05, 0.18), width=r.uniform(0.26, 0.4))[0] * r.uniform(0.045, 0.075)
        o = H.drop(m, L, r.uniform([0.6, -0.1], [0.82, 0.12]), r.uniform(0, 2 * math.pi), r.random() < 0.4)
        if o is None:
            continue
        P = o[2]
        for q in piezas:                                                       # contra las cajas de verdad, no contra el mapa
            lo, hi = q[:, :2].min(0), q[:, :2].max(0)
            encima = ((P[:, :2] >= lo) & (P[:, :2] <= hi)).all(1)
            assert (P[encima, 2] >= q[0, 2]).all()
        assert P[:, 2].min() > 0
        for Q in puestas:                                                      # y contra las hojas anteriores: donde se cruzan, esta va arriba
            d = np.linalg.norm(P[:, None, :2] - Q[None, :, :2], axis=2)
            i, j = np.nonzero(d < 0.0015)
            assert (P[i, 2] > Q[j, 2]).all()
        m.paint(P)
        puestas.append(P)
    assert len(puestas) >= 6                                                   # las que no se sostienen se sortean de nuevo


def test_nunca_se_cae():
    """Una vez cada varios miles, los puntos de partida se repetían y el cálculo fallaba: en Isaac habría cortado una demostración."""
    r, m, puestas = np.random.default_rng(5), H.HeightMap(), 0
    for x, y in zip(r.uniform(0.5, 0.9, 12), r.uniform(-0.3, 0.2, 12)):
        m.paint(caja((x, x + r.uniform(0.004, 0.03)), (y, y + r.uniform(0.01, 0.15)), r.uniform(0.002, 0.05)))
    for _ in range(600):
        o = H.drop(m, H.leaf_shape(bend=r.uniform(0, 0.2), width=r.uniform(0.02, 0.45), fold=r.uniform(0, 0.1))[0] * r.uniform(0.03, 0.09),
                     r.uniform([0.45, -0.33], [1.0, 0.3]), r.uniform(0, 2 * math.pi), r.random() < 0.5)
        puestas += o is not None and bool((o[2][:, 2] > 0).all())
    assert puestas > 350


def test_el_techo_de_una_malla_va_y_vuelve():
    P = np.array([[0, 0, 0.02], [0.1, 0, 0.02], [0.1, 0.05, 0.02], [0, 0.05, 0.02]], float)
    t = H.save_roof(P, np.array([[0, 1, 2], [0, 2, 3]]))
    Q = H.roof_points(t)
    assert np.allclose(Q[:, 2], 0.02, atol=1e-4)
    m = H.HeightMap()
    m.paint(H.place(Q, np.array([0.7, 0.0]), math.pi / 2))                     # girada 90 grados: ocupa de x = 0,65 a 0,70 y de y = 0 a 0,10
    X = np.array([[0.675, 0.05, 0], [0.70 + 0.012, 0.05, 0], [0.675, 0.115, 0], [0.652, 0.098, 0]])
    assert (m.height(X) > 0).tolist() == [True, False, False, True]


def test_el_cuaternion_es_el_de_la_rotacion():
    for a, eje in ((0.3, 0), (3.1, 1), (math.pi, 2), (2.2, 0)):
        c, s = math.cos(a), math.sin(a)
        j, k = (eje + 1) % 3, (eje + 2) % 3
        R = np.eye(3)
        R[j, j] = R[k, k] = c
        R[k, j], R[j, k] = s, -s
        q = H.quaternion(R)
        assert abs(np.linalg.norm(q) - 1) < 1e-9 and abs(abs(q[eje]) - abs(math.sin(a / 2))) < 1e-9 and abs(abs(q[3]) - abs(math.cos(a / 2))) < 1e-9


def test_el_nodo_de_ambiente_lleva_las_hojas_adentro(monkeypatch):
    """El mundo no depende de los archivos de git: build_environment.py pone leaves.py dentro del guion del nodo. Isaac lo ejecuta con los nombres globales y los locales separados."""
    for m in ("carb", "omni", "omni.usd", "pxr"):
        monkeypatch.setitem(sys.modules, m, MagicMock())
    d = Path(H.__file__).parent
    guion, marca = (d / "environment_node.py").read_text(), "# <<leaves.py>>\n"
    assert guion.count(marca) == 1
    nombres = {}
    exec(compile(guion.replace(marca, Path(H.__file__).read_text()), "nodo", "exec"), {}, nombres)     # noqa: S102
    assert {"drop", "HeightMap", "_plan_covers", "_ENV"} <= set(nombres)


def test_lo_que_queda_entre_los_mangos_de_una_tijera():
    P = np.array([[0, 0, 0], [0.1, 0.05, 0], [0.1, -0.05, 0]], float)
    assert H.inside_hull(np.array([[0.08, 0.0], [0.02, 0.04]]), P).tolist() == [True, False]


def test_el_trapo_solo_es_irregular_en_los_cantos():
    """Con la irregularidad en toda la tela se veía plegada en zigzag."""
    n = 48
    P = H.cover_shape("cloth", 1, n).reshape(n, n, 3)
    x = np.linspace(-0.5, 0.5, n) * 0.115
    dentro = slice(8, n - 8)
    assert np.abs(P[dentro, dentro, 0] - x[dentro][None]).max() < 0.0007
    assert np.abs(P[0, :, 1] - x[0]).max() > 0.0012
    assert P[..., 2].min() > 0


@pytest.mark.parametrize("kind", ["paper", "cloth"])
def test_how_much_of_an_aruco_a_cover_hides(kind):
    """Centred, the paper or the cloth hide the whole marker with its white border, whatever their yaw; off to one side, the share follows the distance."""
    S = np.array([[0.66, -0.21], [0.66, -0.16], [0.71, -0.16], [0.71, -0.21]])
    whole, M, middle, edge = H.marker_points(S, 0.0045), H.marker_points(S), S.mean(0), H.cover_outline(kind, 0)
    hides = lambda X: H.inside_polygon(X, edge)  # noqa: E731
    assert all(H.under(whole, hides, middle, yaw) == 1.0 for yaw in np.linspace(0, math.pi, 7))
    parts = [H.under(M, hides, middle + [0.0, d], 0.0) for d in np.linspace(0, 0.1, 11)]
    assert parts[0] == 1.0 and parts[-1] == 0.0 and all(a >= b for a, b in zip(parts, parts[1:]))
    side = np.ptp(edge[:, 1]) / 2
    assert H.under(M, hides, middle + [0.0, side], 0.0) == pytest.approx(0.5, abs=0.1)         # with its edge over the centre, about half (that of the cloth is uneven)


def test_a_map_says_what_it_hides():
    P = np.array([[0, 0, 0.02], [0.1, 0, 0.02], [0.1, 0.05, 0.02], [0, 0.05, 0.02]], float)
    hides = H.roof_hides(H.save_roof(P, np.array([[0, 1, 2], [0, 2, 3]]), 0.001))
    assert hides(np.array([[0.05, 0.02], [0.05, 0.06], [-0.01, 0.02], [5.0, 5.0]])).tolist() == [True, False, False, False]


@pytest.mark.parametrize("seed", range(60))
def test_the_last_digit_does_not_decide_to_which_side_a_leaf_falls(seed):
    """Every processor rounds its own way, and a leaf is symmetrical: the same seed gave another scene on another computer (2027-01-01)."""
    r, m = np.random.default_rng(seed), H.HeightMap()
    if seed % 2:
        m.paint(caja((0.690, 0.705), (-0.1, 0.1), 0.012))
    L = H.leaf_shape(bend=r.uniform(0.05, 0.18), width=r.uniform(0.26, 0.4))[0] * r.uniform(0.045, 0.075)
    where = r.uniform([0.68, -0.05], [0.72, 0.05]), r.uniform(0, 2 * math.pi), r.random() < 0.4
    a, b = (H.drop(m, L + noise, *where) for noise in (0.0, r.normal(0, 1e-13, L.shape)))
    assert (a is None) == (b is None)
    assert a is None or np.abs(a[2] - b[2]).max() < 1e-6


def test_nothing_that_lays_something_uses_the_linear_algebra_library():
    """It adds in a different order on each processor (``matmul``). ``save_roof`` only runs when the world is built."""
    cell = Path(H.__file__).parent
    for name, last in (("leaves.py", None), ("environment_node.py", "_light")):
        functions = [f for f in ast.parse((cell / name).read_text()).body if isinstance(f, ast.FunctionDef | ast.ClassDef)]
        names = [f.name for f in functions]
        for f in functions[:names.index(last) if last else None]:
            for n in ast.walk(f) if f.name != "save_roof" else ():
                assert not isinstance(n, ast.BinOp) or not isinstance(n.op, ast.MatMult), f"{name}, {f.name}: @"
                assert not isinstance(n, ast.Attribute) or n.attr not in ("linalg", "dot", "einsum"), f"{name}, {f.name}: {n.attr}"
