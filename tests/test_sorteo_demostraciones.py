"""El sorteo de las demostraciones simuladas: cada herramienta tiene que cubrir la mesa, los giros, las alturas y los ambientes, sin que un factor quede atado a otro."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CELDA = Path(__file__).resolve().parents[1] / "tools/sim/celda_xarm5"
spec = importlib.util.spec_from_file_location("sorteo", CELDA / "sorteo.py")
sorteo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sorteo)
N, SEMILLA = 5, 10000
NOMBRES = ["x", "y", "giro", "altura", "rodado"]


def _ambiente():
    """``_sorteo`` del nodo del ambiente, sin importar el archivo entero (necesita USD)."""
    text = (CELDA / "environment_node.py").read_text()
    ns = {"np": np}
    exec(text[text.index("_DIMS = "):text.index('A = "/World/Ambiente"')] + text[text.index("def _sorteo"):text.index("def _entre")], ns)  # noqa: S102
    return ns["_sorteo"]


@pytest.fixture(scope="module")
def demos():
    amb = _ambiente()
    out = []
    for i in range(500):
        t, u, s = sorteo.demostracion(i, N, SEMILLA)
        out.append((t, u, s, amb(s)))
    return out


def test_cada_herramienta_cubre_todo(demos):
    for t in range(N):
        U = np.array([u for k, u, _, _ in demos if k == t])
        assert len(U) == 100
        for d, name in enumerate(NOMBRES):
            count = np.histogram(U[:, d], bins=10, range=(0, 1))[0]
            assert count.min() >= 7 and count.max() <= 13, f"herramienta {t}, {name}: {count}"


def test_pose_independiente_del_ambiente(demos):
    for t in range(N):
        U = np.array([u for k, u, _, _ in demos if k == t])
        for factor in ("escenario", "nivel", "cielo", "altura", "mesa_r", "aruco_0", "calidez"):
            f = np.array([a[factor] for k, _, _, a in demos if k == t])
            count = np.histogram(f, bins=5, range=(0, 1))[0]
            assert count.min() >= 13 and count.max() <= 27, f"herramienta {t}, {factor}: {count}"
            for d, name in enumerate(NOMBRES):
                assert abs(np.corrcoef(U[:, d], f)[0, 1]) < 0.30, f"herramienta {t}: {name} atado a {factor}"
                low, high = U[f < 0.5, d], U[f >= 0.5, d]
                assert abs(low.mean() - high.mean()) < 0.16, f"herramienta {t}: {name} distinto según {factor}"


def test_mitad_en_cada_escenario_y_alturas(demos):
    for t in range(N):
        esc = np.array([a["escenario"] < 0.5 for k, _, _, a in demos if k == t])
        up = np.array([u[3] < 0.3 for k, u, _, _ in demos if k == t])
        assert 45 <= esc.sum() <= 55
        assert 26 <= up.sum() <= 34
        assert 9 <= (esc & up).sum() <= 21


def test_semillas_unicas_y_reparto_entre_equipos(demos):
    assert len({s for _, _, s, _ in demos}) == 500
    first = [sorteo.demostracion(i, N, SEMILLA) for i in range(250)]
    second = [sorteo.demostracion(i, N, SEMILLA) for i in range(250, 500)]
    assert not {s for _, _, s in first} & {s for _, _, s in second}
    assert all(sum(t == k for t, _, _ in part) == 50 for part in (first, second) for k in range(N))
