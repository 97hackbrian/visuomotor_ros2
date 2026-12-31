"""Celda simulada: a qué altura cierra el experto con la mesa baja y elevada, que la herramienta quepa entera en la mesa, y las posiciones de la que rueda."""
import importlib.util
import math
import types
from pathlib import Path

import numpy as np
import pytest

CELDA = Path(__file__).resolve().parents[1] / "tools/sim/celda_xarm5"
spec = importlib.util.spec_from_file_location("experts", CELDA / "experts.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
PUNTA_CERRADA = 0.180                                  # de la brida a las yemas cerradas (malla oficial del AG1011 + acople)


def _nodo(*nombres):
    """Funciones de environment_node.py sin importar el archivo entero (necesita USD)."""
    text = (CELDA / "environment_node.py").read_text()
    ns = {"np": np, "math": math, "_AMB": types.SimpleNamespace(c={})}
    for n in nombres:
        i = text.index(f"def {n}(")
        exec(text[i:text.index("\n\n\n", i)], ns)  # noqa: S102
    return ns


@pytest.mark.parametrize("sobre_la_mesa", [0.0085, 0.0118, 0.0134, 0.031, 0.042])
@pytest.mark.parametrize("mesa", [E.MESA, E.MESA + 0.104])
def test_las_puntas_no_tocan_la_mesa(sobre_la_mesa, mesa):
    goal = E.make_goal([0.55, 0.05, mesa + sobre_la_mesa], 0.3, axis=[1.0, 0.2, 0.0], mesa=mesa)
    libre = goal[2] - PUNTA_CERRADA - mesa
    assert 0.004 < libre < 0.030                       # antes, con la mesa elevada, quedaban 8 mm por debajo
    assert goal[2] - mesa - PUNTA_CERRADA < sobre_la_mesa          # y aun así pasan del centro de la parte que se toma
    assert goal[3] == 0.0


def test_misma_altura_relativa_con_las_dos_mesas():
    g = [E.make_goal([0.5, 0.0, m + 0.0085], 0.0, axis=[1, 0, 0], mesa=m)[2] - m for m in (E.MESA, E.MESA + 0.104)]
    assert abs(g[0] - g[1]) < 1e-9


def test_recolector_sobre_el_gancho_sigue_siendo_una_herramienta_acostada():
    t = math.radians(9.5)
    assert E.make_goal([0.55, 0.0, 0.051], 0.0, axis=[math.cos(t), 0, math.sin(t)])[3] == 0.0
    assert E.make_goal([0.55, 0.0, 0.171], 0.0, axis=[-0.332, 0, 0.943])[3] > 1.0          # el tubo del rociador, no


def _recolector(rodado, giro_cuello, p, mesa):
    """Goal con la boca a ``rodado`` grados de la vertical y el cuello a ``giro_cuello`` grados de la línea que va del robot a la herramienta."""
    a = math.atan2(p[1], p[0]) + math.radians(giro_cuello)
    cuello = np.array([math.cos(a), math.sin(a), 0.0])
    lado = np.cross(cuello, [0, 0, 1.0])
    mira = math.sin(math.radians(rodado)) * lado - math.cos(math.radians(rodado)) * np.array([0, 0, 1.0])
    return E.make_goal(p, 0.0, axis=cuello, mesa=mesa, mira=mira), mira, cuello


@pytest.mark.parametrize("mesa", [E.MESA, E.MESA + 0.104])
@pytest.mark.parametrize("rodado", [-36, -7, 7, 34])
@pytest.mark.parametrize("lado", [-90, 90])
def test_la_camara_termina_alineada_con_la_boca(rodado, lado, mesa):
    p = np.array([0.52, 0.08, mesa + 0.040])
    goal, mira, cuello = _recolector(rodado, lado, p, mesa)
    assert E.desvio(goal, mira) < 5.0                                                      # cuello atravesado: solo falta lo que no deja la altura mínima
    assert goal[2] >= mesa + E.CLEAR - 1e-6                                                # la brida nunca queda por debajo de lo que permite el puente
    assert np.linalg.norm(goal[:3] - p) <= E.TOOL_MAX + 1e-9                               # y los dedos siguen pasando del centro del cuello
    fila = lambda q: float(E.view(goal, q)[1][0])
    assert fila(p + 0.08 * cuello) < fila(p) - 60                                          # la jaula, adelante: arriba en la imagen


def test_misma_vista_aunque_este_rodado():
    vistas = []
    for rodado in (-36, -7, 7, 34):
        p = np.array([0.52, 0.0, E.MESA + 0.040])
        goal, mira, cuello = _recolector(rodado, 90, p, E.MESA)
        lado = np.cross(cuello, mira)
        vistas.append([float(v[0]) for q in (0.08 * cuello, 0.02 * lado) for v in E.view(goal, p + q)[:2]])
    assert np.ptp(np.array(vistas), axis=0).max() < 45                                     # píxeles, en una imagen de 640 x 480


def test_lo_que_el_brazo_no_puede_alinear_se_descarta():
    p = np.array([0.52, 0.0, E.MESA + 0.040])
    goal, mira, _ = _recolector(34, 0, p, E.MESA)                                          # rodado 34 grados y con el cuello hacia el robot
    assert E.desvio(goal, mira) > 30
    goal, mira, _ = _recolector(7, 0, p, E.MESA)
    assert E.desvio(goal, mira) < 8                                                        # casi derecho, sirve en cualquier giro


def _barra(largo, ancho):
    """Huella de una barra centrada en su origen, a lo largo de x."""
    P = np.array([[sx * largo / 2, sy * ancho / 2] for sx in (1, -1) for sy in (1, -1)])
    a = np.radians(np.arange(0, 360, 5))
    return (P @ np.stack([np.cos(a), np.sin(a)])).max(0).tolist()


def test_la_herramienta_cabe_entera_en_la_mesa():
    ns = _nodo("_sobra_en_la_mesa")
    ns["_AMB"].c.update(mesa_lados=[0.70, 0.75, 0.0], mesa_centro=[0.75, 0.0])             # de x = 0,40 a 1,10
    e = lambda x, y, giro: types.SimpleNamespace(pose_xy=[x, y], pose_giro=giro, b={"huella": _barra(0.30, 0.02)})
    s = ns["_sobra_en_la_mesa"]
    assert s(e(0.50, 0.0, 0.0)) == pytest.approx(-0.05, abs=2e-3)                          # apunta al robot: cuelga 5 cm
    assert s(e(0.50, 0.0, 90.0)) == pytest.approx(0.09, abs=2e-3)                          # de costado, cabe
    assert s(e(0.75, 0.30, 90.0)) == pytest.approx(-0.075, abs=2e-3)
    for giro in range(-180, 181, 7):
        real = min(0.55 + k * 0.15 * math.cos(math.radians(giro)) - 0.01 * abs(math.sin(math.radians(giro))) for k in (1, -1)) - 0.40
        assert s(e(0.55, 0.0, giro)) <= real + 3e-4                                        # no dice que cabe si cuelga (el paso de 5 grados deja 0,3 mm)
        assert s(e(0.55, 0.0, giro)) > real - 0.012


def test_sorteo_de_la_posicion_de_descanso():
    ns = _nodo("_apoyo_al_azar")
    f = ns["_apoyo_al_azar"]
    assert f({}, 0.3) is None
    b = {"apoyos": [{"peso": p} for p in (0.70, 0.25, 0.05)]}
    k = np.array([f(b, u) for u in (np.arange(6000) + 0.5) / 6000])
    assert np.allclose(np.bincount(k) / 6000, 0.5 * np.array([0.70, 0.25, 0.05]) + 0.5 / 3, atol=2e-3)
    assert f(b, 0.0) == 0 and f(b, 0.999999) == 2


def _sujecion(rodado, mesa, giro_cuello=90, **extra):
    """El diccionario ``sujecion`` del ambiente para un recolector rodado ``rodado`` grados, con el cuello a 46 mm de la mesa."""
    p = [0.55, 0.05, mesa + 0.046]
    _, mira, cuello = _recolector(rodado, giro_cuello, p, mesa)
    return {"xyz_m": p, "cierre_deg": 0.0, "eje": cuello.tolist(), "mesa_m": mesa, "mira": mira.tolist(), "brida_m": 0.170, **extra}


@pytest.mark.parametrize("mesa", [E.MESA, E.MESA + 0.104])
@pytest.mark.parametrize("rodado", [-31, -7, 16, 27])
def test_el_recolector_se_toma_a_su_profundidad_y_alineado(rodado, mesa):
    s = _sujecion(rodado, mesa)
    g = E.meta(s)
    assert g[2] >= mesa + E.CLEAR - 1e-9                               # no baja del mínimo del puente
    assert E.desvio(g, s["mira"]) < 5.0                                # la cámara queda alineada con la boca
    assert np.linalg.norm(g[:3] - s["xyz_m"]) == pytest.approx(0.170, abs=1e-6)


def test_hay_una_sola_pose_para_cerrar():
    """El brazo llega y se queda quieto; recién entonces cierra la garra (usuario, 2026-12-31). Bajar mientras cierra se veía como un empujón."""
    assert not hasattr(E, "Cierre") and not hasattr(E, "metas")
    assert E.meta(_sujecion(7, E.MESA)).shape == (5,)


def test_despeje_propio_de_una_herramienta():
    """La tijera que se toma por los dos mangos baja más que las otras; sin ``despeje_m``, la brida no baja de mesa + CLEAR."""
    s = {"xyz_m": [0.60, 0.0, E.MESA + 0.0075], "cierre_deg": 90.0, "eje": [1.0, 0.0, 0.0], "mesa_m": E.MESA, "mira": None, "brida_m": None}
    assert abs(E.meta(s)[2] - (E.MESA + E.CLEAR)) < 1e-9
    assert abs(E.meta({**s, "despeje_m": 0.1785})[2] - (E.MESA + 0.1785)) < 1e-9
