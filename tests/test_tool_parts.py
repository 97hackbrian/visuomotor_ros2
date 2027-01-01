"""Las herramientas hechas pieza por pieza y sus materiales (tools/scan/refine/*_parts.py, assemble_parts.py y materials.py).

Necesita Open3D: se salta en el contenedor de ROS y corre en la imagen del escaneo:
    docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B -m pytest -q -p no:cacheprovider tests/test_tool_parts.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
o3d = pytest.importorskip("open3d")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "scan" / "refine"))
import materials as M  # noqa: E402
import pruning_shears_parts as P  # noqa: E402


def alto(m, x, y):
    """Alturas de arriba y de abajo de una pieza (mm) en un punto de su planta."""
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    t = s.cast_rays(o3d.core.Tensor(np.array([[x, y, 60, 0, 0, -1], [x, y, -60, 0, 0, 1]], np.float32)))["t_hit"].numpy()
    return 60 - float(t[0]), float(t[1]) - 60


def test_la_hoja_tiene_el_espesor_del_calibre_y_se_afina_en_el_filo():
    m = P.hoja()
    arriba, abajo = alto(m, 48.0, -29.0)                                       # junto al lomo
    assert arriba - abajo == pytest.approx(2.54, abs=0.05)
    filo = P.tel(P.FILO_HOJA, 6.8)
    medio = filo[len(filo) // 2]
    adentro = medio + 1.6 * (np.array([48.0, -29.0]) - medio) / np.linalg.norm(np.array([48.0, -29.0]) - medio)
    arriba, abajo = alto(m, *adentro)
    assert 0.3 < arriba - abajo < 1.3


def test_el_gancho_con_su_contrahoja_mide_lo_del_calibre():
    (arriba, _), (_, abajo) = alto(P.gancho(), 50.0, 15.0), alto(P.contrahoja(), 50.0, 15.0)
    assert arriba - abajo == pytest.approx(7.40, abs=0.15)


@pytest.mark.parametrize("pieza", ["placa", "brazo_b", "hombro_b", "mango_izq", "mango_der", "palanca"])
def test_las_piezas_son_mallas_cerradas(pieza):
    m = P.PIEZAS[pieza]()
    assert m.is_edge_manifold(allow_boundary_edges=False)


def test_el_metal_queda_dentro_del_plastico_en_la_junta():
    """El plástico cubre al metal: a 1,5 mm de la junta, hacia el mango, lo de más arriba es rojo."""
    for lado, metal in (("izq", P.hombro_b()), ("der", P.gancho())):
        mango = P.mango(lado)
        a, b = (P.tel([q], 14.0)[0] for q in P.JUNTA[lado])
        t = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        if t[0] > 0:
            t = -t
        for f in (0.25, 0.5, 0.7):
            q = a + f * (b - a) + 1.5 * t
            rojo, gris = alto(mango, *q)[0], alto(metal, *q)[0]
            assert not np.isfinite(gris) or rojo > gris + 0.2


def test_las_normales_dejan_planas_las_caras_de_un_cubo():
    m = o3d.geometry.TriangleMesh.create_box()
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    N = M.normales_esquina(V, F)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    assert np.allclose(N, n[:, None], atol=1e-9)


def test_las_normales_son_suaves_en_una_esfera():
    m = o3d.geometry.TriangleMesh.create_sphere(resolution=40)
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    N = M.normales_esquina(V, F)
    assert np.percentile((N * V[F]).sum(-1), 1) > 0.998


def test_el_dibujo_pierde_la_luz_y_conserva_las_rayas():
    pytest.importorskip("torch")
    pytest.importorskip("trimesh")
    from assemble_parts import dibujo
    h, w = 240, 320
    luz = np.linspace(0.15, 0.6, w)[None] * np.ones((h, 1))                    # una luz que crece de izquierda a derecha
    rayas = 1 + 0.3 * np.sign(np.sin(np.arange(h) / 3.0))[:, None]
    im = (255 * M.a_srgb(np.repeat((luz * rayas)[..., None], 3, 2))).astype(np.uint8)
    q, vale = dibujo(im, np.zeros((h, w), int), 10.0, [dict(mm=2.0)], 2)
    c = q[40:-40, 40:-40, 0]
    assert abs(c[:, :40].mean() - c[:, -40:].mean()) < 0.02 and vale.all()
    assert c.max() / c.min() == pytest.approx(1.3 / 0.7, rel=0.12)


def test_el_material_lleva_la_rugosidad_y_el_metal_de_la_imagen():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdShade
    st = Usd.Stage.CreateInMemory()
    M.material_usd(st, "/a/materiales/escaneo", True)
    s = UsdShade.Shader(st.GetPrimAtPath("/a/materiales/escaneo/superficie"))
    for entrada, canal in (("roughness", "g"), ("metallic", "b"), ("diffuseColor", "rgb")):
        assert s.GetInput(entrada).GetConnectedSources()[0][0].sourceName == canal
    archivo = UsdShade.Shader(st.GetPrimAtPath("/a/materiales/escaneo/brillo")).GetInput("file").Get().path
    assert archivo == "./orm.png"


def test_las_ventanas_del_recolector_son_huecos_y_las_barras_no():
    pytest.importorskip("torch")
    import torch
    import fruit_picker_parts as R
    f = R.Plano(R.polis(True))
    d = lambda y, s: float(f(torch.tensor([float(y)], device=R.DEV), torch.tensor([float(s)], device=R.DEV))[0])  # noqa: E731
    a, b = R.COLUMNAS[0]
    s = (R.CUPULA + R.ARO_A[0]) / 2
    assert d((a + b) / 2, s) == pytest.approx(-(b - a) / 2, abs=0.15)           # en medio de la ventana, media ventana hasta el borde
    assert d(0, s) == pytest.approx(a, abs=0.15)                               # la barra del centro
    assert d((a + b) / 2, sum(R.ARO_A) / 2) == pytest.approx((R.ARO_A[1] - R.ARO_A[0]) / 2, abs=0.15)


@pytest.mark.parametrize("mira", [None, [0.0, 0.087, -0.996]])
def test_el_punto_de_sujecion_conserva_hacia_donde_mira(tmp_path, mira):
    """Sin la marca «alinear», el recolector salía también boca abajo en la celda y nadie avisaba."""
    pytest.importorskip("pxr")
    pytest.importorskip("trimesh")
    from pxr import Usd
    from refine import escribir_usd
    m = o3d.geometry.TriangleMesh.create_box(0.05, 0.03, 0.02)
    m.compute_vertex_normals()
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    grasp = {"centro": [0.01, 0.0, 0.01], "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "ancho_m": 0.03, **({"mira": mira} if mira else {})}
    escribir_usd(tmp_path, V, F, np.zeros((len(V), 2)), np.asarray(m.vertex_normals), V, F, grasp, 0.1, V.mean(0), "caja", orm=True)
    st = Usd.Stage.Open(str(tmp_path / "herramienta.usda"))
    g = st.GetPrimAtPath("/caja/punto_de_sujecion")
    assert bool(g.GetCustomDataByKey("alinear")) == bool(mira)


def test_la_correa_se_apoya_en_la_mesa_en_las_dos_caras():
    """La correa es blanda: en ninguna de las dos caras se hunde en la mesa ni atraviesa el mango que tiene encima (usuario, 2026-12-31)."""
    pytest.importorskip("open3d")
    from articular_tijera import alturas, apoyar_correa
    a, b = np.radians(-1.4) / 2, np.radians(179.0) / 2                          # apenas inclinada, y dada vuelta alrededor de x
    caras = [{"rest_quat": [np.cos(a), 0, np.sin(a), 0], "shift": [0, 0, 0.001]}, {"rest_quat": [np.cos(b), np.sin(b), 0, 0], "shift": [0, 0, 0.0165]}]
    x, y = np.meshgrid(np.linspace(-0.09, -0.05, 9), np.linspace(0.02, 0.04, 9))                            # un mango: una placa de 3 a 13 mm de altura
    V = np.concatenate([np.c_[x.ravel(), y.ravel(), np.full(81, z)] for z in (0.003, 0.013)])
    F = np.array([[i + k, i + k + 1, i + k + 10] for k in (0, 81) for i in range(71) if (i + 1) % 9] + [[i + k, i + k + 10, i + k + 9] for k in (0, 81) for i in range(71) if (i + 1) % 9])
    P = np.random.default_rng(0).uniform([-0.08, 0.005, -0.0035], [-0.07, 0.055, 0.022], (400, 3))
    P = P[(P[:, 2] < 0.002) | (P[:, 2] > 0.0145)]                               # la cinta pasa por debajo y por encima
    h = alturas(P, caras[0])
    assert h.min() < -0.002
    for c in caras:
        Q = apoyar_correa(P, h, c, [(V, F)])
        z = alturas(Q, c)
        assert z.min() > 0 and np.allclose(Q[:, :2], P[:, :2]) and np.allclose(z[h > 0.006], h[h > 0.006])
        debajo = (Q[:, 1] > 0.021) & (Q[:, 1] < 0.039) & (h < 0.006)
        assert debajo.sum() > 20 and (z[debajo] <= alturas(np.c_[Q[debajo, :2], np.full(debajo.sum(), 0.003 if c is caras[0] else 0.013)], c) + 1e-5).all()


def test_el_cabezal_del_rociador_es_cerrado():
    pytest.importorskip("scipy")
    import sprayer_parts as R
    for m in (R.cilindro(), R.cuello(), R.aro(), R.torno(R.PERFIL, R.AGARRES)):
        assert m.is_watertight()
