"""El borde de la herramienta en las fotos se mide sin sesgo, sea la herramienta más oscura o más clara que el fondo (tools/scan/refine/contorno_fotos.py).

Necesita Open3D: se salta en el contenedor de ROS y corre en la imagen del escaneo:
    docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B -m pytest -q -p no:cacheprovider tests/test_contorno_fotos.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
o3d = pytest.importorskip("open3d")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "scan" / "refine"))
import contorno_fotos as C  # noqa: E402

K = dict(fx=900.0, fy=900.0, cx=320.0, cy=240.0, w=640, h=480)


class _Pasada:
    """Una foto sintética: esfera de 30 mm a 45 cm, desenfocada en luz y guardada con gamma 2,2, como una cámara."""

    Kc, T_A = K, np.eye(4)

    def __init__(self, herramienta, fondo, blur=1.2, x4=4):
        v, u = np.mgrid[0:K["h"] * x4, 0:K["w"] * x4]
        d = np.stack([((u + 0.5) / x4 - 0.5 - K["cx"]) / K["fx"], ((v + 0.5) / x4 - 0.5 - K["cy"]) / K["fy"], np.ones(u.shape)], -1)
        dentro = d[..., 2] / np.linalg.norm(d, axis=-1) > np.cos(np.arcsin(0.030 / 0.45))
        luz = np.where(dentro[..., None], (np.array(herramienta) / 255.0) ** 2.2, (np.array(fondo) / 255.0) ** 2.2)
        luz = cv2.GaussianBlur(cv2.resize(luz, (K["w"], K["h"]), interpolation=cv2.INTER_AREA), (0, 0), blur)
        self.im = np.clip(255 * luz ** (1 / 2.2), 0, 255).round().astype(np.uint8)

    def color(self, i):
        return self.im


@pytest.mark.parametrize("herramienta, fondo", [((25, 25, 25), (235, 235, 235)), ((30, 100, 235), (25, 25, 25)), ((30, 100, 235), (235, 235, 235)), ((40, 120, 60), (235, 235, 235))])
def test_mide_el_milimetro_que_falta(herramienta, fondo):
    m = o3d.geometry.TriangleMesh.create_sphere(0.029, 120)
    m.translate((0, 0, 0.45))
    b = C.medir(m, [(_Pasada(herramienta, fondo), {"i": 0, "T_board_cam": np.eye(4).tolist()})], np.eye(4))
    assert len(b["mm"]) > 50
    assert abs(np.median(b["mm"]) - 1.0) < 0.15
    assert np.percentile(b["mm"], 90) - np.percentile(b["mm"], 10) < 0.5
