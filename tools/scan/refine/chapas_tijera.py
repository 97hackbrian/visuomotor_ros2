#!/usr/bin/env python3
"""Las chapas de la tijera de fruta: la altura, de la reconstrucción por caras; el contorno, leído en una foto casi desde arriba (2026-12-31).

    docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/chapas_tijera.py BASE.ply MARCOS.json SALIDA

La profundidad ve bien la altura del metal, pero redondea los bordes 3 o 4 mm y tapa el hueco entre las chapas con el resorte. En la foto 0 (cara 1, 81° de elevación), enderezada al plano
z = 11,4 mm con 20 píxeles por mm, el borde se lee directo; en la 389 cae en el mismo lugar a 0,5 mm. ``BASE.ply``: salida de caras.py con la unión corregida (marco del tablero A).

Escribe ``chapas.ply``, cerrada, en el marco de ``refinado_v4`` (z sin bajar). Entra 6 mm en cada mango y llega a 8 mm del eje por el lado de las hojas, para unirse con esas piezas.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import scipy.ndimage as nd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]

VOXEL, ENSANCHA, ALISA = 0.0003, 0.0012, 0.0010                                              # ENSANCHA: lo que la fusión y el alisado se quedan cortos en planta; el contorno recorta lo que sobra
# columna, fila en la foto enderezada: x = 60 - fila / 20, y = 58 - columna / 20 (mm)
CONTORNO = [(152, 135), (612, 135), (650, 268), (740, 330), (840, 365), (900, 358), (960, 355), (1060, 372), (1160, 402), (1260, 443), (1320, 488), (1370, 548), (1400, 598), (1428, 645),    # hombro derecho
            (1510, 732), (1352, 952), (1270, 865), (1255, 815), (1235, 745), (1200, 700), (1165, 650), (1110, 615), (1070, 590), (1040, 600), (960, 640), (910, 680), (870, 688),            # por dentro
            (810, 640), (770, 590), (740, 550), (700, 500), (640, 478), (545, 505), (500, 545), (475, 590), (480, 650), (500, 700), (507, 790), (482, 832), (440, 850), (370, 880),          # el hueco
            (310, 905), (285, 930), (278, 1000), (276, 1080), (290, 1140), (310, 1190), (340, 1270), (352, 1389), (97, 1334), (85, 1215), (60, 1130), (45, 1060), (50, 980), (80, 900),        # hombro izquierdo
            (130, 820), (190, 720), (235, 650), (280, 632), (300, 570), (330, 500), (360, 400), (310, 330), (250, 260)]


def main():
    from forma_por_fotos import malla_de
    base, marcos, out = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    m = o3d.io.read_triangle_mesh(base).transform(np.array(marcos["T_herramienta_tableroA"]))
    q = np.array(CONTORNO, float)
    xy = np.c_[60 - q[:, 1] / 20, 58 - q[:, 0] / 20] / 1000
    lo = np.r_[xy.min(0) - 0.003, 0.001]
    n = np.ceil((np.r_[xy.max(0) + 0.003, 0.021] - lo) / VOXEL).astype(int) + 1
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
    G = np.stack(np.meshgrid(*[lo[k] + VOXEL * np.arange(n[k]) for k in range(3)], indexing="ij"), -1).astype(np.float32)
    D = s.compute_signed_distance(o3d.core.Tensor(G), nsamples=5).numpy()
    D = nd.gaussian_filter(D, ALISA / VOXEL)                                  # la chapa es lisa; los bultos de ~0,5 mm son ruido de la profundidad
    r = int(round(ENSANCHA / VOXEL))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    D = nd.minimum_filter(D, footprint=(x ** 2 + y ** 2 <= r * r + 1)[:, :, None])
    # distancia con signo al contorno en planta (negativa adentro), con un cuarto de vóxel de detalle
    f = 4
    im = np.zeros((n[0] * f, n[1] * f), np.uint8)
    p = ((xy - lo[:2]) / VOXEL * f + (f - 1) / 2)[:, ::-1]
    cv2.fillPoly(im, [np.round(p * 16).astype(np.int32)], 1, shift=4)
    d = (cv2.distanceTransform(1 - im, cv2.DIST_L2, 5) - cv2.distanceTransform(im, cv2.DIST_L2, 5)) * VOXEL / f
    d = d.reshape(n[0], f, n[1], f).mean((1, 3))
    F = nd.gaussian_filter(np.maximum(D, d[:, :, None]), 0.7)
    out.mkdir(parents=True, exist_ok=True)
    g = malla_de(F, lo, VOXEL)
    o3d.io.write_triangle_mesh(str(out / "chapas.ply"), g)
    print("chapas: caja mm", (1000 * np.array(g.get_min_bound())).round(1).tolist(), (1000 * np.array(g.get_max_bound())).round(1).tolist(), len(g.triangles), "caras")


if __name__ == "__main__":
    main()
