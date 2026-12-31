#!/usr/bin/env python3
"""Une piezas cerradas (chapas, mangos, hojas, correa, resorte) en una sola malla, por la distancia con signo a cada una.

    docker run --rm --gpus all -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/unir_piezas.py SALIDA.ply PIEZA.ply … \\
        [--voxel-mm 0.3] [--alisa-mm 0.18] [--agregar OTRA.ply …] [--tablero datasets/scans/<h>/<refinado>/marcos.json]

Las piezas pueden cruzarse, y una pieza puede traer varias partes: cada parte cerrada se mide aparte, porque el signo falla donde dos se superponen. ``--tablero``: las piezas están en el marco de
la herramienta y la salida va al del tablero de la primera pasada, que es lo que pide ``refine.py --malla``. ``--agregar``: mallas que van en el mismo archivo sin unirse, porque se mueven
(la otra mitad de una tijera, el resorte).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]


def unir(piezas, voxel=0.0003, alisa=0.00018, margen=0.003):
    from forma_por_fotos import malla_de
    P = [c for q in piezas for c in q.split(only_watertight=False) if len(c.faces) > 40]
    lo, hi = np.min([p.bounds[0] for p in P], 0) - margen, np.max([p.bounds[1] for p in P], 0) + margen
    n = np.ceil((hi - lo) / voxel).astype(int) + 1
    D = np.full(n, 0.01, np.float32)
    for p in P:
        a, b = np.maximum(((p.bounds[0] - 0.0025 - lo) / voxel).astype(int), 0), np.minimum(((p.bounds[1] + 0.0025 - lo) / voxel).astype(int) + 1, n)
        s = o3d.t.geometry.RaycastingScene()
        s.add_triangles(o3d.core.Tensor(p.vertices.astype(np.float32)), o3d.core.Tensor(p.faces.astype(np.uint32)))
        g = np.stack(np.meshgrid(*[lo[i] + voxel * np.arange(a[i], b[i]) for i in range(3)], indexing="ij"), -1).astype(np.float32)
        w = tuple(slice(a[i], b[i]) for i in range(3))
        D[w] = np.minimum(D[w], s.compute_signed_distance(o3d.core.Tensor(g), nsamples=5).numpy())
    if alisa:
        D = nd.gaussian_filter(D, alisa / voxel)
    partes = np.bincount(nd.label(D < 0)[0].ravel())[1:]
    if len(partes) > 1:
        print(f"AVISO: {len(partes)} partes sueltas; queda la mayor ({100 * partes.max() / partes.sum():.1f} % del volumen)", flush=True)
    return malla_de(D, lo, voxel)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("salida", type=Path)
    ap.add_argument("piezas", nargs="+")
    ap.add_argument("--voxel-mm", type=float, default=0.3)
    ap.add_argument("--alisa-mm", type=float, default=0.18, help="desviación del suavizado: borra las aristas de la unión sin redondear una chapa de 2 mm")
    ap.add_argument("--agregar", nargs="*", default=[], help="mallas que se suman sin unirlas")
    ap.add_argument("--tablero", type=Path, default=None, help="marcos.json: escribe en el marco del tablero de la primera pasada")
    a = ap.parse_args()
    m = unir([trimesh.load(q, process=True) for q in a.piezas], a.voxel_mm / 1000, a.alisa_mm / 1000)
    for q in a.agregar:
        m += o3d.io.read_triangle_mesh(q)
    m.compute_vertex_normals()
    caja = (1000 * np.r_[np.array(m.get_min_bound()), np.array(m.get_max_bound())]).round(1).tolist()
    if a.tablero:
        m.transform(np.linalg.inv(np.array(json.loads(a.tablero.read_text())["T_herramienta_tableroA"])))
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(a.salida), m)
    print(f"escrito {a.salida}: {len(m.triangles)} caras, caja {caja} mm")


if __name__ == "__main__":
    main()
