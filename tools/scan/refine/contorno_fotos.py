#!/usr/bin/env python3
"""Cuánto se aparta el contorno de un modelo del contorno que muestran las fotos, punto por punto de su superficie, y cómo corregirlo.

La D435i ve cada material a otra profundidad (el plástico negro del rociador, 2–3 mm hundido). El borde de la herramienta contra el mantel no depende de eso: en cada foto se
recorre el borde del modelo y se busca, en la dirección perpendicular, dónde cambia de verdad el color. Un punto que está en el borde se ve de canto, así que lo que falta en la
imagen es lo que falta a lo largo de su normal. Solo cuentan los bordes con contraste claro (se elige el canal que mejor separa).

    from contorno_fotos import medir, desplazar
    m = medir(malla, pasadas, T_tool_A)          # por borde: punto, normal, mm que faltan (positivo: la foto muestra más herramienta), foto
    malla2 = desplazar(malla, m)                 # corre cada vértice por su normal, con un campo suave
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import open3d as o3d


LUZ = ((np.arange(256) / 255) ** 2.2).astype(np.float32)                                         # del valor guardado a luz


def escena(mesh):
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices).astype(np.float32)), o3d.core.Tensor(np.asarray(mesh.triangles).astype(np.uint32)))
    return s


def _una(s, p, fr, T_cam_tool, alcance, cada):
    k, im = p.Kc, p.color(fr["i"])
    W, H = k["w"], k["h"]
    K = np.array([[k["fx"], 0, k["cx"] + 0.5], [0, k["fy"], k["cy"] + 0.5], [0, 0, 1.0]])               # Open3D pone el centro del píxel en +0,5; OpenCV, en el entero
    r = o3d.t.geometry.RaycastingScene.create_rays_pinhole(o3d.core.Tensor(K), o3d.core.Tensor(T_cam_tool), W, H)
    h = s.cast_rays(r)
    th, n, r = h["t_hit"].numpy(), h["primitive_normals"].numpy(), r.numpy()
    toca = np.isfinite(th)
    if toca.sum() < 5000:
        return None
    z = np.where(toca, th * (r[..., 3:] @ T_cam_tool[2, :3]), 9.0).astype(np.float32)                 # profundidad en la cámara
    lejos = cv2.dilate(z, np.ones((3, 3), np.uint8))
    borde = toca & (lejos - z > 0.010)                                                             # aquí termina una parte y detrás hay algo a más de 1 cm
    v, u = np.nonzero(borde)
    q = (u > alcance + 2) & (v > alcance + 2) & (u < W - alcance - 3) & (v < H - alcance - 3)
    u, v = u[q][::cada], v[q][::cada]
    if len(u) < 20:
        return None
    P = r[v, u, :3] + th[v, u, None] * r[v, u, 3:]
    N = n[v, u]
    N = N * np.sign(-(N * r[v, u, 3:]).sum(1, keepdims=True) + 1e-9)
    nc = N @ T_cam_tool[:3, :3].T                                                                    # la normal, en la cámara: en un borde queda casi en el plano de la imagen
    g = nc[:, :2] / np.maximum(np.linalg.norm(nc[:, :2], axis=1, keepdims=True), 1e-9)
    canto = np.abs((N * r[v, u, 3:]).sum(1) / np.linalg.norm(r[v, u, 3:], axis=1))
    t = np.arange(-alcance, alcance + 0.01, 0.5)
    x, y = (u[:, None] + g[:, :1] * t).astype(np.float32), (v[:, None] + g[:, 1:] * t).astype(np.float32)
    im = 255 * cv2.GaussianBlur(LUZ[im], (3, 3), 0) ** (1 / 2.2)                                    # se suaviza en luz, como desenfoca una lente
    col = np.stack([cv2.remap(im[..., c], x, y, cv2.INTER_LINEAR) for c in range(3)], -1).astype(np.float32)
    zp = cv2.remap(z, x, y, cv2.INTER_NEAREST)
    ad, af = t < -alcance * 0.45, t > alcance * 0.45
    dentro = np.median(col[:, ad], 1)
    verde = (dentro.max(1) - dentro.min(1) > 45) & (dentro.argmax(1) == 1)
    # el canal que mejor separa: el más claro (negro contra blanco o verde; naranja contra negro) o el más oscuro (un color contra blanco)
    c = [col.max(-1), col.min(-1)]
    ab = [(np.median(q[:, ad], 1), np.median(q[:, af], 1)) for q in c]
    otro = np.abs(ab[1][1] - ab[1][0]) > np.abs(ab[0][1] - ab[0][0])
    f, a, b = np.where(otro[:, None], c[1], c[0]), np.where(otro, ab[1][0], ab[0][0]), np.where(otro, ab[1][1], ab[0][1])
    ruido = np.percentile(f[:, ad], 90, axis=1) - np.percentile(f[:, ad], 10, axis=1) + np.percentile(f[:, af], 90, axis=1) - np.percentile(f[:, af], 10, axis=1)
    # el borde está a mitad de camino en luz, no en el valor guardado (gamma 2,2): con el valor, lo claro se ensancha ~0,4 mm a costa de lo oscuro
    medio = 255 * (((a / 255) ** 2.2 + (b / 255) ** 2.2) / 2) ** (1 / 2.2)
    f, contraste = np.sign(b - a)[:, None] * (f - medio[:, None]), np.abs(b - a)                      # < 0 adentro, > 0 afuera
    arriba = f > 0
    cruces = (np.diff(arriba.astype(np.int8), axis=1) != 0).sum(1)
    i = arriba.argmax(1)
    ok = (contraste > 55) & (ruido < 0.45 * contraste) & (cruces == 1) & (canto < 0.45) & (i > 2) & (i < len(t) - 2)
    # dónde termina el modelo en esa línea: el centro del píxel de borde queda ~medio píxel adentro
    fuera = (zp - z[v, u, None] > 0.006) & (t >= 0)
    tm = t[fuera.argmax(1)] - 0.25
    ok &= fuera.any(1) & (tm < 3)
    # adentro tiene que haber herramienta en todo el tramo que se usó de referencia, y afuera nada cercano
    ok &= (np.abs(zp[:, ad] - z[v, u, None]) < 0.03).mean(1) > 0.8
    ok &= (zp[:, af] - z[v, u, None] > 0.006).mean(1) > 0.9
    f0, f1 = np.take_along_axis(f, np.maximum(i - 1, 0)[:, None], 1)[:, 0], np.take_along_axis(f, i[:, None], 1)[:, 0]
    tc = t[np.maximum(i - 1, 0)] - 0.5 * f0 / np.maximum(f1 - f0, 1e-3)
    return P[ok], N[ok], 1000 * ((tc - tm) * z[v, u] / k["fx"])[ok], np.full(ok.sum(), fr["i"]), verde[ok], dentro[ok]


def medir(mesh, vistas, T_tool_A, alcance=24, cada=3, hilos=4):
    """``vistas``: [(Pasada, toma)]. -> dict con P, N (marco de la herramienta), mm, foto, verde (si por dentro es verde) y color (BGR, por dentro)."""
    s, tareas = escena(mesh), [(p, fr, np.linalg.inv(T_tool_A @ p.T_A @ np.array(fr["T_board_cam"]))) for p, fr in vistas]
    with ThreadPoolExecutor(hilos) as ex:
        L = [q for q in ex.map(lambda q: _una(s, *q, alcance, cada), tareas) if q is not None]
    return dict(zip(("P", "N", "mm", "foto", "verde", "color"), (np.concatenate(c) for c in zip(*L))))


def campo(V, N, m, radio=0.006, minimo=12, suave=30.0, tope_mm=5.0):
    """mm que hay que correr cada vértice: mediana de los bordes vecinos con normal parecida, y donde no hay, lo que diga el entorno (ecuación de Laplace sobre los vecinos)."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import cg
    from scipy.spatial import cKDTree
    A, B = cKDTree(np.c_[m["P"] / radio, m["N"] / 0.5]), np.c_[V / radio, N / 0.5]
    d, i = A.query(B, k=96, distance_upper_bound=1.0, workers=-1)
    x = np.where(np.isfinite(d), np.r_[m["mm"], np.nan][i], np.nan)
    n = np.isfinite(x).sum(1)
    with np.errstate(all="ignore"):
        D = np.clip(np.nan_to_num(np.nanmedian(x, 1)), -tope_mm, tope_mm)
        disp = np.nan_to_num(np.nanpercentile(x, 75, axis=1) - np.nanpercentile(x, 25, axis=1), nan=9.0)
    c = np.where(n >= minimo, np.minimum(n / 48, 1.0) / (0.3 + disp), 0.0)
    dv, iv = cKDTree(V).query(V, k=9, workers=-1)
    f, g = np.repeat(np.arange(len(V)), 8), iv[:, 1:].ravel()
    w = np.exp(-(dv[:, 1:].ravel() / np.median(dv[:, 1:])) ** 2) * np.maximum((N[f] * N[g]).sum(1), 0.05)
    L = coo_matrix((w, (f, g)), shape=(len(V),) * 2).tocsr()
    L = (L + L.T) / 2
    L = diags(np.asarray(L.sum(1)).ravel()) - L
    x, _ = cg(diags(c) + suave * L + diags(np.full(len(V), 1e-6)), c * D, maxiter=600)
    return x, n


def desplazar(mesh, m, **kw):
    V = np.asarray(mesh.vertices)
    mesh.compute_vertex_normals()
    N = np.asarray(mesh.vertex_normals)
    d, n = campo(V, N, m, **kw)
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V + N * d[:, None] / 1000), mesh.triangles)
    out.compute_vertex_normals()
    return out, d, n

