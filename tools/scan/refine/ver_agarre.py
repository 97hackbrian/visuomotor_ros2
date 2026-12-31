#!/usr/bin/env python3
"""Dibuja la garra AG1011 tomando un modelo final por su punto de sujeción: desde arriba (solo los dedos) y de costado (garra entera). Para revisar un agarre sin simulador.

    docker run --rm -u 1000:1000 -v "$PWD":/ros -v <xarm_description>:/xd:ro -w /ros visuomotor_scan_capture:v1 \\
        python3 -B tools/scan/refine/ver_agarre.py datasets/scans/hoz/refinado_v2 --out hoz.jpg

``xarm_description`` está en el contenedor de ROS (``/tmp/xarm_ws/install/xarm_description/share/xarm_description``). La garra se cierra hasta el ancho de la herramienta.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture"), str(HERE.parents[1] / "xarm5")]
import gripper_model as G  # noqa: E402
from vista_previa import Model  # noqa: E402

TOOL, FLANGE_MIN, MOUNT = 0.162, 0.185, 0.005                               # brida a punto de sujeción, brida más baja sobre la mesa, espesor del acople
SUN = np.array([-0.35, 0.45, 1.0]) / np.linalg.norm([-0.35, 0.45, 1.0])


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Gripper:
    def __init__(self, desc):
        self.s = G.GripperSurface(desc, 0.05)
        self.tri = {n: G.read_stl(Path(desc) / f"meshes/gripper/xarm/{n}.stl") for n in G.LINKS}

    def at(self, theta, names):
        T, V, C = self.s.link_poses(theta), [], []
        for n in names:
            t = self.tri[n].reshape(-1, 3) @ T[n][:3, :3].T + T[n][:3, 3]
            V.append(t)
            C.append(np.tile([232, 232, 230] if n == "base_link" else [62, 58, 56], (len(t) // 3, 1)))
        return np.concatenate(V), np.concatenate(C)

    def theta_for(self, width):
        """Ángulo con el que las yemas quedan a ``width`` una de otra."""
        def gap(th):
            V, _ = self.at(th, ("left_finger", "right_finger"))
            tip = V[V[:, 2] > V[:, 2].max() - 0.025]
            return tip[tip[:, 1] > 0][:, 1].min() - tip[tip[:, 1] < 0][:, 1].max()
        lo, hi = 0.0, 0.85
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if gap(mid) > width else (lo, mid)
        return lo


def scene(V):
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(np.arange(len(V), dtype=np.uint32).reshape(-1, 3)))
    return s


def render(tool, V, C, eye, target, up, f, w=760, h=620):
    fw = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(fw, up)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(fw, x), fw], 1)
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d = np.stack([(u - w / 2) / f, (v - h / 2) / f, np.ones_like(u)], -1) @ R.T
    r = np.concatenate([np.broadcast_to(eye, d.shape), d], -1).astype(np.float32)
    grip = scene(V)
    A, B = tool.cast(r), grip.cast_rays(o3d.core.Tensor(r))
    ta, tb = A["t_hit"].numpy(), B["t_hit"].numpy()
    tp = np.where(d[..., 2] < -1e-6, -eye[2] / np.minimum(d[..., 2], -1e-6), np.inf)                    # la mesa, en z = 0
    t = np.minimum(np.minimum(ta, tb), tp)
    img, n = np.full((h, w, 3), 250.0), np.zeros((h, w, 3))
    k = np.isfinite(tp) & (tp <= t)
    img[k], n[k] = (226, 230, 230), (0, 0, 1)
    k = np.isfinite(ta) & (ta <= t)
    tri, bc = A["primitive_ids"].numpy()[k], A["primitive_uvs"].numpy()[k]
    uv = tool.uv[tri]
    uv = uv[:, 0] * (1 - bc.sum(1))[:, None] + uv[:, 1] * bc[:, :1] + uv[:, 2] * bc[:, 1:]
    m = tool.tex.shape[0]
    img[k], n[k] = tool.tex[np.clip((m - uv[:, 1] * m).astype(int), 0, m - 1), np.clip((uv[:, 0] * m).astype(int), 0, m - 1)], A["primitive_normals"].numpy()[k]
    k = np.isfinite(tb) & (tb <= t)
    img[k], n[k] = C[B["primitive_ids"].numpy()[k]], B["primitive_normals"].numpy()[k]
    hit = np.isfinite(t)
    n = np.where((n * d).sum(-1, keepdims=True) > 0, -n, n)
    X = eye + d * np.where(hit, t, 0)[..., None] + n * 0.0006
    s = np.concatenate([X, np.broadcast_to(SUN, X.shape)], -1).astype(np.float32)
    dark = np.isfinite(tool.cast(s)["t_hit"].numpy()) | np.isfinite(grip.cast_rays(o3d.core.Tensor(s))["t_hit"].numpy())
    shade = 0.62 + 0.38 * np.clip((n * SUN).sum(-1), 0, 1) * np.where(dark, 0.25, 1.0)
    img[hit] = (img * shade[..., None])[hit]
    return img.clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("--garra", type=Path, default=Path("/xd"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tool = Model(a.carpeta / "visual.obj", 0, a.carpeta / "textura.png")
    g = json.loads((a.carpeta / "refinado.json").read_text())["punto_de_sujecion"]
    F, p = rot(g["quat_wxyz"]), np.array(g["centro"])
    R = np.stack([F[:, 1], F[:, 0], -F[:, 2]], 1)                            # brida: x = cámara (hacia las hojas), y = cierre, z = avance
    o = p - TOOL * R[:, 2]
    flat = R[2, 2] < -0.98
    if flat:
        o[2] = max(o[2], FLANGE_MIN)
    grip = Gripper(a.garra)
    th = grip.theta_for(g["ancho_m"])
    place = lambda V: (V + [0, 0, MOUNT]) @ R.T + o
    lo, hi = tool.P.min(0), tool.P.max(0)
    c, size = (lo + hi) / 2, float(max(hi - lo))
    V, C = grip.at(th, ("left_finger", "right_finger"))
    front = np.array([F[0, 1], F[1, 1], 0.0]) if flat else np.array([-1.0, 0, 0])
    front /= np.linalg.norm(front)
    top = render(tool, place(V), C, np.array([c[0], c[1], hi[2] + 1.0]), np.array([c[0], c[1], hi[2]]), front, 560 / (size + 0.05) * (1.0 if flat else 0.95))
    V, C = grip.at(th, G.LINKS)
    side = np.cross(front, [0, 0, 1.0])
    if flat:
        eye, tgt, f = p + 0.50 * side - 0.36 * front + np.array([0, 0, 0.30]), (p + c) / 2 + np.array([0, 0, 0.055]), 1050
    else:
        eye, tgt, f = np.array([p[0] + 0.02, -0.85, 0.24]), np.array([p[0] + 0.02, 0.0, 0.145]), 1330
    lat = render(tool, place(V), C, eye, tgt, np.array([0, 0, 1.0]), f)
    cv2.imwrite(str(a.out), np.hstack([top, lat]))
    print(f"{a.carpeta}: abertura {1000 * g['ancho_m']:.0f} mm, ángulo de la garra {th:.2f} rad")


if __name__ == "__main__":
    main()
