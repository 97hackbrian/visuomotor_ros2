#!/usr/bin/env python3
"""Superficie del gripper xArm G1 (AG1011) para sacarlo de las nubes de puntos de la cámara de la muñeca.

La cinemática y las mallas salen del paquete oficial ``xarm_description`` (el mismo que importó la simulación):
``urdf/gripper/xarm_gripper.urdf.xacro`` (orígenes y ejes de las juntas, con números literales) y
``meshes/gripper/xarm/*.stl``. Las seis juntas siguen a ``drive_joint`` con multiplicador 1 (0 = abierto, 0,85 = cerrado).

``GripperSurface(desc_dir, spacing_m).points(theta)`` devuelve puntos de la superficie (m) en el marco de
``xarm_gripper_base_link`` para el ángulo ``theta`` de ``drive_joint``. Un punto de la nube está "en la garra" si queda a
menos de un margen de esa superficie (la cámara ve superficies: no hace falta saber qué hay adentro). Así la herramienta
entre los dedos solo pierde la franja del margen junto a las almohadillas, no el espacio entre ellos.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

LINKS = ("base_link", "left_outer_knuckle", "left_finger", "left_inner_knuckle",
         "right_outer_knuckle", "right_finger", "right_inner_knuckle")


def find_description(candidates) -> Path:
    """Carpeta ``share/xarm_description``: la del entorno de ROS si está, si no la primera candidata que exista."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("xarm_description"))
    except Exception:  # noqa: BLE001 - sin ROS o sin el paquete: se buscan las candidatas
        pass
    for c in candidates:
        if (Path(c) / "urdf/gripper/xarm_gripper.urdf.xacro").is_file():
            return Path(c)
    raise FileNotFoundError(f"no encuentro xarm_description en {list(candidates)}")


def read_stl(path: Path) -> np.ndarray:
    """Triángulos (N, 3, 3) de un STL binario o ASCII."""
    raw = path.read_bytes()
    if raw[:5] == b"solid" and b"facet" in raw[:512]:
        v = np.array(re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", raw), dtype=np.float64)
        return v.reshape(-1, 3, 3)
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    rec = np.frombuffer(raw, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
    return rec["v"].astype(np.float64)


def sample_surface(tri: np.ndarray, spacing: float, seed: int = 0) -> np.ndarray:
    """Puntos sobre los triángulos, uno cada ``spacing``² de área (al menos los vértices), deterministas."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.random.default_rng(seed).poisson(area / spacing ** 2)
    idx = np.repeat(np.arange(len(tri)), n)
    r1, r2 = np.random.default_rng(seed + 1).random((2, len(idx)))
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * a[idx] + (s * (1 - r2))[:, None] * b[idx] + (s * r2)[:, None] * c[idx]
    return np.concatenate([pts, tri.reshape(-1, 3)])


def _rot_axis(axis, theta) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * kx + (1 - np.cos(theta)) * kx @ kx


def _rpy(r, p, y) -> np.ndarray:
    return _rot_axis((0, 0, 1), y) @ _rot_axis((0, 1, 0), p) @ _rot_axis((1, 0, 0), r)


def read_chain(xacro: Path) -> dict:
    """Juntas del gripper del xacro oficial: {hijo: (padre, origen 4x4, eje)}; solo las juntas con números literales."""
    root = ET.fromstring(re.sub(r"\$\{prefix\}", "", xacro.read_text()))
    chain = {}
    for j in root.iter():
        if not j.tag.endswith("joint") or j.get("type") not in ("revolute", "continuous"):
            continue
        o, ax = j.find("origin"), j.find("axis")
        t = np.eye(4)
        t[:3, 3] = [float(x) for x in o.get("xyz").split()]
        t[:3, :3] = _rpy(*[float(x) for x in o.get("rpy", "0 0 0").split()])
        parent, child = j.find("parent").get("link"), j.find("child").get("link")
        chain[child.replace("xarm_gripper_", "")] = (parent.replace("xarm_gripper_", ""), t, [float(x) for x in ax.get("xyz").split()])
    missing = set(LINKS[1:]) - set(chain)
    if missing:
        raise RuntimeError(f"{xacro}: faltan las juntas de {sorted(missing)}")
    return chain


class GripperSurface:
    def __init__(self, desc_dir: Path, spacing_m: float, seed: int = 0):
        desc_dir = Path(desc_dir)
        self.chain = read_chain(desc_dir / "urdf/gripper/xarm_gripper.urdf.xacro")
        self.local = {ln: sample_surface(read_stl(desc_dir / f"meshes/gripper/xarm/{ln}.stl"), spacing_m, seed + i)
                      for i, ln in enumerate(LINKS)}

    def link_poses(self, theta: float) -> dict:
        poses = {"base_link": np.eye(4)}

        def pose(ln):
            if ln not in poses:
                parent, t, axis = self.chain[ln]
                r = np.eye(4)
                r[:3, :3] = _rot_axis(axis, theta)
                poses[ln] = pose(parent) @ t @ r
            return poses[ln]
        for ln in LINKS:
            pose(ln)
        return poses

    def points(self, theta: float) -> np.ndarray:
        """Superficie (M, 3) en el marco de xarm_gripper_base_link para ``drive_joint = theta``."""
        poses = self.link_poses(theta)
        return np.concatenate([self.local[ln] @ poses[ln][:3, :3].T + poses[ln][:3, 3] for ln in LINKS])
