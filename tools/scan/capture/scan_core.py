"""Núcleo del escaneo con la D435i: sin ROS, sin ventana. Lo usan el programa de captura en vivo y sus pruebas con --replay.

Marcos: el del tablero ChArUco (OpenCV: x a lo largo, y hacia abajo en la imagen del tablero, z hacia DENTRO del tablero, así
que lo que sobresale tiene z < 0). Poses ``T_board_cam`` = cámara (OpenCV) -> tablero, 4 x 4, metros.
Profundidad: metros en float32 (0 = hueco), alineada al color y reducida a la resolución de profundidad con los intrínsecos
escalados (``scale_intrinsics``).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------------------------------------------- cámara


def K_of(k: dict) -> np.ndarray:
    return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])


def scale_intrinsics(k: dict, w: int, h: int) -> dict:
    """Intrínsecos de una imagen redimensionada (centro de píxel en +0,5)."""
    sx, sy = w / k["w"], h / k["h"]
    return dict(w=w, h=h, fx=k["fx"] * sx, fy=k["fy"] * sy, cx=(k["cx"] + 0.5) * sx - 0.5, cy=(k["cy"] + 0.5) * sy - 0.5)


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Ra.T @ Rb) - 1) / 2))))


# ---------------------------------------------------------------------------------------------------------------- tablero


@dataclass
class Board:
    """Tablero ChArUco de ``charuco_board.yaml`` (las medidas deben estar medidas: ``measured: true``)."""
    squares_x: int = 9
    squares_y: int = 7
    square: float = 0.036
    marker: float = 0.027
    dictionary: str = "DICT_5X5_100"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Board":
        import yaml
        c = yaml.safe_load(Path(path).read_text())["charuco_board"]
        if not c.get("measured"):
            raise ValueError(f"{path}: el tablero no está medido (measured: false)")
        return cls(c["squares_x"], c["squares_y"], c["square_length_m"], c["marker_length_m"], c["dictionary"])

    def __post_init__(self):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        self.cv = cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square, self.marker, d)
        self.detector = cv2.aruco.CharucoDetector(self.cv)
        self.corners3d = self.cv.getChessboardCorners()
        self.markers3d = {int(i): np.array(p, np.float64).reshape(4, 3) for i, p in zip(self.cv.getIds().ravel(), self.cv.getObjPoints())}
        self.center = np.array([self.squares_x * self.square / 2, self.squares_y * self.square / 2, 0.0])
        self.lens = None                                                       # (K, distorsión) reales, si hay calibración

    def use_calibration(self, path: str | Path):
        """Mapa real de la hoja (ondas e impresión) y lente medidos con board_fit.py."""
        import json
        c = json.loads(Path(path).read_text())
        P, n = np.array(c["puntos_m"], np.float64), len(self.corners3d)
        self.corners3d = P[:n]
        self.markers3d = {i: P[n + 4 * i:n + 4 * i + 4] for i in self.markers3d}
        self.lens = (np.array(c["K"], np.float64), np.array(c["D"], np.float64))

    def pose(self, gray: np.ndarray, K: np.ndarray, min_markers: int = 4, at: np.ndarray | None = None, noise_px: float = 0.5):
        """-> (T_board_cam, puntos usados, error de reproyección en px, desviación esperada en ``at`` en m) o (None, 0, inf, inf).

        Usa las esquinas del tablero y las de los marcadores que se ven enteros. Las del tablero solas no alcanzan: cada una pide
        libres sus dos marcadores vecinos y, con la herramienta encima, desde arriba casi nunca quedan 12. Un marcador tapado a
        medias puede dar esquinas falsas: se descartan los puntos que no concuerdan con el resto. Con pocos marcadores, todos a un
        lado, la reproyección sale bien y la pose no: por eso se devuelve cuánto puede correrse el punto ``at`` (el centro de la
        herramienta) con ``noise_px`` de ruido por esquina."""
        K, D = self.lens or (K, None)
        cc, ci, mc, mi = self.detector.detectBoard(gray)
        ids = [] if mi is None else [(k, int(i)) for k, i in enumerate(mi.ravel()) if int(i) in self.markers3d]
        if len(ids) < min_markers:
            return None, 0, math.inf, math.inf
        q = np.concatenate([mc[k].reshape(4, 1, 2) for k, _ in ids]).astype(np.float32)
        q = cv2.cornerSubPix(gray, q, (4, 4), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        img, obj = [q.reshape(-1, 2)], [np.concatenate([self.markers3d[i] for _, i in ids])]
        if ci is not None:
            img.append(cc.reshape(-1, 2))
            obj.append(self.corners3d[ci.ravel()])
        img, obj = np.concatenate(img).astype(np.float64), np.concatenate(obj).astype(np.float64)
        keep = np.ones(len(img), bool)
        for _ in range(4):
            ok, rv, tv = cv2.solvePnP(obj[keep], img[keep], K, D, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                return None, 0, math.inf, math.inf
            e = np.linalg.norm(cv2.projectPoints(obj, rv, tv, K, D)[0].reshape(-1, 2) - img, axis=1)
            new = e < max(1.0, 3.0 * float(np.median(e[keep])))
            if new.sum() < 0.7 * len(img) or (new == keep).all():
                break
            keep = new
        err = float(np.sqrt(np.mean(e[keep] ** 2)))
        R, _ = cv2.Rodrigues(rv)
        Tcb = np.eye(4)
        Tcb[:3, :3], Tcb[:3, 3] = R, tv.ravel()
        J = cv2.projectPoints(obj[keep], rv, tv, K, D)[1][:, :6]
        X = (self.center if at is None else at).reshape(1, 3).astype(np.float64)
        D = np.zeros((3, 6))                                                       # cuánto mueve a ``at`` cada parámetro de la pose
        for i in range(3):
            d = np.zeros((3, 1))
            d[i] = 1e-6
            D[:, i] = ((cv2.Rodrigues(rv + d)[0] - R) @ X.T).ravel() / 1e-6
        D[:, 3:] = np.eye(3)
        try:
            sigma = noise_px * math.sqrt(np.linalg.eigvalsh(D @ np.linalg.inv(J.T @ J) @ D.T).max())
        except np.linalg.LinAlgError:
            sigma = math.inf
        return np.linalg.inv(Tcb), int(keep.sum()), err, sigma


# ----------------------------------------------------------------------------------------------- escala de la profundidad


class DepthScaleEstimator:
    """Factor y desplazamiento de la profundidad contra el plano del tablero: z_medida = a * z_real + b.

    En cada toma se compara la profundidad de los píxeles del tablero (fuera de la zona de la herramienta) con la del plano
    que dan las poses del ChArUco. Se acumula y se ajusta por mínimos cuadrados con rechazo iterativo de lo que no es plano.
    La corrección se aplica al usar la profundidad (``correct``); el crudo no se toca."""

    def __init__(self, max_points_per_frame: int = 4000, seed: int = 0):
        self.zm, self.zr = [], []
        self.n = max_points_per_frame
        self.rng = np.random.default_rng(seed)
        self.a, self.b = 1.0, 0.0
        self.height = None                                                       # (x, y, z[x, y]) de la hoja, si se midió su forma

    def add(self, depth_m: np.ndarray, K: np.ndarray, T_board_cam: np.ndarray, size_xy: tuple, exclude_xy: tuple | None = None):
        h, w = depth_m.shape
        v, u = np.nonzero(depth_m > 0)
        if len(u) == 0:
            return
        k = self.rng.choice(len(u), min(len(u), 4 * self.n), replace=False)
        u, v = u[k], v[k]
        rays = np.linalg.inv(K) @ np.vstack([u, v, np.ones_like(u)])            # z = 1 en cámara
        R, t = T_board_cam[:3, :3], T_board_cam[:3, 3]
        rb = R @ rays                                                            # rayo en el marco del tablero
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -t[2] / rb[2]                                                    # corte con z_tablero = 0 -> z_cámara = s
            p = t[:, None] + rb * s
            if self.height is not None:                                          # corte con la hoja ondulada
                gx, gy, gz = self.height
                ix = np.clip((np.nan_to_num(p[0]) - gx[0]) / (gx[1] - gx[0]), 0, len(gx) - 1).round().astype(int)
                iy = np.clip((np.nan_to_num(p[1]) - gy[0]) / (gy[1] - gy[0]), 0, len(gy) - 1).round().astype(int)
                s = (gz[ix, iy] - t[2]) / rb[2]
                p = t[:, None] + rb * s
        ok = (s > 0.05) & (s < 2.0)
        if exclude_xy is not None:                                               # fuera de la zona de la herramienta
            (x0, y0), (x1, y1) = exclude_xy
            ok &= ~((p[0] > x0) & (p[0] < x1) & (p[1] > y0) & (p[1] < y1))
        ok &= (p[0] > 0) & (p[1] > 0) & (p[0] < size_xy[0]) & (p[1] < size_xy[1])  # dentro del patrón (no la mesa de alrededor)
        z = depth_m[v, u]
        ok &= np.abs(z - s) < 0.03                                               # tolera un 7 % de escala a 40 cm
        idx = np.nonzero(ok)[0][: self.n]
        self.zm.append(z[idx])
        self.zr.append(s[idx])

    def fit(self) -> dict:
        if not self.zm:
            return {"factor": 1.0, "desplazamiento_m": 0.0, "puntos": 0}
        zm, zr = np.concatenate(self.zm), np.concatenate(self.zr)
        keep = np.ones(len(zm), bool)
        for _ in range(4):
            A = np.vstack([zr[keep], np.ones(keep.sum())]).T
            (a, b), *_ = np.linalg.lstsq(A, zm[keep], rcond=None)
            r = zm - (a * zr + b)
            sig = 1.4826 * np.median(np.abs(r[keep])) + 1e-6
            keep = np.abs(r) < 3 * sig
        self.a, self.b = float(a), float(b)
        return {"factor": self.a, "desplazamiento_m": self.b, "puntos": int(keep.sum()),
                "rango_z_m": [float(zr[keep].min()), float(zr[keep].max())], "residuo_mm": float(1000 * sig)}

    def correct(self, depth_m: np.ndarray) -> np.ndarray:
        out = (depth_m - self.b) / self.a
        out[depth_m <= 0] = 0
        return out.astype(np.float32)


# ------------------------------------------------------------------------------------------------------ calidad y tomas


def to_factory(px, lens, K) -> np.ndarray:
    """Píxeles de la foto (lente real) -> los que tendrían con los intrínsecos ``K`` de fábrica, sin distorsión: los de la profundidad alineada."""
    px = np.asarray(px, np.float64).reshape(-1, 2)
    return px if lens is None else cv2.undistortPoints(px.reshape(-1, 1, 2), lens[0], lens[1], P=K).reshape(-1, 2)


def sharpness(gray: np.ndarray) -> float:
    g = cv2.resize(gray, (640, 360), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


@dataclass
class KeyframePolicy:
    dist_min: float = 0.28
    dist_max: float = 0.40
    min_corners: int = 12                  # puntos del tablero (esquinas y marcadores enteros)
    max_reproj_px: float = 1.0
    max_sigma_m: float = 0.0006            # precisión esperada de la pose en la herramienta
    max_speed_m_s: float = 0.03            # casi quieta: obturador rodante y color/profundidad en instantes distintos
    max_rot_deg_s: float = 8.0
    max_stamp_offset_s: float = 0.020      # desfase entre los sellos del color y de la profundidad
    sharp_ratio: float = 0.6               # nitidez >= 0,6 x la mediana de la sesión
    min_trans_m: float = 0.010             # antes 2 cm y 5 grados: pedía moverse demasiado entre foto y foto (usuario, 2026-12-30)
    min_rot_deg: float = 2.5


@dataclass
class FrameCheck:
    ok: bool
    reasons: list = field(default_factory=list)
    dist: float = math.nan
    speed: float = math.nan
    rot_speed: float = math.nan
    sharp: float = math.nan


class KeyframeSelector:
    def __init__(self, policy: KeyframePolicy, target_board: np.ndarray):
        self.p, self.target = policy, target_board
        self.prev = None                                                       # (t, T)
        self.keys: list[np.ndarray] = []
        self.sharp_hist: list[float] = []

    def check(self, t: float, T: np.ndarray | None, n_corners: int, reproj: float, sigma_m: float, gray: np.ndarray,
              stamp_offset_s: float = 0.0) -> FrameCheck:
        p, r = self.p, []
        sh = sharpness(gray)
        self.sharp_hist = (self.sharp_hist + [sh])[-300:]
        if T is None:
            self.prev = None
            return FrameCheck(False, ["sin tablero"], sharp=sh)
        d = float(np.linalg.norm(T[:3, 3] - self.target))
        sp = rs = math.nan
        if self.prev is not None and t > self.prev[0]:
            dt = t - self.prev[0]
            sp = float(np.linalg.norm(T[:3, 3] - self.prev[1][:3, 3]) / dt)
            rs = rot_angle_deg(T[:3, :3], self.prev[1][:3, :3]) / dt
        self.prev = (t, T)
        if n_corners < p.min_corners or reproj > p.max_reproj_px or sigma_m > p.max_sigma_m:
            r.append("tablero mal visto")
        if d < p.dist_min:
            r.append("muy cerca")
        if d > p.dist_max:
            r.append("muy lejos")
        if not (sp <= p.max_speed_m_s and rs <= p.max_rot_deg_s):
            r.append("moviendo")
        if abs(stamp_offset_s) > p.max_stamp_offset_s:
            r.append("color y profundidad desfasados")
        if len(self.sharp_hist) >= 10 and sh < p.sharp_ratio * float(np.median(self.sharp_hist)):
            r.append("borrosa")
        return FrameCheck(not r, r, d, sp, rs, sh)

    def is_new(self, T: np.ndarray) -> bool:
        for K in self.keys:
            if (np.linalg.norm(K[:3, 3] - T[:3, 3]) < self.p.min_trans_m
                    and rot_angle_deg(K[:3, :3], T[:3, :3]) < self.p.min_rot_deg):
                return False
        return True

    def add(self, T: np.ndarray):
        self.keys.append(T)


# ------------------------------------------------------------------------------------------------------------ cobertura


class Coverage:
    """Semiesfera sobre la herramienta: acimut x elevación de la cámara, contada en tomas clave. Cuanto más alto el anillo, menos sectores:
    desde arriba la cámara casi no se desplaza al dar la vuelta."""

    def __init__(self, center: np.ndarray, sectors=(12, 12, 8, 4), elev_edges=(10, 30, 50, 70, 90)):
        self.c, self.sectors, self.edges = center, sectors, np.array(elev_edges, float)
        self.count = [[0] * n for n in sectors]

    def add(self, T: np.ndarray):
        v = T[:3, 3] - self.c
        v = np.array([v[0], v[1], -v[2]])                                       # z hacia arriba
        el = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
        az = (math.degrees(math.atan2(v[1], v[0])) + 360) % 360
        i = int(np.searchsorted(self.edges, el)) - 1
        if 0 <= i < len(self.sectors):
            self.count[i][int(az // (360 / self.sectors[i])) % self.sectors[i]] += 1

    def fraction(self, min_count: int = 2) -> float:
        cells = [n for ring in self.count for n in ring]
        return float(np.mean([n >= min_count for n in cells]))

    def image(self, size: int = 260) -> np.ndarray:
        img = np.full((size, size, 3), 30, np.uint8)
        c, R, ne = size // 2, size // 2 - 8, len(self.sectors)
        for i, ring in enumerate(self.count):                                   # anillo exterior = elevación baja
            r0, r1 = R * (ne - i) / ne, R * (ne - i - 1) / ne
            for j, n in enumerate(ring):
                col = (60, 60, 60) if n == 0 else ((0, 170, 255) if n < 2 else (0, 200, 0))
                a0, a1 = 360 * j / len(ring), 360 * (j + 1) / len(ring)
                steps = np.radians(np.linspace(a0, a1, 24))
                pts = [(c + r0 * math.cos(a), c - r0 * math.sin(a)) for a in steps] + [(c + r1 * math.cos(a), c - r1 * math.sin(a)) for a in steps[::-1]]
                cv2.fillPoly(img, [np.int32(pts)], col)
                cv2.polylines(img, [np.int32(pts)], True, (20, 20, 20), 1)
        cv2.putText(img, f"{100 * self.fraction():.0f} %", (c - 30, c + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return img


# -------------------------------------------------------------------------------------------------------------- TSDF


class LiveTSDF:
    """TSDF de Open3D (VoxelBlockGrid) en la GPU si hay CUDA, si no en la CPU. Solo integra lo que cae en ``roi`` (marco del
    tablero): así el mantel y lo que rodea al tablero no gastan memoria."""

    def __init__(self, voxel: float = 0.001, roi=((-0.05, -0.05, -0.20), (0.40, 0.30, 0.005)), device: str = "auto",
                 block_count: int = 40000):
        import open3d as o3d
        self.o3d = o3d
        if device == "auto":
            device = "CUDA:0" if o3d.core.cuda.is_available() else "CPU:0"
        self.dev = o3d.core.Device(device)
        self.voxel, self.trunc_mult = voxel, 4.0                     # truncamiento = 4 vóxeles
        self.roi = (np.array(roi[0]), np.array(roi[1]))
        self.vbg = o3d.t.geometry.VoxelBlockGrid(attr_names=("tsdf", "weight", "color"),
                                                 attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
                                                 attr_channels=((1), (1), (3)), voxel_size=voxel, block_resolution=16,
                                                 block_count=block_count, device=self.dev)
        self.frames = 0

    def mask_roi(self, depth_m: np.ndarray, K: np.ndarray, T_board_cam: np.ndarray) -> np.ndarray:
        h, w = depth_m.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth_m
        x = (u - K[0, 2]) / K[0, 0] * z
        y = (v - K[1, 2]) / K[1, 1] * z
        R, t = T_board_cam[:3, :3], T_board_cam[:3, 3]
        P = np.einsum("ij,jhw->ihw", R, np.stack([x, y, z])) + t[:, None, None]
        lo, hi = self.roi
        inside = np.all((P > lo[:, None, None]) & (P < hi[:, None, None]), axis=0)
        out = depth_m.copy()
        out[~inside] = 0
        return out

    def integrate(self, depth_m: np.ndarray, color_rgb: np.ndarray, K: np.ndarray, T_board_cam: np.ndarray, depth_max=0.6):
        o3d = self.o3d
        d = self.mask_roi(depth_m, K, T_board_cam)
        dt = o3d.t.geometry.Image(np.ascontiguousarray(d.astype(np.float32))).to(self.dev)
        ct = o3d.t.geometry.Image(np.ascontiguousarray(color_rgb.astype(np.float32) / 255.0)).to(self.dev)
        Kt = o3d.core.Tensor(K, o3d.core.Dtype.Float64)
        ext = o3d.core.Tensor(np.linalg.inv(T_board_cam), o3d.core.Dtype.Float64)          # tablero -> cámara
        blocks = self.vbg.compute_unique_block_coordinates(dt, Kt, ext, 1.0, depth_max, self.trunc_mult)
        self.vbg.integrate(blocks, dt, ct, Kt, Kt, ext, 1.0, depth_max, self.trunc_mult)
        self.frames += 1

    def point_cloud(self) -> tuple[np.ndarray, np.ndarray]:
        if self.frames == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        pc = self.vbg.extract_point_cloud(3.0)
        if pc.is_empty():
            return np.zeros((0, 3)), np.zeros((0, 3))
        p = pc.point.positions.cpu().numpy()
        c = pc.point.colors.cpu().numpy() if "colors" in pc.point else np.full_like(p, 0.7)
        return p, c

    def mesh(self):
        if self.frames == 0:
            return self.o3d.geometry.TriangleMesh()
        return self.vbg.extract_triangle_mesh(3.0).to_legacy()


def render_points(P: np.ndarray, C: np.ndarray, T_board_cam: np.ndarray, K: np.ndarray, w: int, h: int) -> np.ndarray:
    """Vista rápida de la nube de la TSDF (z-buffer por punto, sin malla)."""
    img = np.full((h, w, 3), 25, np.uint8)
    if len(P) == 0:
        return img
    Tcb = np.linalg.inv(T_board_cam)
    pc = P @ Tcb[:3, :3].T + Tcb[:3, 3]
    ok = pc[:, 2] > 0.02
    pc, col = pc[ok], C[ok]
    uv = pc[:, :2] / pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    u, v, z, col = u[ok], v[ok], pc[ok, 2], col[ok]
    order = np.argsort(-z)                                                       # los cercanos se pintan al final
    u, v, col = u[order], v[order], (np.clip(col[order], 0, 1) * 255).astype(np.uint8)[:, ::-1]
    for du in (0, 1):
        for dv in (0, 1):
            img[v + dv, u + du] = col
    return img


def look_at(eye: np.ndarray, target: np.ndarray, up=np.array([0, 0, -1.0])) -> np.ndarray:
    """Pose de cámara OpenCV (cámara -> tablero) mirando a ``target``; ``up`` en el marco del tablero (z hacia dentro)."""
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.cross(f, np.array([0, 1.0, 0]))
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = r, d, f, eye
    return T


# -------------------------------------------------------------------------------------------------- punto de sujeción


def lift_pixel(u: float, v: float, depth_m: np.ndarray, K: np.ndarray, T_board_cam: np.ndarray, win: int = 3):
    """Píxel -> punto 3D en el marco del tablero (mediana de la profundidad en una ventana)."""
    h, w = depth_m.shape
    ui, vi = int(round(u)), int(round(v))
    patch = depth_m[max(vi - win, 0):vi + win + 1, max(ui - win, 0):ui + win + 1]
    z = patch[patch > 0]
    if len(z) == 0:
        return None
    z = float(np.median(z))
    pc = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    return T_board_cam[:3, :3] @ pc + T_board_cam[:3, 3]


def grasp_from_fingers(p1: np.ndarray, p2: np.ndarray, max_opening_m: float = 0.084) -> dict:
    """Dos puntos de apoyo de los dedos -> centro, eje de cierre y ancho (marco del tablero)."""
    c = (p1 + p2) / 2
    ax = p2 - p1
    width = float(np.linalg.norm(ax))
    return {"centro_m": c.tolist(), "eje_cierre": (ax / max(width, 1e-9)).tolist(), "ancho_m": width,
            "dedo_1_m": p1.tolist(), "dedo_2_m": p2.tolist(), "supera_apertura": width > max_opening_m,
            "apertura_max_m": max_opening_m}


# ---------------------------------------------------------------------------------------------------- unión de caras


@dataclass
class FacePiece:
    """Pieza de unión: un ArUco por cada lado de una placa sujeta a la herramienta en todas las pasadas.

    ``T_A_B``: marcador B -> marcador A (por defecto, B en la cara opuesta: girado 180° sobre x y a ``thickness`` por debajo).
    """
    dictionary: str = "DICT_6X6_50"
    id_a: int = 0
    id_b: int = 1
    size: float = 0.030
    thickness: float = 0.003

    def __post_init__(self):
        self.dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        prm = cv2.aruco.DetectorParameters()
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX          # sin esto las esquinas salen en píxeles enteros
        prm.cornerRefinementWinSize, prm.cornerRefinementMinAccuracy = 5, 0.01
        self.det = cv2.aruco.ArucoDetector(self.dict, prm)
        s = self.size / 2
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)   # orden de esquinas de OpenCV
        self.lens = None                                                      # como Board.lens
        self.T_A_B = np.eye(4)
        self.T_A_B[:3, :3] = np.diag([1.0, -1.0, -1.0])
        self.T_A_B[2, 3] = -self.thickness                   # z de A sale de la placa: B queda a ``thickness`` por debajo

    def detect(self, gray: np.ndarray, K: np.ndarray, depth_m: np.ndarray | None = None, Kd: np.ndarray | None = None) -> dict:
        """-> {id: T_cam_marker} de los marcadores de la pieza vistos.

        Solo con las esquinas (IPPE), un marcador de 30 mm a 30 cm da 1-6 mm de error, casi todo en profundidad. Con la
        profundidad (alineada, ``Kd`` sus intrínsecos) se ajusta el plano de la placa dentro del marcador y las esquinas se
        llevan a ese plano: la profundidad fija la distancia y la inclinación, y las esquinas, la posición en el plano."""
        corners, ids, _ = self.det.detectMarkers(gray)
        out = {}
        if ids is None:
            return out
        for c, i in zip(corners, ids.ravel()):
            if i not in (self.id_a, self.id_b):
                continue
            c2 = to_factory(c, self.lens, K)
            T = None
            if depth_m is not None:
                T = self._pose_with_depth(c2, K, depth_m, Kd)
            if T is None:
                ok, rv, tv = cv2.solvePnP(self.obj, c2, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                R, _ = cv2.Rodrigues(rv)
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, tv.ravel()
            out[int(i)] = T
        return out

    def _pose_with_depth(self, c: np.ndarray, K: np.ndarray, depth_m: np.ndarray, Kd: np.ndarray, min_pts: int = 80):
        sx, sy = Kd[0, 0] / K[0, 0], Kd[1, 1] / K[1, 1]
        cd = np.column_stack([(c[:, 0] - K[0, 2]) * sx + Kd[0, 2], (c[:, 1] - K[1, 2]) * sy + Kd[1, 2]])
        ctr = cd.mean(0)
        poly = ctr + 0.8 * (cd - ctr)                                          # lejos del borde (huecos y mezcla)
        mask = np.zeros(depth_m.shape, np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        v, u = np.nonzero((mask > 0) & (depth_m > 0))
        if len(u) < min_pts:
            return None
        z = depth_m[v, u]
        P = np.column_stack([(u - Kd[0, 2]) / Kd[0, 0] * z, (v - Kd[1, 2]) / Kd[1, 1] * z, z])
        keep = np.ones(len(P), bool)
        for _ in range(3):                                                     # plano robusto
            m = P[keep].mean(0)
            n = np.linalg.svd(P[keep] - m)[2][2]
            r = (P - m) @ n
            keep = np.abs(r) < max(3 * 1.4826 * np.median(np.abs(r[keep])), 2e-4)
        if keep.sum() < min_pts:
            return None
        rays = np.column_stack([(c[:, 0] - K[0, 2]) / K[0, 0], (c[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)])
        X = rays * ((m @ n) / (rays @ n))[:, None]                             # esquinas sobre el plano medido
        A, B = self.obj - self.obj.mean(0), X - X.mean(0)                      # Kabsch: modelo -> cámara
        U, _, Vt = np.linalg.svd(A.T @ B)
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, X.mean(0) - R @ self.obj.mean(0)
        return T


def average_poses(Ts: list[np.ndarray]) -> np.ndarray:
    """Promedio de poses: traslación media y rotación por el autovector principal de los cuaterniones."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(np.array([T[:3, :3] for T in Ts])).as_quat()
    q *= np.sign(q @ q[0])[:, None]
    w, v = np.linalg.eigh(q.T @ q)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(v[:, -1]).as_matrix()
    T[:3, 3] = np.median(np.array([T_[:3, 3] for T_ in Ts]), 0)
    return T


# ------------------------------------------------------------------------------------------------------------- sesión


class SessionWriter:
    """Escribe una pasada en ``out``: color PNG, profundidad uint16 (unidades de la cámara), poses y metadatos.

    Nunca reescribe: si ``out`` existe, se niega."""

    def __init__(self, out: str | Path, meta: dict):
        self.out = Path(out)
        if self.out.exists():
            raise FileExistsError(f"{self.out} ya existe: los datos crudos no se reescriben")
        for d in ("color", "depth", "depth_native"):
            (self.out / d).mkdir(parents=True)
        self.meta, self.frames, self.t0 = meta, [], time.time()

    def add(self, i: int, color_bgr: np.ndarray, depth_u16: np.ndarray, rec: dict, depth_native_u16=None):
        cv2.imwrite(str(self.out / "color" / f"{i:05d}.png"), color_bgr)
        cv2.imwrite(str(self.out / "depth" / f"{i:05d}.png"), depth_u16)
        if depth_native_u16 is not None:
            cv2.imwrite(str(self.out / "depth_native" / f"{i:05d}.png"), depth_native_u16)
        self.frames.append({"i": i, **rec})
        (self.out / "frames.json").write_text(json.dumps(self.frames))              # si el programa se corta, las poses no se pierden

    def close(self, extra: dict | None = None):
        import hashlib
        meta = {**self.meta, **(extra or {}), "tomas": len(self.frames), "duracion_s": round(time.time() - self.t0, 1)}
        (self.out / "frames.json").write_text(json.dumps(self.frames, indent=1))
        (self.out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        lines = []
        for p in sorted(self.out.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(self.out)}\n")
        (self.out / "SHA256SUMS").write_text("".join(lines))
        return meta
