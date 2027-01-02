"""A demonstration seen from a little off its way, and the way back to it.

The demonstrations of the simulated expert are perfect: a policy that learns only from them never sees what to do when the arm is a few millimetres to one side, and when that happens it goes on as if nothing had
(``tools/sim/celda_xarm5/offset_probe.py``, 2027-01-02). Nothing has to be recorded again to show it: with the depth of each picture it can be seen as from a camera moved a little, and the right answer is known,
which is to go back to the way of the demonstration and only then close the gripper. For a camera on the wrist this is the idea of SPARTN (Zhou et al., CVPR 2023), with the depth instead of a NeRF.

* :func:`shift_view`: the picture from the moved camera. Each pixel moves as its depth says; the gripper travels with the camera and stays in place.
* :class:`Recovery`: how often and how far, and :func:`way_back`: the states and the orders of a demonstration that starts off its way.

It imports neither ROS nor torch. Camera axes: x to the right, y down, z ahead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from visuomotor_core.utils.rotations import canonicalize, quat_multiply, quat_rotate


NEAREST_M = 0.16            # nearer than this the camera measures nothing (17 cm)


def _cv2():
    """OpenCV with one thread: each loading process would otherwise open as many as the computer has, and eight of them would fight for it."""
    import cv2
    if cv2.getNumThreads() > 1:
        cv2.setNumThreads(1)
    return cv2


@dataclass
class Recovery:
    """Offsets of the arm (flange and camera together), uniform up to these limits at the tool and a bit more further away."""

    p: float = 0.5                  # share of the samples that start off the way
    decoy_p: float = 0.3            # of the rest, share whose picture is moved and moved back: the marks that this leaves must not give away that there is something to correct
    side_m: float = 0.015           # to the side and along the tool
    nearer_m: float = 0.010         # towards the tool: too low (it has to go up)
    farther_m: float = 0.015        # away from it: too high
    turn_deg: float = 8.0           # around the axis of the gripper
    per_metre: float = 0.10         # more room the further it is from the tool: metres per metre left...
    most_m: float = 0.030           # ...up to this
    back_m_s: float = 0.06          # how fast it goes back to the way
    back_rad_s: float = 0.5
    settle: int = 6                 # pictures at rest between being back and closing the gripper

    def draw(self, rng: np.random.Generator, left_m: float):
        """(offset in the axes of the camera (3,), turn in radians) for a moment with ``left_m`` metres to go."""
        room = lambda m: min(m + self.per_metre * left_m, max(self.most_m, m))  # noqa: E731
        x, y = rng.uniform(-1, 1, 2) * room(self.side_m)
        z = rng.uniform(-room(self.farther_m), room(self.nearer_m))
        return np.array([x, y, z]), math.radians(self.turn_deg) * rng.uniform(-1, 1)


def travels_with_camera(depth_mm: np.ndarray) -> np.ndarray:
    """Pixels (H, W) that show the gripper: those without depth, because it is too near, or with the same one in every picture of ``depth_mm`` (n, H, W) although the arm moves between them."""
    cv2 = _cv2()
    d = depth_mm.astype(np.int32)
    same = (d == 0).all(0) | ((d > 0).all(0) & (d.max(0) - d.min(0) <= 3))
    return cv2.dilate(same.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


_OUTSIDE: dict = {}


def _nearest_outside(mask: np.ndarray):
    """For each pixel of ``mask``, the nearest one outside it: (flat indices of the pixels, flat indices of what is put there). The gripper hides what is behind it: a handle goes on below it instead of ending."""
    key = mask.tobytes()
    if key not in _OUTSIDE:
        from scipy.ndimage import distance_transform_edt
        if len(_OUTSIDE) > 8:
            _OUTSIDE.clear()
        r, c = distance_transform_edt(mask, return_distances=False, return_indices=True)
        inside = np.flatnonzero(mask)
        _OUTSIDE[key] = (inside, (r * mask.shape[1] + c).reshape(-1)[inside])
    return _OUTSIDE[key]


def rigid(offset, turn: float = 0.0) -> np.ndarray:
    """4 x 4: a turn around z and then an offset."""
    c, s = math.cos(turn), math.sin(turn)
    t = np.eye(4)
    t[:2, :2] = [[c, -s], [s, c]]
    t[:3, 3] = offset
    return t


_RAYS: dict = {}


def _rays(h: int, w: int, K, step: int):
    """Direction of each pixel (one of every ``step``, at the centre of its block), once per size and camera."""
    key = (h, w, step, *K)
    if key not in _RAYS:
        v, u = np.mgrid[:h // step, :w // step].astype(np.float32) * step + (step - 1) / 2
        _RAYS[key] = (u, v, (u - K[2]) / K[0], (v - K[3]) / K[1])
    return _RAYS[key]


def shift_view(image: np.ndarray, depth_m: np.ndarray, K, cam: np.ndarray, gripper: np.ndarray, step: int = 2):
    """The picture (H, W, 3) from a camera whose pose in the frame of the real one is ``cam`` (4 x 4). Returns it with its depth. ``K``: fx, fy, cx, cy. Without depth, outside the gripper, is what is nearer
    than the camera can measure: it is taken at 16 cm. Where each pixel comes from is solved in one of every ``step`` pixels and filled in between, which costs a quarter and leaves softer edges."""
    cv2 = _cv2()
    K = tuple(float(k) for k in K)
    fx, fy, cx, cy = K
    h, w = depth_m.shape
    u, v, rx, ry = _rays(h, w, K, step)
    hidden, seen = _nearest_outside(gripper)
    scene, z = image.copy(), np.where(depth_m > 0, depth_m, NEAREST_M).astype(np.float32)
    scene.reshape(-1, 3)[hidden], z.reshape(-1)[hidden] = image.reshape(-1, 3)[seen], z.reshape(-1)[seen]
    R, t, back = cam[:3, :3].astype(np.float32), cam[:3, 3].astype(np.float32), np.linalg.inv(cam).astype(np.float32)
    zn, su, sv = z[step // 2::step, step // 2::step].copy(), u, v
    for _ in range(4):                                       # which pixel of the real picture lands on each pixel of the moved one
        px, py = rx * zn, ry * zn
        ox, oy, oz = (R[i, 0] * px + R[i, 1] * py + R[i, 2] * zn + t[i] for i in range(3))
        oz = np.maximum(oz, 1e-3)
        su, sv = cx + fx * ox / oz, cy + fy * oy / oz
        zs = cv2.remap(z, su, sv, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        zn = np.maximum(back[2, 0] * (su - cx) / fx * zs + back[2, 1] * (sv - cy) / fy * zs + back[2, 2] * zs + back[2, 3], 1e-3)
    if step > 1:                                             # how far each pixel comes from changes slowly: it is that, and not the place, what is filled in
        du, dv, zn = (cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR) for x in (su - u, sv - v, zn))
        u, v, *_ = _rays(h, w, K, 1)
        su, sv = u + du, v + dv
    moved = cv2.remap(scene, su, sv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    zn = np.ascontiguousarray(zn, dtype=np.float32)
    moved.reshape(-1, 3)[hidden], zn.reshape(-1)[hidden] = image.reshape(-1, 3)[hidden], depth_m.reshape(-1)[hidden]
    return moved, zn


def decoy(image, depth_m, K, cam, gripper):
    """The picture moved and moved back: the same view, with the marks of having been moved."""
    there, z = shift_view(image, depth_m, K, cam, gripper)
    return shift_view(there, z, K, np.linalg.inv(cam), gripper)[0]


def turned(q, turn):
    """Quaternions [..., 4] (x, y, z, w) turned ``turn`` [...] radians around their own z."""
    half = 0.5 * np.asarray(turn, dtype=np.float64)
    return quat_multiply(np.asarray(q, dtype=np.float64), np.stack([np.zeros_like(half), np.zeros_like(half), np.sin(half), np.cos(half)], -1))


def way_back(state: np.ndarray, action: np.ndarray, t: int, n_obs: int, horizon: int, close: int, offset_flange, turn: float, cfg: Recovery, q_mode: str, q_ref, fps: float = 20.0):
    """The sample of frame ``t`` if the arm were ``offset_flange`` (metres, in the axes of the flange) and ``turn`` (radians) off the way of the demonstration.

    ``state`` (T, 8) and ``action`` (T, 9) are those of the episode, absolute, with action[t] the pose of frame t. Returns the last ``n_obs`` states and the next ``horizon`` orders: back to the way with a soft
    ramp while the demonstration goes on, and the gripper (and the sign that it is done) late enough to close only once it is back and at rest. ``close``: frame in which the gripper is ordered to close.
    """
    off = np.asarray(offset_flange, dtype=np.float64)
    steps = max(1, math.ceil(max(np.linalg.norm(off) / cfg.back_m_s, abs(turn) / cfg.back_rad_s) * fps))
    obs = state[t - n_obs + 1:t + 1].astype(np.float64).copy()
    obs[:, :3] += quat_rotate(obs[:, 3:7], np.broadcast_to(off, (n_obs, 3)))
    obs[:, 3:7] = canonicalize(turned(obs[:, 3:7], np.full(n_obs, turn)), q_mode, q_ref)
    j, last = np.arange(horizon), len(action) - 1
    act = action[np.minimum(t + j, last)].astype(np.float64).copy()
    x = np.clip(j / steps, 0, 1)
    left = 1 - x * x * (3 - 2 * x)                           # 1 at the start, 0 once it is back, without jerks
    act[:, :3] += left[:, None] * quat_rotate(state[t, 3:7].astype(np.float64), off)
    act[:, 3:7] = canonicalize(turned(act[:, 3:7], left * turn), q_mode, q_ref)
    late = max(0, t + steps + cfg.settle - close)
    act[:, 7:] = action[np.minimum(np.maximum(t + j - late, t), last), 7:]
    return obs.astype(np.float32), act.astype(np.float32)
