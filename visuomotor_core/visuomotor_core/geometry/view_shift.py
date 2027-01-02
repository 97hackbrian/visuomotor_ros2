"""A demonstration seen from a little off its way, and the way back to it.

The demonstrations of the simulated expert are perfect: a policy that learns only from them never sees what to do when the arm is a few millimetres to one side, and when that happens it goes on as if nothing had
(``tools/sim/celda_xarm5/offset_probe.py``, 2027-01-02). Nothing has to be recorded again to show it: with the depth of each picture it can be seen as from a camera moved a little, and the right answer is known,
which is to go back to the way of the demonstration and only then close the gripper. For a camera on the wrist this is the idea of SPARTN (Zhou et al., CVPR 2023), with the depth instead of a NeRF.

* :func:`shift_view`: the picture from the moved camera. Each pixel moves as its depth says; the gripper travels with the camera and stays in place. :func:`shift_view_careful`: the same when it also tilts.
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
    tilt_deg: float = 0.0           # in the vertical plane of the arm, the only one in which the xArm5 tilts, around the point between the fingers. 0: none (the runs before it have no such field)
    tilt_p: float = 0.5             # share of the samples off the way that are tilted too: their pictures cost more (shift_view_careful)
    fingers_m: float = 0.162        # from the flange to that point
    # Tools that the gripper does not always take with the same tilt (the fruit picker, as it has rolled): the state does not tell which one is right, it has to be seen, and that takes many more examples.
    seen_p: float = 0.0             # share of their samples that start off the way. 0: p
    seen_tilt_p: float = 0.0        # ... and of those, that are tilted. 0: tilt_p
    seen_tilt_deg: float = 0.0      # ... up to here. 0: tilt_deg
    seen_tilt_far_deg: float = 0.0  # ... and up to here with ``far_m`` or more to go, to come back from a tilt of another kind (the picker may ask for 29 degrees to either side). 0: the same everywhere
    far_m: float = 0.15
    seen_spread_deg: float = 2.0    # they are those whose tilt at closing changes this much or more (standard deviation) between demonstrations

    # In a demonstration the speed tells how much is left, exactly, and it is easier to read than the picture: a policy may go on with the speed it has instead of looking. An arm on its way back has another one.
    before_m: float = 0.0           # the earlier pictures and states of a sample off the way, up to this far from the present offset on each axis (3 mm in 1/20 s are 6 cm/s). 0: the same offset
    before_deg: float = 0.0         # the same for the turn and for the tilt, when there is one

    def before(self, rng: np.random.Generator, n: int, tilted: bool):
        """What the offset of the n earlier moments has on top of the present one: (n, 3) metres in the axes of the camera, (n,) turn and (n,) tilt in radians."""
        most = math.radians(self.before_deg)
        return rng.uniform(-1, 1, (n, 3)) * self.before_m, rng.uniform(-1, 1, n) * most, rng.uniform(-1, 1, n) * most * tilted

    def share(self, seen: bool) -> float:
        return max(self.p, self.seen_p) if seen and self.seen_p else self.p

    def draw(self, rng: np.random.Generator, left_m: float, seen: bool = False):
        """(offset in the axes of the camera (3,), turn and tilt in radians) for a moment with ``left_m`` metres to go. ``seen``: the right tilt of this tool has to be seen."""
        room = lambda m: min(m + self.per_metre * left_m, max(self.most_m, m))  # noqa: E731
        x, y = rng.uniform(-1, 1, 2) * room(self.side_m)
        z = rng.uniform(-room(self.farther_m), room(self.nearer_m))
        turn = math.radians(self.turn_deg) * rng.uniform(-1, 1)
        most, share = (self.seen_tilt_deg or self.tilt_deg, self.seen_tilt_p or self.tilt_p) if seen else (self.tilt_deg, self.tilt_p)
        if seen and self.seen_tilt_far_deg:
            most += (self.seen_tilt_far_deg - most) * min(left_m / self.far_m, 1.0)
        tilt = math.radians(most) * rng.uniform(-1, 1) if most and rng.random() < share else 0.0
        return np.array([x, y, z]), turn, tilt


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


def shift_view_careful(image: np.ndarray, depth_m: np.ndarray, K, cam: np.ndarray, gripper: np.ndarray, near_m: float = 0.03):
    """The same as :func:`shift_view`, for a camera that also tilts: the bars of the fruit picker, with the table behind them, break there. It costs two to three times more.

    Each pixel is sent to where it is seen from the moved camera, and where several land the nearest one wins. What was hidden behind something takes the nearest thing that is behind, and not its border: the
    pixels of the background next to an edge (``near_m`` or more of a step) carry part of the colour of what is in front, and are not used."""
    cv2 = _cv2()
    K = tuple(float(k) for k in K)
    fx, fy, cx, cy = K
    h, w = depth_m.shape
    u, v, rx, ry = _rays(h, w, K, 1)
    hidden, seen = _nearest_outside(gripper)
    scene, z = image.copy(), np.where(depth_m > 0, depth_m, NEAREST_M).astype(np.float32)
    scene.reshape(-1, 3)[hidden], z.reshape(-1)[hidden] = image.reshape(-1, 3)[seen], z.reshape(-1)[seen]
    back = np.linalg.inv(cam).astype(np.float32)
    px, py = rx * z, ry * z
    x, y, zn = (back[i, 0] * px + back[i, 1] * py + back[i, 2] * z + back[i, 3] for i in range(3))
    zn = np.maximum(zn, 1e-3)
    un, vn = cx + fx * x / zn, cy + fy * y / zn               # where each pixel lands
    iu, iv = np.floor(un), np.floor(vn)
    ok = (iu >= -1) & (iu < w) & (iv >= -1) & (iv < h) & (z <= cv2.erode(z, np.ones((3, 3), np.uint8)) + near_m)
    at = ((iv[ok] + 1) * (w + 2) + iu[ok] + 1).astype(np.int64)
    key = ((zn[ok] * 1e5).astype(np.int64) << 32) | np.flatnonzero(ok)
    none = np.iinfo(np.int64).max
    best = np.full((h + 2) * (w + 2), none, np.int64)          # with one more row and column on each side
    for corner in (0, 1, w + 2, w + 3):                       # it covers the four pixels around the place
        np.minimum.at(best, at + corner, key)
    best = best.reshape(h + 2, w + 2)[1:-1, 1:-1]
    empty = best == none
    src = np.where(empty, 0, best & 0xFFFFFFFF)
    zt = np.where(empty, 0, zn.reshape(-1)[src]).astype(np.float32)
    su = (u.reshape(-1)[src] + u - un.reshape(-1)[src]).astype(np.float32)
    sv = (v.reshape(-1)[src] + v - vn.reshape(-1)[src]).astype(np.float32)
    if empty.any() and not empty.all():
        far = ~empty & (zt >= cv2.dilate(zt, np.ones((31, 31), np.uint8)) - near_m)
        _, label = cv2.distanceTransformWithLabels((~far).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        place, good = np.zeros(int(label.max()) + 1, np.int64), np.flatnonzero(far)
        place[label.reshape(-1)[good]] = good
        put = place[label[empty]]
        su[empty], sv[empty], zt[empty] = su.reshape(-1)[put], sv.reshape(-1)[put], zt.reshape(-1)[put]
    moved = cv2.remap(scene, su, sv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    moved.reshape(-1, 3)[hidden], zt.reshape(-1)[hidden] = image.reshape(-1, 3)[hidden], depth_m.reshape(-1)[hidden]
    return moved, zt


def decoy(image, depth_m, K, cam, gripper, move=None):
    """The picture moved and moved back: the same view, with the marks of having been moved. ``move``: :func:`shift_view` or :func:`shift_view_careful`."""
    move = move or shift_view
    there, z = move(image, depth_m, K, cam, gripper)
    return move(there, z, K, np.linalg.inv(cam), gripper)[0]


def turned(q, turn):
    """Quaternions [..., 4] (x, y, z, w) turned ``turn`` [...] radians around their own z."""
    return quat_multiply(np.asarray(q, dtype=np.float64), _around([0, 0, 1], turn))


def _around(axis, angle):
    """Quaternions of ``angle`` [...] radians around ``axis`` (3,)."""
    half = 0.5 * np.asarray(angle, dtype=np.float64)
    return np.concatenate([np.sin(half)[..., None] * np.asarray(axis, dtype=np.float64), np.cos(half)[..., None]], -1)


def across_the_arm(p) -> np.ndarray:
    """Horizontal unit vector across the vertical plane of the arm when the flange is at ``p`` (metres, in link_base): the arm tilts around it."""
    r = max(math.hypot(p[0], p[1]), 1e-9)
    return np.array([-p[1] / r, p[0] / r, 0.0])


def tilt_of(p, q) -> float:
    """Radians that the gripper is tilted in the vertical plane of the arm, for a flange at ``p`` (metres, in link_base) with quaternion ``q``: 0 straight down."""
    ahead, r = quat_rotate(np.asarray(q, dtype=np.float64), np.array([0.0, 0.0, 1.0])), max(math.hypot(p[0], p[1]), 1e-9)
    return math.atan2((ahead[0] * p[0] + ahead[1] * p[1]) / r, -ahead[2])


def off_the_way(q_flange, offset_flange, turn: float, tilt: float, across, fingers_m: float) -> np.ndarray:
    """4 x 4: the flange off the way in the frame of the flange on it. ``tilt`` turns it around ``across`` (in link_base), with the point between the fingers where it was."""
    x, y, z, w = np.asarray(q_flange, dtype=np.float64)
    axis = quat_rotate(np.array([-x, -y, -z, w]), np.asarray(across, dtype=np.float64))
    t, lean = rigid(offset_flange, turn), np.eye(4)
    lean[:3, :3] = np.stack([quat_rotate(_around(axis, tilt), e) for e in np.eye(3)], 1)
    fingers = np.array([0.0, 0.0, fingers_m])
    t[:3, :3] = lean[:3, :3] @ t[:3, :3]
    t[:3, 3] += fingers - lean[:3, :3] @ fingers
    return t


def way_back(state: np.ndarray, action: np.ndarray, t: int, n_obs: int, horizon: int, close: int, offset_flange, turn: float, cfg: Recovery, q_mode: str, q_ref, fps: float = 20.0,
             tilt: float = 0.0, across=(0.0, 1.0, 0.0), before=None):
    """The sample of frame ``t`` if the arm were ``offset_flange`` (metres, in the axes of the flange), ``turn`` and ``tilt`` (radians, see :func:`off_the_way`) off the way of the demonstration.

    ``state`` (T, 8) and ``action`` (T, 9) are those of the episode, absolute, with action[t] the pose of frame t. Returns the last ``n_obs`` states and the next ``horizon`` orders: back to the way with a soft
    ramp while the demonstration goes on, and the gripper (and the sign that it is done) late enough to close only once it is back and at rest. ``close``: frame in which the gripper is ordered to close.
    ``before``: what the earlier states have on top, as (n_obs - 1, 3) metres in the axes of the flange, turns and tilts (:meth:`Recovery.before`).
    """
    off = np.asarray(offset_flange, dtype=np.float64)
    steps = max(1, math.ceil(max(np.linalg.norm(off) / cfg.back_m_s, abs(turn) / cfg.back_rad_s, abs(tilt) / cfg.back_rad_s) * fps))

    def lean(pose, part):                                    # tilts the flange around the point between the fingers, which stays where it was
        if tilt:
            tip = np.broadcast_to([0.0, 0.0, cfg.fingers_m], (len(pose), 3))
            leaning = quat_multiply(_around(across, part * tilt), pose[:, 3:7])
            pose[:, :3] += quat_rotate(pose[:, 3:7], tip) - quat_rotate(leaning, tip)
            pose[:, 3:7] = leaning
    obs = state[t - n_obs + 1:t + 1].astype(np.float64).copy()
    offs, turns, leans = np.tile(off, (n_obs, 1)), np.full(n_obs, float(turn)), np.ones(n_obs)
    if before is not None:
        offs[:-1] += before[0]
        turns[:-1] += before[1]
        leans[:-1] += before[2] / tilt if tilt else 0.0
    shift = quat_rotate(obs[:, 3:7], offs)
    lean(obs, leans)
    obs[:, :3] += shift
    obs[:, 3:7] = canonicalize(turned(obs[:, 3:7], turns), q_mode, q_ref)
    j, last = np.arange(horizon), len(action) - 1
    act = action[np.minimum(t + j, last)].astype(np.float64).copy()
    x = np.clip(j / steps, 0, 1)
    left = 1 - x * x * (3 - 2 * x)                           # 1 at the start, 0 once it is back, without jerks
    lean(act, left)
    act[:, :3] += left[:, None] * quat_rotate(state[t, 3:7].astype(np.float64), off)
    act[:, 3:7] = canonicalize(turned(act[:, 3:7], left * turn), q_mode, q_ref)
    late = max(0, t + steps + cfg.settle - close)
    act[:, 7:] = action[np.minimum(np.maximum(t + j - late, t), last), 7:]
    return obs.astype(np.float32), act.astype(np.float32)
