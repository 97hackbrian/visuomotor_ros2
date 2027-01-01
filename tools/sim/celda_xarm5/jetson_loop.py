"""The control loop of the Jetson in simulated time, without ROS: when images and poses arrive, how long inference takes, how overlapping action chunks are averaged, the pose smoother and the bridge.

For two things (user, 2027-01-01): to choose the speed of the demonstrations (speed_study.py), and for the last evaluation of a model before the real robot (evaluar_politica.py --jetson-delays). The
demonstrations and the comparisons between models go without these delays. Only numpy.
The delays come from the real robot: 75 trials of December 2026 (experiments/celda_xarm5/2027-01-01_speed/README.md) and deploy/jetson/config/jetson_policy_params.yaml.
"""
import math
import types

import experts
import numpy as np

TIMING = types.SimpleNamespace(
    tick_s=0.05,            # inference_hz: 20
    replan=3,               # n_action_steps
    chunk=15,               # horizon 16 and two observations
    infer_s=0.090,          # a tick with inference: 72 ms of the network and 18 of the rest. The node has one thread: the next ticks wait and come out in a burst, as in the real logs
    light_s=0.018,          # a tick without inference
    camera_s=0.050, camera_hz=30.0,      # age of an image when it can be used, and how often there is a new one
    state_s=0.045, state_hz=30.0,        # the same for the pose of the arm
    min_cutoff=1.5, beta=0.007, d_cutoff=1.0,                                # pose_smoother (xarm5_pose_smoother_params.yaml)
    skip=0, skip_gripper=0)                                                  # actions of each chunk that are already late when it comes out, and are left out (policy_node does not do it)


def timing(**changes):
    return types.SimpleNamespace(**{**vars(TIMING), **changes})
HOLD_S = 0.3                                                                   # antes_de_cerrar_s of grabacion_params.yaml


class OneEuro:
    """The filter of pose_smoother.py."""

    def __init__(self, t=TIMING):
        self.p, self.x, self.dx, self.t = t, None, None, None

    def __call__(self, x, t):
        if self.t is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = t - self.t
        if dt <= 0:
            return self.x
        alpha = lambda cutoff: 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff) / dt)  # noqa: E731
        a = alpha(self.p.d_cutoff)
        self.dx = a * (x - self.x) / dt + (1.0 - a) * self.dx
        a = alpha(self.p.min_cutoff + self.p.beta * float(np.linalg.norm(self.dx)))
        self.x, self.t = a * x + (1.0 - a) * self.x, t
        return self.x


class JetsonLoop:
    """``act(k, image, pose)`` -> action of the tick ``k``: position (3), ``angles`` angles and whatever else, which is not smoothed. ``image`` and ``pose`` are the last ones that the node would have by then:
    ``see`` receives them as they are taken. ``step(t)`` has to be called at every step of the physics; it returns the smoothed command for the bridge, or None while there is none yet."""

    def __init__(self, act, timing=TIMING, start=0.0, angles=2):
        self.act, self.p, self.angles, self.k, self.free, self.start = act, timing, angles, 0, start, start
        self.images, self.poses, self.queue, self.filters, self.out, self.log = [], [], [], (OneEuro(timing), OneEuro(timing)), None, []

    def see(self, t, image=None, pose=None):
        for history, v in ((self.images, image), (self.poses, pose)):
            if v is not None:
                history.append((t, v))
                del history[:-60]

    @staticmethod
    def _latest(history, t, age, hz):
        """The last sample that had arrived at ``t``: ``age`` seconds late and, with ``hz``, taken on the grid of its sensor."""
        when = t - age if hz is None else math.floor((t - age) * hz + 1e-9) / hz
        return next((v for s, v in reversed(history) if s <= when + 1e-4), history[0][1])

    def step(self, t):
        while True:                                                            # ticks that start now: on time, or as soon as the thread is free
            begin = max(self.start + self.k * self.p.tick_s, self.free)
            if begin > t + 1e-9:
                break
            self._tick(begin)
        while self.queue and self.queue[0][0] <= t + 1e-9:
            when, a = self.queue.pop(0)
            n = 3 + self.angles
            self.out = np.r_[self.filters[0](a[:3], when), self.filters[1](a[3:n], when), a[n:]]
            self.log.append((when, a))
        return self.out

    def _tick(self, t):
        p = self.p
        a = self.act(self.k, self._latest(self.images, t, p.camera_s, p.camera_hz), self._latest(self.poses, t, p.state_s, p.state_hz))
        self.free = t + (p.infer_s if self.k % p.replan == 0 else p.light_s)
        self.queue.append((self.free, np.asarray(a, float)))
        self.k += 1


class Chunks:
    """One action per tick from a ``policy(images, poses)`` that answers with chunks (n, 7), as policy_node does: a new one every ``replan`` ticks, and the average of all that still cover this tick
    (temporal_ensemble_k = 0). ``images`` and ``poses``: what the last two ticks saw. A network served by politica_servidor.py already does this by itself."""

    def __init__(self, policy, timing=TIMING):
        self.policy, self.p, self.chunks, self.now = policy, timing, [], None

    def __call__(self, k, image, pose):
        late = k // self.p.replan                                              # the first command cannot jump ahead: what is left out grows by one action per chunk
        arm, grip = min(self.p.skip, late), min(self.p.skip_gripper, late)
        before, self.now = self.now or (image, pose), (image, pose)
        for c in self.chunks:
            c[1] += 1
        self.chunks = [c for c in self.chunks if c[1] + arm < len(c[0])]
        if k % self.p.replan == 0:
            self.chunks.append([np.asarray(self.policy((before[0], image), (before[1], pose)), float), 0])
        return np.mean([np.r_[c[0][c[1] + arm, :5], c[0][c[1] + grip, 5:]] for c in self.chunks], 0)


class FieldPolicy:
    """What a network that learned the field expert perfectly would answer: the next 15 measured poses, starting from the one it sees (action[t] = state[t] in our datasets), and when to close."""

    def __init__(self, sees_speed=True):
        self.closed, self.sees_speed = False, sees_speed

    def __call__(self, images, poses):
        (q_before, *_), (q0, goal, p) = images
        e, q, out = experts.Campo(), q0.copy(), np.zeros((TIMING.chunk, 7))
        e.vel = (q0 - q_before) / TIMING.tick_s                              # it learned with images 50 ms apart
        still = self._ok(q0, goal) and np.linalg.norm(e.vel[:3]) < 0.004
        if not self.sees_speed:                                                # a network that looks only at where things are answers with the speed that the demonstrations have there
            probe = experts.Campo(tau=1e-6)
            probe.step(q0, goal, p)
            e.vel = probe.vel
        close = 0.0 if self.closed else 0.35 if still else None                # at rest, the demonstrations wait 0.7 s before closing: seen from one image, half of it is left
        for k in range(len(out)):
            out[k, :5] = poses[1] + (q - q0) * (not self.closed)
            out[k, 5] = -0.01 if close is not None and k * experts.DT >= close - 1e-9 else 0.0
            q, ready = e.step(q, goal, p)
            if ready and close is None:
                close = (k + 1) * experts.DT + HOLD_S
        return out

    @staticmethod
    def _ok(q, goal):
        d = q - goal
        return np.linalg.norm(d[:2]) < 0.003 and abs(d[2]) < 0.003 and abs(d[3]) < 0.025 and abs(d[4]) < 0.025
