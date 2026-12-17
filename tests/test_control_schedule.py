"""Calendario de control en tiempo de simulación (sin ROS)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visuomotor_ros2"))

from visuomotor_ros2.control_schedule import ControlSchedule  # noqa: E402


def run(period, cam_hz, n_steps, gap_at=None, gap_s=0.0):
    """Cámara falsa a ``cam_hz``; devuelve (stamps usados, calendario). ``gap_at``: paso tras el cual la sim se atasca."""
    stamps = [i / cam_hz for i in range(int(cam_hz * (n_steps * max(period, 1 / cam_hz) + 5 + gap_s)))]
    sch = ControlSchedule(period)
    idx = 0

    def feed_until(t):
        nonlocal idx
        while idx < len(stamps) and stamps[idx] <= t:
            sch.observe(stamps[idx])
            idx += 1

    feed_until(0.5)
    sch.anchor(stamps[idx - 1])
    used = [stamps[idx - 1]]
    for k in range(n_steps):
        latest = stamps[idx - 1]
        if gap_at is not None and k == gap_at:
            latest += gap_s                      # la sim siguió corriendo mientras el proceso estaba atascado
            while idx < len(stamps) and stamps[idx] <= latest:
                sch.observe(stamps[idx]); idx += 1
        sch.begin_step(latest if gap_at == k else used[-1])
        while True:
            st = stamps[idx - 1]
            if sch.accept(st):
                break
            sch.observe(stamps[idx]); idx += 1
        used.append(stamps[idx - 1])
        sch.commit(stamps[idx - 1])
    return used, sch


def test_mean_period_exact_at_45hz():
    used, sch = run(0.05, 45.0, 400)
    mean = (used[-1] - used[0]) / (len(used) - 1)
    assert mean == pytest.approx(0.05, rel=0.01)
    dts = sorted(set(round(b - a, 3) for a, b in zip(used, used[1:])))
    assert dts[0] >= 0.04 and dts[-1] <= 0.07            # alterna ~44 / ~67 ms
    assert sch.reanchors == 0


def test_reanchor_after_gap():
    used, sch = run(0.05, 45.0, 40, gap_at=10, gap_s=0.5)
    assert sch.reanchors == 1
    mean_after = (used[-1] - used[12]) / (len(used) - 1 - 12)
    assert mean_after == pytest.approx(0.05, rel=0.03)


def test_period_zero_is_next_image():
    sch = ControlSchedule(0.0)
    assert not sch.enabled
    sch.anchor(1.0)
    assert not sch.accept(1.0) and sch.accept(1.0 + 1e-6)   # siempre la siguiente imagen nueva


def test_tolerance_capped_and_unknown():
    sch = ControlSchedule(0.05)
    assert sch.tolerance() == pytest.approx(0.025)
    for t in (0.0, 0.2, 0.4):                                # cámara lenta (5 Hz): tope período/2
        sch.observe(t)
    assert sch.tolerance() == pytest.approx(0.025)
    fast = ControlSchedule(0.05)
    for i in range(10):
        fast.observe(i / 100.0)
    assert fast.tolerance() == pytest.approx(0.005)
