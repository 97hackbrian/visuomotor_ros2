"""Pruebas de rl_status.py y rl_monitor.py con datos sintéticos (sin simulación).

El render se prueba sin ROS; la prueba con ROS usa un publicador de imágenes
sintético en un dominio aparte (RL_TEST_DOMAIN, 99 por defecto).
"""
import csv
import json
import os
import subprocess
import sys
import textwrap
import time
from datetime import datetime, timedelta, timezone

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SIM = os.path.join(REPO, "tools", "sim")
sys.path.insert(0, SIM)
import rl_status as rs  # noqa: E402
import rl_monitor as rm  # noqa: E402

TEST_DOMAIN = os.environ.get("RL_TEST_DOMAIN", "99")
OUTCOMES = ["success", "dropped", "time_limit", "out_of_workspace", "sim_timeout"]


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def make_run(d, n_iter=5, n_ep=30, now=None, half_row=True, total=20):
    now = time.time() if now is None else now
    os.makedirs(d, exist_ok=True)
    it_cols = ["schema_version", "iteration", "timestamp_utc", "wall_rollout_s", "wall_update_s",
               "approx_kl_mean", "clipfrac_mean", "policy_loss", "critic_loss", "bc_loss"]
    with open(os.path.join(d, "rl_iterations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(it_cols)
        for i in range(1, n_iter + 1):
            w.writerow([1, i, _iso(now - (n_iter - i) * 100), 80, 20, 0.01 / i, 0.1 + 0.01 * i,
                        -0.01 * i, 1.0 / i, 0.05])
        if half_row:
            f.write("1,6,2026-12-17T00:00")  # fila a medio escribir
    ep_cols = ["schema_version", "episode_id", "iteration_end", "outcome", "success", "env_steps"]
    with open(os.path.join(d, "rl_episodes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ep_cols)
        for e in range(n_ep):
            oc = OUTCOMES[e % 5] if e % 3 else "success"
            w.writerow([1, e, e // 6, oc, int(oc == "success"), 200 + 10 * e])
        if half_row:
            f.write("1,30,5,succ")
    with open(os.path.join(d, "live_status.json"), "w") as f:
        json.dump({"iteration": n_iter + 1, "phase": "rollout", "episode_id": n_ep, "env_steps_in_episode": 42,
                   "spawn_region": "ring_out", "spawn_x": 0.3, "spawn_y": 0.1, "timestamp": now}, f)
    with open(os.path.join(d, "run_config.json"), "w") as f:
        json.dump({"n_iterations": total}, f)


def test_wilson():
    lo, hi = rs.wilson_ci(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert rs.wilson_ci(0, 0) == (None, None)


def test_status_tolerates_half_rows_and_missing(tmp_path):
    d = str(tmp_path / "run")
    make_run(d)
    st = rs.compute_status(d)
    assert st["iterations_logged"] == 5 and st["episodes_logged"] == 30
    assert st["n_iterations"] == 20 and st["phase"] == "rollout"
    assert st["success_last50"]["n"] == 30
    assert len(st["last10_outcomes"]) == 10 and set(st["last10_outcomes"]) <= set("STDWX?")
    assert st["mean_iter_s"] == pytest.approx(100.0)
    assert st["eta_epoch"] > st["now"] - 1000
    assert not st["stalled"]
    txt = rs.format_text(st, rs.parse_tz_offset("+0000"))
    assert "iteration 6/20" in txt
    # directorio inexistente y vacío
    assert not rs.compute_status(str(tmp_path / "nada"))["exists"]
    os.makedirs(tmp_path / "vacio")
    st2 = rs.compute_status(str(tmp_path / "vacio"))
    assert st2["iteration"] is None
    rs.format_text(st2, rs.parse_tz_offset(None))


def test_status_cli_json(tmp_path):
    d = str(tmp_path / "run")
    make_run(d)
    out = subprocess.run([sys.executable, os.path.join(SIM, "rl_status.py"), "--run-dir", d, "--json",
                          "--tz-offset", "-0300"], capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    assert j["episodes_logged"] == 30 and "eta_local" in j
    out = subprocess.run([sys.executable, os.path.join(SIM, "rl_status.py"), "--run-dir", d],
                         capture_output=True, text=True, check=True).stdout
    assert "success last50" in out


def test_stalled_flag(tmp_path):
    d = str(tmp_path / "run")
    make_run(d)
    st = rs.compute_status(d, now=time.time() + 10 * 100)  # 10 iteraciones sin registros
    assert st["stalled"]


def test_render_png(tmp_path):
    import numpy as np
    from PIL import Image
    d = str(tmp_path / "run")
    make_run(d)
    out = os.path.join(d, "monitor", "latest.png")
    frame = (np.random.rand(256, 256, 3) * 255).astype("uint8")
    rm.render_dashboard(d, out, frame, 1.5)
    assert Image.open(out).size == (1600, 900)
    assert not os.path.exists(out + ".tmp.png")
    # sin cámara y estancado: debe dibujar igual (bandas rojas)
    rm.render_dashboard(d, out, None, None, now=time.time() + 5000)
    # run vacío
    os.makedirs(tmp_path / "vacio")
    rm.render_dashboard(str(tmp_path / "vacio"), str(tmp_path / "vacio" / "monitor" / "latest.png"), None, None)
    persist = "/tmp/rl_monitor_test_render.png"
    rm.render_dashboard(d, persist, frame, 1.5)


@pytest.mark.skipif(pytest.importorskip("rclpy", reason="sin rclpy") is None, reason="sin rclpy")
def test_monitor_node_live(tmp_path):
    d = str(tmp_path / "run")
    make_run(d)
    env = dict(os.environ, ROS_DOMAIN_ID=TEST_DOMAIN, ROS_LOCALHOST_ONLY="1")
    pub_code = textwrap.dedent("""
        import time, rclpy, numpy as np
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from sensor_msgs.msg import Image
        rclpy.init(); n = rclpy.create_node('fake_cam')
        p = n.create_publisher(Image, '/rgb_test', QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                               history=HistoryPolicy.KEEP_LAST, depth=1))
        t0 = time.time()
        while time.time() - t0 < 9:
            m = Image(); m.height = m.width = 256; m.encoding = 'rgb8'; m.step = 768
            a = np.zeros((256, 256, 3), np.uint8); a[:, :, 0] = 200; a[64:192, 64:192, 1] = 255
            m.data = a.tobytes(); p.publish(m); time.sleep(0.2)
    """)
    pub = subprocess.Popen([sys.executable, "-c", pub_code], env=env)
    try:
        subprocess.run([sys.executable, os.path.join(SIM, "rl_monitor.py"), "--run-dir", d,
                        "--camera-topic", "/rgb_test", "--period-s", "2", "--max-seconds", "6"],
                       env=env, timeout=60, check=True, capture_output=True)
    finally:
        pub.terminate()
        pub.wait(timeout=10)
    latest = os.path.join(d, "monitor", "latest.png")
    assert os.path.getsize(latest) > 10000
    st = json.load(open(os.path.join(d, "monitor", "status.json")))
    assert st["camera_frame_age_s"] is not None and st["camera_frame_age_s"] < 5
    assert os.listdir(os.path.join(d, "monitor", "history"))
    import shutil
    shutil.copyfile(latest, "/tmp/rl_monitor_test_live.png")
