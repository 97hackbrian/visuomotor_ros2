#!/usr/bin/env python3
"""Monitor visual del fine-tuning RL (DPPO) en simulación headless.

Nodo ROS 2 ligero: guarda el último cuadro de la cámara y, cada ``--period-s``,
dibuja un panel (cámara + curvas del entrenamiento) en
``<run>/monitor/latest.png`` de forma atómica. Cada ``--history-every-s`` copia
el panel a ``<run>/monitor/history/`` y escribe ``<run>/monitor/status.json``.
No usa GPU. La función ``render_dashboard`` no depende de ROS (se prueba sola).

Uso (en el contenedor, ROS_DOMAIN_ID=42, ROS_LOCALHOST_ONLY=1):
    python3 tools/sim/rl_monitor.py --run-dir visuomotor_core/outputs/<run> --camera-topic /rgb
"""
import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rl_status as rs  # noqa: E402

OUTCOME_COLORS = {
    "success": "tab:green", "time_limit": "tab:orange", "dropped": "tab:red",
    "out_of_workspace": "tab:purple", "sim_timeout": "tab:gray",
}


def _floats(rows, key):
    return np.array([(rs._num(r.get(key)) if rs._num(r.get(key)) is not None else np.nan)
                     for r in rows], dtype=float)


def _moving_mean(x, w):
    """Media móvil causal con ventana creciente al inicio."""
    if len(x) == 0:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - w)
    return (c[idx] - c[lo]) / (idx - lo)


def _empty(ax, title):
    ax.set_title(title, fontsize=10)
    ax.text(0.5, 0.5, "no data yet", ha="center", va="center", transform=ax.transAxes, color="gray")
    ax.set_xticks([])
    ax.set_yticks([])


def render_dashboard(run_dir, out_path, frame=None, frame_age_s=None, now=None,
                     stale_camera_s=30.0, tz=None):
    """Dibuja el panel a ``out_path`` (PNG ~1600x900, atómico). Devuelve el estado calculado.

    frame: arreglo HxWx3 uint8 o None. frame_age_s: edad del cuadro en segundos.
    """
    now = time.time() if now is None else now
    tz = tz if tz is not None else rs.parse_tz_offset(None)
    st = rs.compute_status(run_dir, now=now)
    iters = rs.read_csv_rows(os.path.join(run_dir, "rl_iterations.csv"))
    eps = rs.read_csv_rows(os.path.join(run_dir, "rl_episodes.csv"))

    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(2, 3, left=0.03, right=0.97, top=0.84, bottom=0.07,
                          width_ratios=[1.0, 0.8, 0.8], wspace=0.45, hspace=0.32)
    # Cámara a la izquierda (ocupa las dos filas).
    ax_cam = fig.add_subplot(gs[:, 0])
    ax_cam.set_xticks([])
    ax_cam.set_yticks([])
    if frame is not None:
        ax_cam.imshow(frame, interpolation="bilinear")
        age = f"{frame_age_s:.1f} s" if frame_age_s is not None else "?"
        ax_cam.set_title(f"Camera (frame age {age}) - {datetime.fromtimestamp(now, tz).strftime('%H:%M:%S')}",
                         fontsize=10)
    else:
        ax_cam.set_facecolor("#222222")
        ax_cam.text(0.5, 0.5, "no camera frame", color="white", ha="center", va="center",
                    transform=ax_cam.transAxes)
        ax_cam.set_title("Camera", fontsize=10)

    # 1) Éxito por episodio (media móvil 20 y 50).
    ax = fig.add_subplot(gs[0, 1])
    if eps:
        succ = np.array([1.0 if str(e.get("success", "")).strip().lower() in ("1", "true", "1.0") else 0.0
                         for e in eps])
        x = np.arange(1, len(succ) + 1)
        ax.plot(x, _moving_mean(succ, 20), label="moving mean 20", lw=1.4)
        ax.plot(x, _moving_mean(succ, 50), label="moving mean 50", lw=1.8)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("training episode")
        ax.set_ylabel("success rate")
        ax.set_title("Training success", fontsize=10)
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)
    else:
        _empty(ax, "Training success")

    # 2) Largo de episodio coloreado por outcome.
    ax = fig.add_subplot(gs[0, 2])
    if eps:
        steps = _floats(eps, "env_steps")
        x = np.arange(1, len(eps) + 1)
        cols = [OUTCOME_COLORS.get(str(e.get("outcome", "")).strip(), "black") for e in eps]
        ax.scatter(x, steps, c=cols, s=10)
        for k, c in OUTCOME_COLORS.items():
            ax.scatter([], [], c=c, s=14, label=k)
        ax.legend(fontsize=7, loc="best")
        ax.set_xlabel("training episode")
        ax.set_ylabel("env steps")
        ax.set_title("Episode length by outcome", fontsize=10)
        ax.grid(alpha=0.3)
    else:
        _empty(ax, "Episode length by outcome")

    # 3) approx_kl y clipfrac.
    ax = fig.add_subplot(gs[1, 1])
    if iters:
        x = _floats(iters, "iteration")
        ax.plot(x, _floats(iters, "approx_kl_mean"), "-o", ms=3, label="approx_kl", color="tab:blue")
        kl = _floats(iters, "approx_kl_mean")
        if np.any(np.isfinite(kl)) and np.nanmin(kl) > 0:
            ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_ylabel("approx_kl", color="tab:blue")
        ax2 = ax.twinx()
        ax2.plot(x, _floats(iters, "clipfrac_mean"), "-s", ms=3, label="clipfrac", color="tab:red")
        ax2.set_ylabel("clipfrac", color="tab:red")
        ax.set_title("PPO KL and clip fraction", fontsize=10)
        ax.grid(alpha=0.3)
    else:
        _empty(ax, "PPO KL and clip fraction")

    # 4) Pérdidas.
    ax = fig.add_subplot(gs[1, 2])
    if iters:
        x = _floats(iters, "iteration")
        for key, lab in (("policy_loss", "policy"), ("critic_loss", "critic"), ("bc_loss", "bc")):
            ax.plot(x, _floats(iters, key), "-o", ms=3, label=lab)
        ax.set_xlabel("iteration")
        ax.set_ylabel("loss")
        ax.set_title("Losses", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    else:
        _empty(ax, "Losses")

    # Franja superior.
    tot = st["n_iterations"] if st["n_iterations"] is not None else "?"
    it = st["iteration"] if st["iteration"] is not None else "-"
    w50 = st["success_last50"]
    s50 = f"{100 * w50['rate']:.0f}% ({w50['successes']}/{w50['n']})" if w50["n"] else "n/a"
    spawn = st["spawn_region"] or "n/a"
    header = (f"Iteration {it}/{tot}   phase: {st['phase'] or 'n/a'}   "
              f"episode: {st['episode_id'] if st['episode_id'] is not None else 'n/a'} "
              f"({st['env_steps_in_episode'] if st['env_steps_in_episode'] is not None else '?'} steps)   "
              f"spawn region: {spawn}")
    header2 = (f"Success last 50: {s50}   last 10: {st['last10_outcomes'] or 'n/a'} "
               f"(S ok, T time, D dropped, W workspace, X sim timeout)   "
               f"mean iter: {rs._fmt_hms(st['mean_iter_s'])}   ETA: {rs.eta_str(st, tz)}")
    fig.text(0.03, 0.955, header, fontsize=13, weight="bold", va="center")
    fig.text(0.03, 0.905, header2, fontsize=11, va="center")

    # Bandas de alerta.
    alerts = []
    if frame is None or (frame_age_s is not None and frame_age_s > stale_camera_s):
        alerts.append("NO CAMERA FRAMES")
    if st["stalled"]:
        alerts.append("TRAINING STALLED?")
    if alerts:
        fig.patches.append(plt.Rectangle((0.0, 0.855), 1.0, 0.035, transform=fig.transFigure,
                                         facecolor="red", alpha=0.85, zorder=5))
        fig.text(0.5, 0.8725, "   |   ".join(alerts), color="white", fontsize=14, weight="bold",
                 ha="center", va="center", zorder=6)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + ".tmp.png"
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    os.replace(tmp, out_path)
    return st


def frame_from_image_msg(msg):
    """sensor_msgs/Image (rgb8, bgr8, mono8) -> HxWx3 uint8; None si no se reconoce."""
    h, w = int(msg.height), int(msg.width)
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    enc = str(msg.encoding).lower()
    try:
        if enc in ("rgb8", "bgr8"):
            a = buf[: h * w * 3].reshape(h, w, 3)
            return a[:, :, ::-1].copy() if enc == "bgr8" else a.copy()
        if enc in ("rgba8", "bgra8"):
            a = buf[: h * w * 4].reshape(h, w, 4)[:, :, :3]
            return a[:, :, ::-1].copy() if enc == "bgra8" else a.copy()
        if enc == "mono8":
            return np.repeat(buf[: h * w].reshape(h, w, 1), 3, axis=2)
    except ValueError:
        return None
    return None


def write_status_json(run_dir, st, frame_age_s):
    d = dict(st)
    d["camera_frame_age_s"] = frame_age_s
    path = os.path.join(run_dir, "monitor", "status.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--camera-topic", default="/rgb")
    ap.add_argument("--period-s", type=float, default=10.0)
    ap.add_argument("--history-every-s", type=float, default=600.0)
    ap.add_argument("--stale-camera-s", type=float, default=30.0)
    ap.add_argument("--tz-offset", default=None)
    ap.add_argument("--max-seconds", type=float, default=0.0, help="0 = sin límite (para pruebas)")
    args, ros_args = ap.parse_known_args(argv)

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image

    class Monitor(Node):
        def __init__(self):
            super().__init__("rl_monitor")
            self.frame = None
            self.frame_t = None
            self.last_hist = 0.0
            self.tz = rs.parse_tz_offset(args.tz_offset)
            qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
            self.create_subscription(Image, args.camera_topic, self.on_image, qos)
            self.create_timer(args.period_s, self.on_timer)
            self.get_logger().info(f"monitor: run={args.run_dir} camera={args.camera_topic}")

        def on_image(self, msg):
            fr = frame_from_image_msg(msg)
            if fr is not None:
                self.frame, self.frame_t = fr, time.time()

        def on_timer(self):
            now = time.time()
            age = (now - self.frame_t) if self.frame_t is not None else None
            out = os.path.join(args.run_dir, "monitor", "latest.png")
            try:
                st = render_dashboard(args.run_dir, out, self.frame, age, now,
                                      args.stale_camera_s, self.tz)
                write_status_json(args.run_dir, st, age)
                if now - self.last_hist >= args.history_every_s:
                    hd = os.path.join(args.run_dir, "monitor", "history")
                    os.makedirs(hd, exist_ok=True)
                    name = f"{datetime.fromtimestamp(now).strftime('%Y%m%d_%H%M%S')}_it{st['iteration'] if st['iteration'] is not None else 0}.png"
                    shutil.copyfile(out, os.path.join(hd, name))
                    self.last_hist = now
            except Exception as e:  # el monitor nunca debe tumbar el proceso
                self.get_logger().error(f"render failed: {e!r}")

    rclpy.init(args=ros_args)
    node = Monitor()
    t0 = time.time()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.5)
            if args.max_seconds > 0 and time.time() - t0 > args.max_seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
