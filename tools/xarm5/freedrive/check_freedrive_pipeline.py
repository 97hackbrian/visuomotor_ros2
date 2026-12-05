#!/usr/bin/env python3
"""Prueba de punta a punta del Free-Drive sin hardware (la lanza ``check_freedrive_pipeline.sh``).

Arma en un dominio propio (``--domain``, defecto 76; ``ROS_LOCALHOST_ONLY=1``) el driver falso a 100 Hz desde HOME3, el
puente REAL desarmado (YAML temporal con Free-Drive habilitado y carga medida), la cámara falsa y el recolector, todo
desde el árbol FUENTE, y comprueba:

  A  arranque de la cadena y confirmación de frenos (el driver falso arranca con los frenos puestos: ``~/start`` y
     ``~/confirm_brakes`` se rechazan hasta liberarlos con ``brakes_off`` del puente).
  B  N episodios seguidos (start -> auto_hold -> guardado automático -> ``go_home3`` del puente, lo que hace [H][H]):
     stop_reason, save_trigger, qc_ok, etiquetas e índices del programa en orden, sha256 y permisos.
  C  latido: kill -9 del recolector en RECORDING -> el puente sale del Free-Drive solo (tiempos medidos); el bloqueo
     del dataset queda libre al relanzarlo.
  D  puente caído en RECORDING -> parada ``bridge_lost``, REVIEW sin guardado automático, recuperación con
     ``free_drive_off`` del puente relanzado y ``~/discard``.
  E  armado del dataset de entrenamiento, desfase cámara-robot estimado (esperado +pose_delay_s), rearmado con él y
     veredicto de ``verify_training_dataset.py``.
  F  código de tiempo: cada frame armado coincide con el frame crudo de su ``image_stamp``.
  G  (antes de parar la cadena) freno atascado (stuck_brake): la confirmación se invalida y se rechaza; el modo libre
     que se cae al entrar (drop_manual_mode, C37): ``~/start`` falla, vuelve a IDLE sin episodio y exige confirmar.

  H  reposicionar a mano ([R], ``~/reposition``): modo libre sin grabar, salida con [R], tope ``reposition_max_s``, rechazo
     durante la grabación y ``~/start`` dentro del reposicionado.

La cámara falsa publica 320x240 (a 640x480 el DDS local pierde frames con QoS de sensores best-effort: se midieron
huecos de 0,3-0,5 s). Todo se escribe en /tmp/fd_pipeline_<pid>/ y nunca en datasets/. Sale con código != 0 si algo falla.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[3]
HOME3_POSE = [150.09, 0.0, 750.0, 3.10176, -0.42961, -0.01136]
HOME3_JOINTS = [-0.03414, -0.73289, -1.61376, 1.91852, -0.00825]
RESULTS = []
DATASET = "fd_selftest"
POSE_DELAY_S = 0.04
CAM_W, CAM_H = 320, 240


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print("  [%s] %s%s" % ("OK" if ok else "FALLA", name, ("  (%s)" % detail) if detail and not ok else ""), flush=True)
    return ok


def listing():
    return {d: sorted(os.listdir(REPO / d)) for d in ("datasets", "experiments")}


class Procs:
    def __init__(self, env, cwd):
        self.env, self.cwd, self.items = env, cwd, []

    def start(self, args, log):
        f = open(log, "w")
        p = subprocess.Popen(args, env=self.env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                             cwd=str(self.cwd))
        self.items.append((p, f))
        return p

    def stop(self, p, sigs=((signal.SIGINT, 5.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0))):
        for sig, wait in sigs:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            try:
                p.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue
        for item in list(self.items):
            if item[0] is p:
                item[1].close()
                self.items.remove(item)

    def stop_all(self):
        for p, _ in list(reversed(self.items)):
            self.stop(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=76)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--recorder-arg", action="append", default=[], help="parámetro extra del recolector, p. ej. executor_threads:=1")
    ap.add_argument("--keep", action="store_true", help="no borrar /tmp/fd_pipeline_<pid>")
    args = ap.parse_args()
    env = dict(os.environ, ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY="1")
    env["PYTHONPATH"] = str(REPO / "visuomotor_bringup") + os.pathsep + env.get("PYTHONPATH", "")
    os.environ.update(ROS_DOMAIN_ID=str(args.domain), ROS_LOCALHOST_ONLY="1")
    tmp = Path("/tmp/fd_pipeline_%d" % os.getpid())
    tmp.mkdir(parents=True)
    raw_root = tmp / "raw"
    dataset_dir = raw_root / DATASET
    before = listing()
    procs = Procs(env, REPO)
    ok_all = False
    try:
        ok_all = run(args, tmp, raw_root, dataset_dir, procs)
    finally:
        procs.stop_all()
        subprocess.run(["bash", "-c", "ros2 daemon stop >/dev/null 2>&1"], env=env)
        if not args.keep:
            shutil.rmtree(str(tmp), ignore_errors=True)
        after = listing()
        check("datasets/ y experiments/ sin cambios", before == after,
              "" if before == after else "difieren: %s" % {k: set(after[k]) ^ set(before[k]) for k in before})
    n_ok = sum(1 for _, ok in RESULTS if ok)
    print("\n%d/%d OK" % (n_ok, len(RESULTS)), flush=True)
    sys.exit(0 if (ok_all and n_ok == len(RESULTS)) else 1)


def run(args, tmp, raw_root, dataset_dir, procs):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, String
    from std_srvs.srv import SetBool, Trigger
    from xarm_msgs.msg import RobotMsg

    # ---------------- configuración temporal
    base = yaml.safe_load(open(str(REPO / "visuomotor_bringup/config/xarm5/xarm5_real_params.yaml")))
    base["xarm5_bridge"]["ros__parameters"].update(
        dry_run=False, gripper_type="none", free_drive_enabled=True, free_drive_payload_measured=True,
        free_drive_set_tcp_load=True, free_drive_tcp_load_kg=0.25, free_drive_tcp_load_cog_mm=[0.0, 0.0, 40.0])
    bridge_yaml = tmp / "bridge.yaml"
    yaml.safe_dump(base, open(str(bridge_yaml), "w"))
    lines = open(str(REPO / "experiments/collection_schedules/freedrive_schedule_v1.csv")).read().splitlines()
    n_sched = max(4, args.episodes + 1)
    schedule_file = tmp / "schedule.csv"
    schedule_file.write_text("\n".join(lines[:1 + n_sched]) + "\n")
    import csv
    sched = list(csv.DictReader(open(str(schedule_file))))

    def start_driver():
        return procs.start(
            ["python3", "tools/xarm5/fake_xarm_driver.py", "--ros-args",
             "-p", "initial_pose_mm_rad:=%s" % HOME3_POSE, "-p", "home_pose_mm_rad:=%s" % HOME3_POSE,
             "-p", "initial_joints_rad:=%s" % HOME3_JOINTS, "-p", "fd_delay_s:=1.0", "-p", "fd_move_s:=4.0",
             "-p", "fd_wobble_mm:=10.0", "-p", "fd_wobble_hz:=1.5",
             "-p", "fd_profiles:=[100.0,-50.0,-300.0,0.0,0.0,0.4, 80.0,60.0,-280.0,0.0,0.0,-0.5, "
                   "120.0,0.0,-320.0,0.0,0.0,0.9]"], str(tmp / "driver.log"))

    def start_bridge(tag):
        return procs.start(["python3", "visuomotor_bringup/scripts/xarm5_bridge.py", "--ros-args",
                            "--params-file", str(bridge_yaml)], str(tmp / ("bridge_%s.log" % tag)))

    def start_recorder(tag):
        return procs.start(
            ["python3", "visuomotor_bringup/scripts/xarm5_freedrive_recorder.py", "--ros-args",
             "--params-file", str(REPO / "visuomotor_bringup/config/xarm5/xarm5_freedrive_recorder_params.yaml"),
             "-p", "keyboard:=false", "-p", "auto_save:=true", "-p", "require_home3_start:=true",
             "-p", "dataset_name:=%s" % DATASET, "-p", "output_root:=%s" % raw_root,
             "-p", "bridge_params_file:=%s" % bridge_yaml, "-p", "schedule_file:=%s" % schedule_file,
             "-p", "hands_off_delay_s:=0.5", "-p", "entry_settle_s:=0.5", "-p", "reposition_max_s:=6.0"]
            + [x for a_ in args.recorder_arg for x in ("-p", a_)],
            str(tmp / ("recorder_%s.log" % tag)))

    rclpy.init()
    node = Node("freedrive_pipeline_checker")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    st = {"active": None, "active_false_t": None, "mode": None, "mode0_t": None, "rec": {}, "rec_t": 0.0,
          "bridge_t": 0.0}

    def on_active(m):
        st["active"] = m.data
        if not m.data and st["active_false_t"] is None:
            st["active_false_t"] = time.time()

    def on_robot(m):
        st["mode"] = int(m.mode)
        if m.mode == 0 and st["mode0_t"] is None:
            st["mode0_t"] = time.time()

    def on_state(m):
        st["rec"] = dict(re.findall(r"(\w+)=(\S+)", m.data))
        st["rec_t"] = time.time()

    node.create_subscription(Bool, "/xarm5_bridge/free_drive_active", on_active, latched)
    node.create_subscription(RobotMsg, "/xarm/robot_states", on_robot, 10)
    node.create_subscription(String, "/xarm5_freedrive_recorder/state", on_state, 10)
    node.create_subscription(String, "/xarm5_bridge/status", lambda m: st.update(bridge_t=time.time()), 10)

    def spin(seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.02)

    def wait_for(cond, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cond():
                return time.time() - t0
            spin(0.05)
        return -1.0

    def call(name, timeout=60.0):
        cli = node.create_client(Trigger, name)
        if not cli.wait_for_service(timeout_sec=10.0):
            return False, "servicio %s no disponible" % name
        fut = cli.call_async(Trigger.Request())
        t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout:
            spin(0.05)
        if not fut.done():
            return False, "sin respuesta"
        r = fut.result()
        return bool(r.success), r.message

    def fault(name, value):
        cli = node.create_client(SetBool, "/fake_xarm/%s" % name)
        cli.wait_for_service(timeout_sec=10.0)
        req = SetBool.Request()
        req.data = value
        fut = cli.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 10.0:
            spin(0.05)

    def confirmed():
        return st["rec"].get("brakes_confirmed", "")

    def release_and_confirm(tag):
        okb, msgb = call("/xarm5_bridge/brakes_off", 60.0)
        okc2, msgc2 = call("/xarm5_freedrive_recorder/confirm_brakes", 10.0)
        return check("%s. brakes_off del puente y confirm_brakes aceptado" % tag, okb and okc2 and
                     wait_for(lambda: confirmed() == "True", 5.0) >= 0, "%s | %s" % (msgb, msgc2))

    def rec_state():
        return st["rec"].get("state", "")

    def rec_episodes():
        return int(st["rec"].get("episodes", "-1"))

    def fresh_rec():
        return time.time() - st["rec_t"] < 2.0

    def reset_marks():
        st["active_false_t"] = None
        st["mode0_t"] = None

    # ---------------- A: arranque
    print("\nA. Arranque de la cadena (dominio %d, salida %s)" % (args.domain, tmp), flush=True)
    start_driver()
    bridge = start_bridge("1")
    cam = procs.start(["python3", "tools/xarm5/freedrive/fake_d435i_camera.py", "--ros-args", "-p", "rate_hz:=30.0",
                       "-p", "width:=%d" % CAM_W, "-p", "height:=%d" % CAM_H,
                       "-p", "pose_delay_s:=%s" % POSE_DELAY_S], str(tmp / "camera.log"))
    spin(4.0)
    rec = start_recorder("1")
    ok = wait_for(lambda: fresh_rec() and rec_state() == "IDLE", 30.0) >= 0
    check("A. recolector en IDLE con el puente, el driver y la cámara", ok)
    if not ok:
        return False
    check("A. bloqueo del dataset creado", (dataset_dir / ".recorder.lock").exists())
    spin(3.0)                                  # descubrimiento DDS del ~/status del puente por el recolector
    check("A. brakes_confirmed=False al arrancar", confirmed() == "False", confirmed())
    okc, msg = call("/xarm5_freedrive_recorder/start", 15.0)
    check("A. ~/start RECHAZADO sin confirmar los frenos", not okc and "frenos" in msg, msg)
    okc, msg = call("/xarm5_freedrive_recorder/confirm_brakes", 10.0)
    check("A. ~/confirm_brakes RECHAZADO con los frenos puestos", not okc and "frenos" in msg, msg)
    release_and_confirm("A")

    # ---------------- B: episodios
    print("\nB. %d episodios seguidos" % args.episodes, flush=True)
    save_times = []
    for k in range(args.episodes):
        n0 = rec_episodes()
        okc, msg = call("/xarm5_freedrive_recorder/start", 15.0)
        if not check("B%d. ~/start aceptado" % k, okc, msg):
            return False
        t0 = time.time()
        w = wait_for(lambda: rec_episodes() > n0 and rec_state() == "IDLE", 90.0)
        check("B%d. episodio guardado solo (episodes %d -> %d)" % (k, n0, rec_episodes()), w >= 0,
              "tardó %.1f s" % (time.time() - t0))
        if w < 0:
            return False
        okh, msg = call("/xarm5_bridge/go_home3", 90.0)
        check("B%d. go_home3 del puente (lo que hace [H][H])" % k, okh, msg)
        spin(1.0)
    jsons = sorted(p for p in dataset_dir.glob("episode_*.json") if ".discard" not in p.name)
    check("B. %d episodios en el dataset" % args.episodes, len(jsons) == args.episodes, "hay %d" % len(jsons))
    rec_log = open(str(tmp / "recorder_1.log")).read()
    stamps = {}
    for m in re.finditer(r"\[(\d+\.\d+)\] \[xarm5_freedrive_recorder\]: (Estado: SAVING|Guardado \S+ \(([\d.]+) MB)", rec_log):
        stamps.setdefault(m.group(2).split()[0], []).append((float(m.group(1)), m.group(3)))
    for i, jp in enumerate(jsons):
        meta = json.loads(jp.read_text())
        row = sched[i]
        stem = jp.stem
        npz = jp.with_suffix(".npz")
        sha = subprocess.run(["sha256sum", "-c", stem + ".sha256"], cwd=str(dataset_dir), capture_output=True, text=True)
        perms = all((p.stat().st_mode & 0o777) == 0o644 for p in (npz, jp, jp.with_suffix(".sha256")))
        label_ok = (meta["schedule"] and int(meta["schedule"]["index"]) == int(row["index"])
                    and meta["label"].startswith("c%d " % int(row["cell"])))
        check("B. %s: auto_hold, auto, qc_ok, programa %s (%s), sha256 y 0644" % (stem, row["index"], meta["label"]),
              meta["stop_reason"] == "auto_hold" and meta["save_trigger"] == "auto" and meta["qc_ok"]
              and label_ok and sha.returncode == 0 and perms,
              "stop=%s trig=%s qc=%s problems=%s sha=%s perms=%s" % (
                  meta["stop_reason"], meta["save_trigger"], meta["qc_ok"], meta["qc"]["problems"], sha.stdout.strip(), perms))
    for (t_s, _), (t_g, mb) in zip(stamps.get("Estado:", []), stamps.get("Guardado", [])):
        save_times.append((t_g - t_s, float(mb)))
    print("  tiempo de guardado por episodio (s, MB npz a %dx%d): %s" % (
        CAM_W, CAM_H, ", ".join("%.2f s / %.1f MB" % x for x in save_times)), flush=True)

    # ---------------- C: latido
    print("\nC. Latido: kill -9 del recolector en RECORDING", flush=True)
    n_before = rec_episodes()
    okc, _ = call("/xarm5_freedrive_recorder/start", 15.0)
    check("C. ~/start aceptado", okc)
    check("C. RECORDING", wait_for(lambda: rec_state() == "RECORDING", 15.0) >= 0)
    spin(2.0)
    reset_marks()
    t_kill = time.time()
    os.kill(rec.pid, signal.SIGKILL)
    rec.wait()
    w_act = wait_for(lambda: st["active_false_t"] is not None, 6.0)
    w_mode = wait_for(lambda: st["mode0_t"] is not None, 6.0)
    t_act = (st["active_false_t"] - t_kill) if st["active_false_t"] else -1
    t_mode = (st["mode0_t"] - t_kill) if st["mode0_t"] else -1
    print("  free_drive_active False a los %.2f s; mode 0 a los %.2f s del kill -9" % (t_act, t_mode), flush=True)
    check("C. free_drive_active False en <= 1.5 s", 0 <= t_act <= 1.5, "%.2f s" % t_act)
    check("C. mode 0 en <= 2.5 s", 0 <= t_mode <= 2.5, "%.2f s" % t_mode)
    rec = start_recorder("2")
    st["rec_t"] = 0.0
    ok = wait_for(lambda: fresh_rec() and rec_state() == "IDLE", 30.0) >= 0
    check("C. recolector relanzado sobre el mismo dataset (bloqueo libre)", ok and rec.poll() is None)
    check("C. el recolector relanzado pide confirmar los frenos de nuevo", confirmed() == "False", confirmed())
    okc, _ = call("/xarm5_freedrive_recorder/confirm_brakes", 10.0)
    check("C. confirm_brakes aceptado (los frenos siguen liberados)", okc)
    check("C. episodios sin cambio tras el kill (%d)" % n_before, rec_episodes() == n_before, "hay %d" % rec_episodes())
    okh, msg = call("/xarm5_bridge/go_home3", 90.0)
    check("C. go_home3", okh, msg)
    spin(1.0)

    # ---------------- D: puente caído
    print("\nD. Puente caído en RECORDING", flush=True)
    okc, _ = call("/xarm5_freedrive_recorder/start", 15.0)
    check("D. ~/start aceptado", okc)
    check("D. RECORDING", wait_for(lambda: rec_state() == "RECORDING", 15.0) >= 0)
    spin(2.0)
    t_kill = time.time()
    os.killpg(bridge.pid, signal.SIGKILL)
    bridge.wait()
    w = wait_for(lambda: st["rec"].get("reason") == "bridge_lost", 10.0)
    t_lost = time.time() - t_kill
    print("  parada por bridge_lost a los %.2f s del kill del puente" % t_lost, flush=True)
    check("D. parada con bridge_lost en <= bridge_status_timeout_s + 1 s (4 s)", w >= 0 and t_lost <= 4.0,
          "%.2f s" % t_lost)
    wait_for(lambda: rec_state() == "REVIEW", 15.0)
    spin(3.0)
    check("D. REVIEW sin guardado automático", rec_state() == "REVIEW" and rec_episodes() == n_before,
          "estado=%s episodios=%d" % (rec_state(), rec_episodes()))
    bridge = start_bridge("2")
    okw = wait_for(lambda: time.time() - st["bridge_t"] < 2.0, 20.0) >= 0
    check("D. puente relanzado", okw)
    reset_marks()
    # El puente recién lanzado publica ~/status antes de tener estado fresco del robot, y free_drive_off se niega con
    # «No recent robot state» (correcto: no puede confirmar el modo). Se reintenta hasta 15 s, como haría el operador.
    t_off = time.time()
    oko, msg = call("/xarm5_bridge/free_drive_off", 30.0)
    while not oko and "No recent robot state" in str(msg) and time.time() - t_off < 15.0:
        spin(0.5)
        oko, msg = call("/xarm5_bridge/free_drive_off", 30.0)
    check("D. free_drive_off del puente relanzado", oko, "%s (%.1f s)" % (msg, time.time() - t_off))
    check("D. robot en mode 0", wait_for(lambda: st["mode"] == 0, 10.0) >= 0, "mode=%s" % st["mode"])
    okd, msg = call("/xarm5_freedrive_recorder/discard", 10.0)
    check("D. ~/discard y vuelta a IDLE", okd and wait_for(lambda: rec_state() == "IDLE", 10.0) >= 0, msg)
    check("D. episodios sin cambio (%d)" % n_before, rec_episodes() == n_before)

    # ---------------- G: freno atascado y modo libre caído al entrar
    print("\nG. Freno atascado y modo libre caído al entrar (C37)", flush=True)
    okh, msg = call("/xarm5_bridge/go_home3", 90.0)       # tras D el brazo quedó lejos de HOME3
    check("G. go_home3 (el inicio exige HOME3)", okh, msg)
    spin(1.0)
    check("G. confirmación vigente antes del fallo", confirmed() == "True", confirmed())
    fault("stuck_brake", True)
    check("G. freno atascado -> la confirmación se invalida sola", wait_for(lambda: confirmed() == "False", 5.0) >= 0,
          confirmed())
    okc, msg = call("/xarm5_freedrive_recorder/confirm_brakes", 10.0)
    check("G. confirm_brakes RECHAZADO con el freno de J3 puesto", not okc and "junta 3" in msg, msg)
    okc, msg = call("/xarm5_freedrive_recorder/start", 15.0)
    check("G. ~/start RECHAZADO con la confirmación invalidada", not okc and "frenos" in msg, msg)
    fault("stuck_brake", False)
    release_and_confirm("G")
    fault("drop_manual_mode", True)
    okc, msg = call("/xarm5_freedrive_recorder/start", 15.0)
    check("G. ~/start aceptado (el fallo aparece después)", okc, msg)
    w = wait_for(lambda: rec_state() == "IDLE" and confirmed() == "False", 20.0)
    check("G. el modo libre cae al entrar -> IDLE sin episodio y confirmación invalidada", w >= 0 and
          rec_episodes() == n_before, "estado=%s confirmada=%s episodios=%d" % (rec_state(), confirmed(), rec_episodes()))
    check("G. robot en mode 0 tras la caída", wait_for(lambda: st["mode"] == 0, 10.0) >= 0, "mode=%s" % st["mode"])
    fault("drop_manual_mode", False)
    release_and_confirm("G2")

    # ---------------- H: reposicionar a mano ([R]) sin grabar
    print("\nH. Reposicionar a mano ([R]): modo libre sin grabar", flush=True)
    okh, msg = call("/xarm5_bridge/go_home3", 90.0)
    check("H. go_home3 (el inicio exige HOME3)", okh, msg)
    spin(1.0)
    check("H. confirmación de frenos vigente", confirmed() == "True", confirmed())
    n_h = rec_episodes()
    okc, msg = call("/xarm5_freedrive_recorder/reposition", 15.0)
    check("H. ~/reposition aceptado en IDLE", okc, msg)
    check("H. REPOSITIONING", wait_for(lambda: rec_state() == "REPOSITIONING", 10.0) >= 0, rec_state())
    check("H. el robot entra al modo 2 y el puente al Free-Drive, sin grabar",
          wait_for(lambda: st["mode"] == 2 and st["active"] is True, 10.0) >= 0, "mode=%s active=%s" % (st["mode"], st["active"]))
    spin(2.0)                                              # hands_off 0.5 s + entry_settle 0.5 s: ya está listo
    check("H. sigue en REPOSITIONING con el latido (sin salir solo)", rec_state() == "REPOSITIONING" and st["active"] is True,
          "estado=%s active=%s" % (rec_state(), st["active"]))
    check("H. reposition de nuevo: suelta el brazo", call("/xarm5_freedrive_recorder/reposition", 15.0)[0])
    check("H. vuelve a IDLE", wait_for(lambda: rec_state() == "IDLE", 15.0) >= 0, rec_state())
    check("H. robot en mode 0 y Free-Drive apagado", wait_for(lambda: st["mode"] == 0 and st["active"] is False, 10.0) >= 0,
          "mode=%s active=%s" % (st["mode"], st["active"]))
    check("H. sin episodios nuevos", rec_episodes() == n_h, "hay %d" % rec_episodes())
    check("H. los frenos siguen confirmados", confirmed() == "True", confirmed())
    # tope de tiempo (reposition_max_s = 6 s en esta cadena)
    okh, msg = call("/xarm5_bridge/go_home3", 90.0)
    spin(1.0)
    okc, msg = call("/xarm5_freedrive_recorder/reposition", 15.0)
    check("H. ~/reposition aceptado (prueba del tope)", okc, msg)
    t0 = time.time()
    w = wait_for(lambda: rec_state() == "REPOSITIONING", 10.0)
    w2 = wait_for(lambda: rec_state() == "IDLE", 25.0)
    dt = time.time() - t0
    log_now = open(str(tmp / "recorder_2.log")).read()
    check("H. el tope de reposition_max_s suelta el brazo solo (%.1f s)" % dt, w >= 0 and w2 >= 0 and 5.0 <= dt <= 20.0
          and "se agotó reposition_max_s" in log_now, "w=%s w2=%s dt=%.1f" % (w, w2, dt))
    check("H. tras el tope: mode 0 y Free-Drive apagado", wait_for(lambda: st["mode"] == 0 and st["active"] is False, 10.0) >= 0,
          "mode=%s active=%s" % (st["mode"], st["active"]))
    # [R] no se permite durante la grabación
    okh, msg = call("/xarm5_bridge/go_home3", 90.0)
    spin(1.0)
    okc, _ = call("/xarm5_freedrive_recorder/start", 15.0)
    check("H. ~/start aceptado", okc)
    check("H. RECORDING", wait_for(lambda: rec_state() == "RECORDING", 15.0) >= 0, rec_state())
    okr, msg = call("/xarm5_freedrive_recorder/reposition", 15.0)
    check("H. ~/reposition RECHAZADO durante la grabación", not okr and "RECORDING" in msg, msg)
    call("/xarm5_freedrive_recorder/stop", 15.0)
    wait_for(lambda: rec_state() in ("REVIEW", "IDLE"), 20.0)
    if rec_state() == "REVIEW":
        call("/xarm5_freedrive_recorder/discard", 10.0)
    check("H. vuelta a IDLE sin episodios nuevos", wait_for(lambda: rec_state() == "IDLE", 15.0) >= 0 and rec_episodes() == n_h,
          "estado=%s episodios=%d" % (rec_state(), rec_episodes()))
    check("H. robot en mode 0", wait_for(lambda: st["mode"] == 0, 10.0) >= 0, "mode=%s" % st["mode"])
    # ~/start (o [Espacio]) dentro de REPOSITIONING: suelta el brazo y, si el inicio es válido, empieza
    okh, msg = call("/xarm5_bridge/go_home3", 90.0)
    spin(1.0)
    okc, msg = call("/xarm5_freedrive_recorder/reposition", 15.0)
    check("H. ~/reposition aceptado (prueba de salir y empezar)", okc, msg)
    wait_for(lambda: rec_state() == "REPOSITIONING", 10.0)
    spin(3.0)                                              # hands_off + entrada + asentamiento: ya está listo
    oks, msg = call("/xarm5_freedrive_recorder/start", 15.0)
    check("H. ~/start en REPOSITIONING suelta el brazo para empezar", oks and "soltando" in msg, msg)
    wait_for(lambda: rec_state() in ("IDLE", "RECORDING"), 20.0)
    if rec_state() == "RECORDING":                         # el brazo aún estaba en HOME3: empezó; se corta y descarta
        call("/xarm5_freedrive_recorder/stop", 15.0)
        wait_for(lambda: rec_state() in ("REVIEW", "IDLE"), 20.0)
        if rec_state() == "REVIEW":
            call("/xarm5_freedrive_recorder/discard", 10.0)
    check("H. vuelta a IDLE, mode 0 y sin episodios nuevos", wait_for(lambda: rec_state() == "IDLE", 15.0) >= 0
          and wait_for(lambda: st["mode"] == 0, 10.0) >= 0 and rec_episodes() == n_h,
          "estado=%s mode=%s episodios=%d" % (rec_state(), st["mode"], rec_episodes()))
    okh, msg = call("/xarm5_bridge/go_home3", 90.0)

    # ---------------- P: vista previa publicada por el recolector (solo con suscriptores)
    print("\nP. Vista previa de la cámara desde el recolector", flush=True)
    from sensor_msgs.msg import CompressedImage
    import cv2 as _cv2
    wait_for(lambda: rec_state() == "IDLE", 10.0)
    topic = "/camera_preview/image/compressed"

    def preview_n():
        return int(st["rec"].get("preview", "-1"))
    n0 = preview_n()
    spin(1.5)
    check("P. sin suscriptores no publica ni codifica (contador %d -> %d)" % (n0, preview_n()),
          n0 >= 0 and preview_n() == n0 and node.count_subscribers(topic) == 0)
    got = []
    sub = node.create_subscription(CompressedImage, topic, lambda m: got.append(m), 1)
    spin(3.0)
    rate = len(got) / 3.0
    ok_img = False
    if got:
        im = _cv2.imdecode(np.frombuffer(bytes(got[-1].data), np.uint8), _cv2.IMREAD_COLOR)
        ok_img = im is not None and im.shape[1] == 320
    check("P. con un suscriptor publica ~5 Hz JPEG de 320 px (%d cuadros, %.1f Hz)" % (len(got), rate),
          3.0 <= rate <= 6.5 and ok_img)
    node.destroy_subscription(sub)
    spin(1.0)
    n1 = preview_n()
    spin(1.5)
    check("P. al irse el suscriptor deja de publicar (contador %d -> %d)" % (n1, preview_n()), preview_n() == n1)

    # ---------------- K: parada manual y cancelar
    print("\nK. Parada manual (siempre REVIEW) y cancelar durante la grabación", flush=True)
    wait_for(lambda: rec_state() == "IDLE", 10.0)
    okh, msg = call("/xarm5_bridge/go_home3", 90.0)
    check("K. go_home3 inicial (el inicio exige HOME3)", okh, msg)
    spin(1.0)
    wait_for(lambda: rec_state() == "IDLE", 10.0)
    n_k = rec_episodes()
    nxt0 = st["rec"].get("next")
    okc, msg = call("/xarm5_freedrive_recorder/start", 20.0)
    check("K. ~/start aceptado (parada manual)", okc, msg)
    check("K. RECORDING", wait_for(lambda: rec_state() == "RECORDING", 20.0) >= 0, rec_state())
    spin(2.0)
    call("/xarm5_freedrive_recorder/stop", 15.0)
    wait_for(lambda: rec_state() == "REVIEW", 20.0)
    spin(4.0)
    check("K. la parada manual queda en REVIEW y no guarda sola", rec_state() == "REVIEW" and rec_episodes() == n_k,
          "estado=%s episodios=%d" % (rec_state(), rec_episodes()))
    okd, msg = call("/xarm5_freedrive_recorder/discard", 10.0)
    check("K. ~/discard desde REVIEW", okd and wait_for(lambda: rec_state() == "IDLE", 10.0) >= 0, msg)
    wait_for(lambda: st["mode"] == 0 and st["active"] is False, 10.0)
    okh, msg = call("/xarm5_bridge/go_home3", 90.0)
    check("K. go_home3 (el inicio exige HOME3)", okh, msg)
    spin(1.0)
    okc, msg = call("/xarm5_freedrive_recorder/start", 20.0)
    check("K. ~/start aceptado (cancelar)", okc, msg)
    check("K. RECORDING", wait_for(lambda: rec_state() == "RECORDING", 20.0) >= 0, rec_state())
    spin(2.0)
    okx, msg = call("/xarm5_freedrive_recorder/cancel", 20.0)
    check("K. ~/cancel aceptado", okx, msg)
    check("K. vuelve a IDLE sin pasar por REVIEW", wait_for(lambda: rec_state() == "IDLE", 20.0) >= 0, rec_state())
    check("K. robot en mode 0 y Free-Drive apagado", wait_for(lambda: st["mode"] == 0 and st["active"] is False, 10.0) >= 0,
          "mode=%s" % st["mode"])
    spin(1.0)
    leftovers = [q.name for q in dataset_dir.iterdir() if q.name.startswith("episode_") and q.name.endswith(".tmp")]
    check("K. cancelar no deja episodio ni temporales y la misma entrada vuelve (%s)" % nxt0,
          rec_episodes() == n_k and not leftovers and st["rec"].get("next") == nxt0,
          "episodios=%d siguiente=%s temporales=%s" % (rec_episodes(), st["rec"].get("next"), leftovers))
    okx, _ = call("/xarm5_freedrive_recorder/cancel", 10.0)
    check("K. ~/cancel RECHAZADO sin grabación", not okx)

    # ---------------- U: deshacer la última demostración ([U][U] = ~/undo_last)
    print("\nU. Deshacer la última demostración guardada", flush=True)
    wait_for(lambda: rec_state() == "IDLE", 10.0)
    last = sorted(p for p in dataset_dir.glob("episode_*.json") if ".discard" not in p.name)[-1]
    last_meta = json.loads(last.read_text())
    before = {q.name: q.read_bytes() for q in dataset_dir.glob(last.stem + ".*")}
    oku, msg = call("/xarm5_freedrive_recorder/undo_last", 15.0)
    marker = dataset_dir / (last.stem + ".discard.json")
    check("U. ~/undo_last aceptado y marcador %s escrito" % marker.name, oku and marker.exists(), msg)
    mk = json.loads(marker.read_text()) if marker.exists() else {}
    check("U. marcador con episodio, entrada del programa, etiqueta, motivo y 0644", mk.get("episode") == last.stem
          and mk.get("schedule_index") == last_meta["schedule"]["index"] and mk.get("label") == last_meta["label"]
          and "deshecho" in mk.get("reason", "") and (marker.stat().st_mode & 0o777) == 0o644, str(mk))
    after = {q.name: q.read_bytes() for q in dataset_dir.glob(last.stem + ".*") if ".discard" not in q.name}
    check("U. npz, json y sha256 intactos", after == before)
    spin(1.0)
    check("U. la misma entrada del programa vuelve a ser la siguiente (#%s)" % last_meta["schedule"]["index"],
          st["rec"].get("next") == "#%d" % last_meta["schedule"]["index"], str(st["rec"]))
    check("U. sigue en IDLE", rec_state() == "IDLE", rec_state())

    # ---------------- parar la cadena ROS antes de procesar
    rclpy.shutdown()
    procs.stop_all()
    return offline(tmp, dataset_dir, args)


def offline(tmp, dataset_dir, args):
    sys.path.insert(0, str(REPO / "tools/xarm5/freedrive"))
    py = [sys.executable]
    fd = "tools/xarm5/freedrive/"

    def run_cmd(cmd, log):
        r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
        (tmp / log).write_text(r.stdout + r.stderr)
        return r

    print("\nE. Armado, desfase y verificación", flush=True)
    dst0 = tmp / "selftest_xarm5.zarr"
    r = run_cmd(py + [fd + "build_freedrive_dataset.py", "--raw", str(dataset_dir), "--dst", str(dst0)], "build0.log")
    check("E. armado inicial (desfase 0)", r.returncode == 0 and dst0.exists(), r.stdout[-300:] + r.stderr[-300:])
    r = run_cmd(py + [fd + "estimate_time_offset.py", "--raw", str(dataset_dir), "--out-dir", str(tmp / "offset")],
                "offset.log")
    off = None
    try:
        summ = json.loads((tmp / "offset/time_offset.json").read_text())["summary"]
        off = float(summ["median_s"])
        print("  desfase estimado: mediana %+.4f s, p10-p90 [%+.4f, %+.4f] s, n=%s" % (
            off, summ["p10_s"], summ["p90_s"], summ.get("n")), flush=True)
    except Exception as exc:  # noqa: BLE001
        print("  no se pudo leer el desfase: %s\n%s" % (exc, r.stdout[-500:] + r.stderr[-500:]))
    check("E. desfase ≈ +%.2f s (|error| <= 0.015 s)" % POSE_DELAY_S, off is not None and abs(off - POSE_DELAY_S) <= 0.015,
          "estimado %s" % off)
    dst = tmp / "selftest_xarm5_offset.zarr"
    r = run_cmd(py + [fd + "build_freedrive_dataset.py", "--raw", str(dataset_dir), "--dst", str(dst),
                      "--robot-time-offset-s", "%.4f" % (off if off is not None else 0.0)], "build1.log")
    check("E. rearmado con el desfase", r.returncode == 0 and dst.exists(), r.stdout[-300:] + r.stderr[-300:])
    ref = REPO / "datasets/demonstrations_real_v8_xarm5_2026-11-27.zarr"
    out_json = tmp / "verify.json"
    r = run_cmd(py + ["tools/xarm5/verify_training_dataset.py", "--dataset", str(dst), "--reference", str(ref),
                      "--require-pose-source", "xarm5_encoders", "--min-done-frames", "15", "--forward",
                      "--out", str(out_json)], "verify.log")
    verdict = ""
    try:
        verdict = json.loads(out_json.read_text()).get("verdict", "")
    except Exception:  # noqa: BLE001
        pass
    print("  veredicto: %s" % verdict, flush=True)
    check("E. verificador: LISTO", verdict.startswith("LISTO"), verdict + " " + r.stdout[-400:])

    print("\nF. Código de tiempo", flush=True)
    import zarr
    from fake_d435i_camera import decode_timecode
    z = zarr.open_group(str(dst), mode="r")
    last_stem = sorted(p for p in dataset_dir.glob("episode_*.json") if ".discard" not in p.name)[-1].stem
    names = sorted(k for k in z.group_keys())
    check("F. episodios armados (%d; el deshecho queda fuera)" % (args.episodes - 1), len(names) == args.episodes - 1,
          "hay %d" % len(names))
    check("F. el armador excluye el episodio con marcador", all(g_ != last_stem for g_ in (z[n].attrs["raw_episode"] for n in names)),
          last_stem)
    for name in names:
        g = z[name]
        raw = np.load(str(dataset_dir / (g.attrs["raw_episode"] + ".npz")))
        r_img, r_st = raw["image"], raw["image_stamp"]
        r_codes = np.array([decode_timecode(im, CAM_W, CAM_H) for im in r_img])
        img, i_st, ts, lost = np.asarray(g["image"]), np.asarray(g["image_stamp"]), np.asarray(g["timestamp"]), np.asarray(g["lost"])
        codes = np.array([decode_timecode(im, CAM_W, CAM_H) for im in img])
        idx = np.searchsorted(r_st, i_st - 1e-6)
        idx = np.clip(idx, 0, len(r_st) - 1)
        same_stamp = bool(np.all(np.abs(r_st[idx] - i_st) < 1e-6))
        match = bool(np.all(codes == r_codes[idx]))
        ok_t = bool(np.all(np.abs(i_st - ts)[lost == 0] <= 0.02 + 1e-9))
        mono = bool(np.all(np.diff(codes.astype(np.int64)) >= 0))
        check("F. %s: código == frame crudo del mismo sello, |image_stamp - t| <= 0.02, índices sin bajar" % name,
              same_stamp and match and ok_t and mono,
              "sello=%s código=%s tol=%s mono=%s (%d frames, %d perdidos)" % (same_stamp, match, ok_t, mono, len(codes), int(lost.sum())))
    return True


if __name__ == "__main__":
    main()
