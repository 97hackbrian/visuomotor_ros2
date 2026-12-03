#!/usr/bin/env python3
"""Comprobación de integración del Free-Drive del puente xArm5 contra el driver falso (sin hardware).

Lanza como subprocesos (grupo de procesos propio, se matan al final) tools/xarm5/fake_xarm_driver.py y
``xarm5_real.launch.py start_driver:=false ... dry_run:=false`` con un YAML temporal con los valores de prueba, y
recorre los escenarios A (deshabilitado), B (carga sin medir) y C (habilitado y medido: latido, duración máxima,
límite de junta, error, salida del modo, pérdida de estado y puente armado). Salida 0 solo si todo pasa.

Uso (dentro del contenedor, desde /ros):
    source /opt/ros/jazzy/setup.bash && source /tmp/xarm_ws/install/setup.bash && source install/setup.bash
    python3 tools/xarm5/freedrive/check_freedrive_bridge.py [--domain 77]
Usa su propio ROS_DOMAIN_ID y ROS_LOCALHOST_ONLY=1 para no chocar con nada.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
SOURCE = ("source /opt/ros/jazzy/setup.bash; source /tmp/xarm_ws/install/setup.bash 2>/dev/null; "
          f"source {REPO}/install/setup.bash; ")
HOME3_POSE = [150.09, 0.0, 750.0, 3.10176, -0.42961, -0.01136]
HOME3_JOINTS = [-0.03414, -0.73289, -1.61376, 1.91852, -0.00825]
RESULTS = []


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'OK' if ok else 'FALLA'}] {name}" + (f"  ({detail})" if detail and not ok else ""), flush=True)
    return ok


class Procs:
    def __init__(self, env):
        self.env, self.items = env, []

    def start(self, cmd: str, log: str):
        f = open(log, "w")
        p = subprocess.Popen(["bash", "-c", SOURCE + "exec " + cmd], env=self.env, stdout=f, stderr=subprocess.STDOUT,
                             start_new_session=True, cwd=str(REPO))
        self.items.append((p, f))
        return p

    @staticmethod
    def stop(p, f):
        for sig, wait in ((signal.SIGINT, 5.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                break
            try:
                p.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue
        f.close()

    def stop_proc(self, p):
        for item in list(self.items):
            if item[0] is p:
                self.stop(*item)
                self.items.remove(item)

    def stop_all(self):
        for item in reversed(self.items):
            self.stop(*item)
        self.items.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=77)
    ap.add_argument("--keep-logs", default="", help="carpeta donde copiar los logs (por defecto, temporal)")
    args = ap.parse_args()
    os.environ["ROS_DOMAIN_ID"] = str(args.domain)
    os.environ["ROS_LOCALHOST_ONLY"] = "1"

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import Bool, Empty, String
    from std_srvs.srv import SetBool, Trigger
    from xarm_msgs.srv import SetFloat32List, SetInt16

    from ament_index_python.packages import get_package_share_directory

    base_yaml = yaml.safe_load(open(f"{get_package_share_directory('visuomotor_bringup')}/config/xarm5/"
                                    "xarm5_real_params.yaml"))
    tmp = tempfile.mkdtemp(prefix="fd_check_")

    def write_params(name, **bridge_overrides):
        cfg = copy.deepcopy(base_yaml)
        cfg["xarm5_bridge"]["ros__parameters"].update(bridge_overrides)
        path = os.path.join(tmp, name)
        yaml.safe_dump(cfg, open(path, "w"))
        return path

    rclpy.init()
    node = Node("freedrive_checker")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    st = {"active": None, "status": "", "hb": False, "last_hb": 0.0}
    node.create_subscription(Bool, "/xarm5_bridge/free_drive_active", lambda m: st.update(active=m.data), latched)
    node.create_subscription(String, "/xarm5_bridge/status", lambda m: st.update(status=m.data), 10)
    hb_pub = node.create_publisher(Empty, "/xarm5_freedrive/heartbeat", 10)

    def spin(seconds: float, hb: bool = False):
        end = time.time() + seconds
        while time.time() < end:
            if hb and time.time() - st["last_hb"] >= 0.1:
                hb_pub.publish(Empty())
                st["last_hb"] = time.time()
            rclpy.spin_once(node, timeout_sec=0.02)

    def wait_for(cond, timeout: float, hb: bool = False) -> float:
        """Segundos hasta que cond() sea cierta, o -1 si vence el plazo."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cond():
                return time.time() - t0
            spin(0.05, hb)
        return -1.0

    def call(srv_type, name, req=None, timeout=20.0):
        cli = node.create_client(srv_type, name)
        if not cli.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(f"service {name} not available")
        fut = cli.call_async(req if req is not None else srv_type.Request())
        t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout:
            rclpy.spin_once(node, timeout_sec=0.02)
        if not fut.done():
            raise RuntimeError(f"timeout calling {name}")
        return fut.result()

    def stats():
        return json.loads(call(Trigger, "/fake_xarm/get_stats").message)

    def fault(name, value):
        req = SetBool.Request()
        req.data = value
        call(SetBool, f"/fake_xarm/{name}", req)

    def force_mode(mode):
        req = SetInt16.Request()
        req.data = mode
        call(SetInt16, "/fake_xarm/force_mode", req)

    def set_joints(vals):
        req = SetFloat32List.Request()
        req.datas = [float(v) for v in vals]
        call(SetFloat32List, "/fake_xarm/set_joints", req)

    def fd(name):
        return call(Trigger, f"/xarm5_bridge/{name}")

    def reason():
        txt = st["status"]
        return txt.split("free_drive_exit_reason=")[-1].split()[0] if "free_drive_exit_reason=" in txt else ""

    def has_reason(sub: str) -> bool:
        """El ~/status sale a 1 Hz: espera hasta 3 s a que el motivo de salida lo contenga."""
        return wait_for(lambda: sub in reason(), 3.0) >= 0

    def reset_fake():
        fault("inject_error", False)
        fault("pause_states", False)
        force_mode(0)
        set_joints(HOME3_JOINTS)
        spin(0.3)

    procs = Procs(dict(os.environ))
    keep = args.keep_logs or tmp
    os.makedirs(keep, exist_ok=True)
    driver = None

    def launch_bridge(params_path, tag, extra=""):
        p = procs.start("ros2 launch visuomotor_bringup xarm5_real.launch.py start_driver:=false "
                        "start_smoother:=false start_rsp:=false start_teleop:=false dry_run:=false "
                        f"gripper_type:=none params_file:={params_path} {extra}", os.path.join(keep, f"bridge_{tag}.log"))
        st["status"] = ""
        ok = wait_for(lambda: "robot_state_age_s=0." in st["status"], 25.0) >= 0
        if not ok:
            print(f"  (bridge {tag} did not report a fresh state; see {keep}/bridge_{tag}.log)")
        spin(0.5)
        return p

    try:
        driver = procs.start(
            f"python3 {REPO}/tools/xarm5/fake_xarm_driver.py --ros-args "
            f"-p initial_pose_mm_rad:='{HOME3_POSE}' -p home_pose_mm_rad:='{HOME3_POSE}' "
            f"-p initial_joints_rad:='{HOME3_JOINTS}'", os.path.join(keep, "driver.log"))
        spin(2.0)

        # ---------------------------------------------------------------- A: deshabilitado
        print("A. free_drive_enabled=false")
        bridge = launch_bridge(write_params("a.yaml", free_drive_enabled=False, free_drive_payload_measured=True,
                                            free_drive_tcp_load_kg=0.25), "A")
        before = stats()
        r = fd("free_drive_on")
        after = stats()
        check("A: free_drive_on rejected", not r.success and "disabled" in r.message, r.message)
        check("A: driver mode and set_mode calls unchanged", after["mode"] == before["mode"]
              and after["set_mode"] == before["set_mode"], f"{before['set_mode']} -> {after['set_mode']}")
        services = ""
        for _ in range(3):  # el descubrimiento de la CLI puede tardar
            services = subprocess.run(["bash", "-c", SOURCE + "ros2 service list --no-daemon --spin-time 3"],
                                      env=dict(os.environ), capture_output=True, text=True, timeout=40).stdout
            if "/xarm5_bridge/free_drive_on" in services:
                break
        check("service list shows ~/free_drive_on and ~/free_drive_off",
              "/xarm5_bridge/free_drive_on" in services and "/xarm5_bridge/free_drive_off" in services)
        check("A: status has the new fields", "free_drive=False free_drive_enabled=False" in st["status"],
              st["status"][-160:])
        procs.stop_proc(bridge)

        # A2: el argumento de launch free_drive_enabled:=true sobrescribe el YAML (false)
        print("A2. launch free_drive_enabled:=true overrides the YAML (false)")
        reset_fake()
        bridge = launch_bridge(write_params("a2.yaml", free_drive_enabled=False), "A2", "free_drive_enabled:=true")
        check("A2: status free_drive_enabled=True", wait_for(lambda: "free_drive_enabled=True" in st["status"],
                                                             4.0) >= 0, st["status"][-120:])
        procs.stop_proc(bridge)

        # ---------------------------------------------------------------- B: carga sin medir
        print("B. enabled but payload_measured=false")
        reset_fake()
        bridge = launch_bridge(write_params("b.yaml", free_drive_enabled=True, free_drive_payload_measured=False,
                                            free_drive_tcp_load_kg=0.25), "B")
        before = stats()
        r = fd("free_drive_on")
        after = stats()
        check("B: free_drive_on rejected (payload not measured)", not r.success and "measured" in r.message, r.message)
        check("B: driver mode unchanged", after["mode"] == before["mode"] and after["set_mode"] == before["set_mode"])
        procs.stop_proc(bridge)

        # ---------------------------------------------------------------- C: habilitado y medido
        print("C. enabled + payload measured (0.25 kg, CoG [60,-15,25], sensitivity 3, heartbeat 1.0 s, max 8 s)")
        reset_fake()
        bridge = launch_bridge(write_params(
            "c.yaml", free_drive_enabled=True, free_drive_payload_measured=True, free_drive_set_tcp_load=True,
            free_drive_tcp_load_kg=0.25, free_drive_tcp_load_cog_mm=[60.0, -15.0, 25.0],
            free_drive_teach_sensitivity=3, free_drive_heartbeat_timeout_s=1.0, free_drive_max_duration_s=8.0,
            free_drive_confirm_timeout_s=3.0), "C")
        spin(1.0)
        check("C: ~/free_drive_active latched False at start", st["active"] is False, str(st["active"]))

        before = stats()
        r = fd("free_drive_off")
        after = stats()
        check("C: free_drive_off while inactive -> success, no changes", r.success and after["set_mode"] == before[
            "set_mode"], r.message)

        # heartbeat perdido
        r = fd("free_drive_on")
        s1 = stats()
        check("C: free_drive_on without heartbeat -> success", r.success and "FREE-DRIVE ACTIVE" in r.message,
              r.message)
        check("C: set_tcp_load(0.25, [60,-15,25]) reached the driver",
              s1["tcp_load"] == [0.25, [60.0, -15.0, 25.0]], str(s1["tcp_load"]))
        check("C: set_teach_sensitivity(3) reached the driver", s1["teach_sensitivity"] == 3)
        check("C: driver in mode 2", s1["mode"] == 2 and s1["set_mode"][-1] == 2, str(s1["mode"]))
        check("C: ~/free_drive_active True", wait_for(lambda: st["active"] is True, 2.0) >= 0)
        t = wait_for(lambda: stats()["mode"] == 0, 5.0)
        check("C: no heartbeat -> exits by itself in <= 2.5 s (mode 0)", 0 <= t <= 2.5, f"{t:.2f} s")
        check("C: active False and exit reason heartbeat", wait_for(lambda: st["active"] is False
                                                                     and "heartbeat" in reason(), 2.5) >= 0, reason())

        # con latido sigue activo; arm y go_home3 rechazados; off
        r = fd("free_drive_on")
        check("C: free_drive_on with heartbeat -> success", r.success, r.message)
        spin(3.0, hb=True)
        check("C: heartbeat at 10 Hz keeps it active for 3 s", st["active"] is True and stats()["mode"] == 2)
        r_arm, r_home = fd("arm"), fd("go_home3")
        check("C: ~/arm rejected while active", not r_arm.success and "Free-drive active" in r_arm.message,
              r_arm.message)
        check("C: ~/go_home3 rejected while active", not r_home.success and "Free-drive active" in r_home.message,
              r_home.message)
        r = fd("free_drive_off")
        s2 = stats()
        check("C: free_drive_off -> success, mode 0", r.success and s2["mode"] == 0 and s2["set_mode"][-1] == 0,
              r.message)
        check("C: active False after off, reason requested",
              wait_for(lambda: st["active"] is False and reason() == "requested", 2.5) >= 0, reason())
        r = fd("free_drive_off")
        check("C: second free_drive_off -> success 'not active'", r.success, r.message)

        # duración máxima
        reset_fake()
        r = fd("free_drive_on")
        t = wait_for(lambda: st["active"] is False, 12.0, hb=True)
        check("C: maximum duration (8 s) exits", r.success and 7.0 <= t <= 10.5 and has_reason("maximum"),
              f"{t:.1f} s, {reason()}")
        check("C: driver back in mode 0 after maximum duration", wait_for(lambda: stats()["mode"] == 0, 3.0) >= 0)

        # junta cerca del límite
        reset_fake()
        r = fd("free_drive_on")
        spin(1.0, hb=True)
        set_joints([HOME3_JOINTS[0], HOME3_JOINTS[1], 0.15, HOME3_JOINTS[3], HOME3_JOINTS[4]])
        t = wait_for(lambda: st["active"] is False, 3.0, hb=True)
        check("C: joint near its limit exits", r.success and t >= 0 and has_reason("joint"), f"{t:.2f} s, {reason()}")
        check("C: driver back in mode 0 after joint limit", wait_for(lambda: stats()["mode"] == 0, 3.0) >= 0)

        # error inyectado: sale sin pedir set_mode
        reset_fake()
        r = fd("free_drive_on")
        spin(1.0, hb=True)
        n_before = len(stats()["set_mode"])
        fault("inject_error", True)
        t = wait_for(lambda: st["active"] is False, 3.0, hb=True)
        spin(0.7, hb=True)
        s3 = stats()
        check("C: controller error exits", r.success and t >= 0 and has_reason("controller_error"),
              f"{t:.2f} s, {reason()}")
        check("C: error exit did NOT call set_mode", len(s3["set_mode"]) == n_before, str(s3["set_mode"][n_before:]))
        fault("inject_error", False)
        reset_fake()

        # el robot deja el modo manual
        r = fd("free_drive_on")
        spin(1.0, hb=True)
        n_before = len(stats()["set_mode"])
        force_mode(0)
        t = wait_for(lambda: st["active"] is False, 3.0, hb=True)
        check("C: robot left manual mode -> inactive without calling set_mode",
              r.success and t >= 0 and has_reason("left_manual_mode") and len(stats()["set_mode"]) == n_before,
              f"{t:.2f} s, {reason()}")

        # pérdida del estado
        reset_fake()
        r = fd("free_drive_on")
        spin(1.0, hb=True)
        fault("pause_states", True)
        t = wait_for(lambda: st["active"] is False, 4.0, hb=True)
        check("C: robot state lost exits", r.success and t >= 0 and has_reason("robot_state_lost"),
              f"{t:.2f} s, {reason()}")
        spin(1.0)
        fault("pause_states", False)
        spin(1.0)
        check("C: after state lost the exit asked set_mode(0)", stats()["set_mode"][-1] == 0)

        # vuelta a modo posición rechazada por el controlador (refuse_set_mode)
        reset_fake()
        r = fd("free_drive_on")
        spin(1.0, hb=True)
        fault("refuse_set_mode", True)
        r_off = fd("free_drive_off")
        check("C: refused set_mode -> free_drive_off fails with the recovery message",
              r.success and not r_off.success and "emergency" in r_off.message and "emergency-exit" in r_off.message
              and "mode=2" in r_off.message, r_off.message)
        check("C: flag stays True and ~/free_drive_active True", wait_for(lambda: st["active"] is True, 2.0) >= 0)
        r_arm = fd("arm")
        check("C: ~/arm still rejected after the failed exit", not r_arm.success and "Free-drive active" in r_arm.message,
              r_arm.message)
        n0 = stats()["set_mode_refused"]
        spin(3.2)  # sin latido: el vigilante reintenta (como mucho una vez por timeout de latido)
        n1 = stats()["set_mode_refused"]
        check("C: without heartbeat the watchdog retries (set_mode refused again, bounded rate)",
              2 <= n1 - n0 <= 6 and stats()["mode"] == 2 and st["active"] is True, f"{n0} -> {n1}")
        fault("refuse_set_mode", False)
        t = wait_for(lambda: st["active"] is False and stats()["mode"] == 0, 5.0)
        check("C: refusal removed -> retry succeeds, active False, mode 0", t >= 0, f"mode={stats()['mode']}")
        r_arm = fd("arm")
        check("C: ~/arm accepted again after recovery", r_arm.success, r_arm.message)
        fd("disarm")

        # free_drive_on: set_mode rechazado desde el principio (camino fail(), robot sigue en modo 0)
        reset_fake()
        fault("refuse_set_mode", True)
        before = stats()["mode"]
        r = fd("free_drive_on")
        check("C: free_drive_on with set_mode refused -> fails, flag False, mode unchanged",
              not r.success and st["active"] is False and stats()["mode"] == before, r.message)
        fault("refuse_set_mode", False)

        # el controlador saca del modo 2 justo después de entrar (brazo agarrado: C37): no se da por activo
        reset_fake()
        fault("drop_manual_mode", True)
        r = fd("free_drive_on")
        s4 = stats()
        check("C: mode dropped right after entry -> free_drive_on fails (hands-off message), flag False",
              not r.success and "dropped right after entry" in r.message and "C37" in r.message
              and "hands OFF" in r.message and st["active"] is not True, r.message)
        check("C: after the drop the driver is back in mode 0", s4["mode"] == 0 and s4["set_mode"][-1] == 0,
              f"mode={s4['mode']} set_mode={s4['set_mode'][-3:]}")
        fault("drop_manual_mode", False)

        # armado: free_drive_on rechazado
        reset_fake()
        spin(1.0)
        r_arm = fd("arm")
        r = fd("free_drive_on")
        check("C: armed -> free_drive_on rejected", r_arm.success and not r.success and "Disarm" in r.message,
              f"{r_arm.message} / {r.message}")
        fd("disarm")
        final = st["status"]
        check("C: status exposes free_drive fields", all(k in final for k in (
            "free_drive=", "free_drive_enabled=True", "payload_measured=True", "free_drive_age_s=",
            "free_drive_exit_reason=")), final[-200:])
    except Exception as exc:  # noqa: BLE001
        check(f"unexpected exception: {exc!r}", False)
    finally:
        procs.stop_all()
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass

    failed = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} OK" + (f" | FAILED: {failed}" if failed else "")
          + f" | logs: {keep}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
