"""Etapa C, vigilante: espera a que la política termine el RESET, registra el TCP y desarma el puente si la brida baja
de --z-min, si el puente o el driver reportan un error, al pasar --max-s segundos de inferencia o 2 s después de la
parada automática. Al final SIEMPRE desarma (sin frenos: el brazo queda sostenido en modo posición) y guarda un frame."""
import argparse, json, os, time
import numpy as np, rclpy, cv2
from rclpy.node import Node
from std_msgs.msg import Float32
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from rcl_interfaces.msg import Log
from std_srvs.srv import Trigger
from rcl_interfaces.srv import GetParameters
from rcl_interfaces.msg import ParameterType
import tf2_ros
from depth_capture import DepthCache, save_depth, save_camera_info, tcp_pose, save_pose_json
from quick_precheck import quick_failures
ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/vtrials/policy.log")
ap.add_argument("--max-s", type=float, default=45.0)
ap.add_argument("--z-min", type=float, default=0.15)
# Flujo rápido (servidor de política ya lanzado): solo cuenta el log después de --log-offset y el episodio lo inicia
# este vigilante con /policy_node/start_episode. Sin estas opciones el comportamiento es el de siempre.
ap.add_argument("--log-offset", type=int, default=0)
ap.add_argument("--start-episode", action="store_true")
# QUICK=1: la pre-captura (pre.png, pre_depth.png, camera_info.json, pre_tcp_pose.json) y el prechequeo mínimo
# (imagen y TCP a <= 20 mm de HOME3) los hace este vigilante, con el puente ya armado y el brazo quieto
ap.add_argument("--quick-precheck", action="store_true")
# Parada suave pedida por el usuario (run_trial_fast.sh stop crea este archivo); se borra al empezar
ap.add_argument("--stop-file", default="/tmp/vtrials/STOP_TRIAL")
# Valores de respaldo del seguimiento del done si /policy_node no responde al servicio de parámetros
ap.add_argument("--done-threshold", type=float, default=0.60)
ap.add_argument("--done-patience", type=int, default=5)
a = ap.parse_args()
rclpy.init(); n = Node("stageC_monitor")
buf = tf2_ros.Buffer(); tf2_ros.TransformListener(buf, n)
done, warns, imgs = [], [], {}
series = {"target_raw": [], "target": [], "preview": []}   # serie temporal completa para la gráfica de control
P = lambda m: (time.time(), m.pose.position.x, m.pose.position.y, m.pose.position.z)  # noqa: E731
for key, topic in (("target_raw", "/target_frame_raw"), ("target", "/target_frame"),
                   ("preview", "/xarm5_bridge/command_preview")):
    n.create_subscription(PoseStamped, topic, lambda m, k=key: series[k].append(P(m)), 100)
n.create_subscription(Float32, "/policy/metrics/done_flag", lambda m: done.append((time.time(), float(m.data))), 50)
def log_cb(m):
    if m.level >= 30 and m.name in ("xarm5_bridge", "ufactory_driver", "policy_node", "pose_smoother"):
        warns.append((time.time(), int(m.level), m.name, m.msg[:160]))
n.create_subscription(Log, "/rosout", log_cb, 100)
n.create_subscription(Image, "/camera/camera/color/image_raw", lambda m: imgs.__setitem__("last", m), 2)
for _f in ("final_depth.png", "final_tcp_pose.json", "tcp_pose.npy"):  # sin restos de un intento anterior
    try:
        os.remove("/tmp/vtrials/" + _f)
    except OSError:
        pass
cli = n.create_client(Trigger, "/xarm5_bridge/disarm")
def policy_params(names, timeout=2.0):
    """Lee parámetros de /policy_node con el servicio GetParameters; {} si no responde (nunca lanza)."""
    try:
        gc = n.create_client(GetParameters, "/policy_node/get_parameters")
        if not gc.wait_for_service(timeout_sec=timeout):
            return {}
        req = GetParameters.Request(); req.names = list(names)
        fut = gc.call_async(req); rclpy.spin_until_future_complete(n, fut, timeout_sec=timeout)
        out = {}
        for name, v in zip(names, fut.result().values if fut.result() else []):
            if v.type == ParameterType.PARAMETER_BOOL:
                out[name] = bool(v.bool_value)
            elif v.type == ParameterType.PARAMETER_INTEGER:
                out[name] = int(v.integer_value)
            elif v.type == ParameterType.PARAMETER_DOUBLE:
                out[name] = float(v.double_value)
        return out
    except Exception:
        return {}
def logtxt():
    try:
        if a.log_offset:
            with open(a.log, "rb") as fh:
                fh.seek(a.log_offset)
                return fh.read().decode(errors="ignore")
        return open(a.log, errors="ignore").read()
    except OSError:
        return ""
quick_s = None
if a.start_episode:
    def abort_start(msg):
        """Falla al iniciar el episodio: desarma, deja el error en monitor.json y sale con código 1."""
        cli.wait_for_service(timeout_sec=3.0)
        fd = cli.call_async(Trigger.Request()); rclpy.spin_until_future_complete(n, fd, timeout_sec=5.0)
        dm = fd.result().message if fd.result() else "SIN RESPUESTA"
        print(f"[vigilante] ERROR: {msg} | disarm: {dm}", flush=True)
        open("/tmp/vtrials/monitor.json", "w").write(json.dumps(
            {"reason": msg, "disarm": dm, "error": True, "quick_start": bool(a.quick_precheck),
             "quick_precheck_s": quick_s}, ensure_ascii=False))
        n.destroy_node(); rclpy.shutdown(); raise SystemExit(1)
    # Suscripciones listas y al menos un TF, para que la grabación del TCP empiece antes del episodio
    t_tf = time.time()
    while time.time() - t_tf < 15.0:
        rclpy.spin_once(n, timeout_sec=0.1)
        if time.time() - t_tf > 1.0 and buf.can_transform("link_base", "xarm_tcp", rclpy.time.Time()):
            break
    else:
        abort_start("sin TF link_base->xarm_tcp antes de iniciar el episodio")
    if a.quick_precheck:
        t_q = time.time()
        for _f in ("pre.png", "pre_depth.png", "camera_info.json", "pre_tcp_pose.json"):  # sin restos
            try:
                os.remove("/tmp/vtrials/" + _f)
            except OSError:
                pass
        t_i = time.time()
        while "last" not in imgs and time.time() - t_i < 2.0:
            rclpy.spin_once(n, timeout_sec=0.05)
        m0 = imgs.get("last")
        if m0 is not None:
            im0 = np.frombuffer(bytes(m0.data), np.uint8).reshape(m0.height, m0.width, -1)
            cv2.imwrite("/tmp/vtrials/pre.png", cv2.cvtColor(im0, cv2.COLOR_RGB2BGR))
        # Profundidad y camera_info (opcionales, máx. 1 s); las suscripciones se destruyen antes del episodio
        try:
            dc0 = DepthCache(n)
            t_d0 = time.time()
            while time.time() - t_d0 < 1.0 and not (dc0.frames and dc0.info is not None):
                rclpy.spin_once(n, timeout_sec=0.05)
            if m0 is not None:
                save_depth(dc0, m0, "/tmp/vtrials/pre_depth.png")
            save_camera_info(dc0, "/tmp/vtrials/camera_info.json")
            dc0.close(n)
        except Exception as e:  # noqa: BLE001
            print("AVISO: pre-captura de profundidad fallo: %s" % e, flush=True)
        pose0 = tcp_pose(buf, rclpy.time.Time(), time.time())
        save_pose_json(pose0, "/tmp/vtrials/pre_tcp_pose.json")
        quick_s = round(time.time() - t_q, 2)
        fails = quick_failures(m0 is not None, None if pose0 is None else pose0["position_xyz_m"])
        if fails:
            abort_start("chequeo rápido falló: " + "; ".join(fails))
        print(f"[vigilante] chequeo rápido OK en {quick_s:.2f} s", flush=True)
    cs = n.create_client(Trigger, "/policy_node/start_episode")
    if not cs.wait_for_service(timeout_sec=5.0):
        abort_start("/policy_node/start_episode no disponible")
    fs = cs.call_async(Trigger.Request()); rclpy.spin_until_future_complete(n, fs, timeout_sec=5.0)
    if not fs.result() or not fs.result().success:
        abort_start("start_episode falló: " + (fs.result().message if fs.result() else "SIN RESPUESTA"))
    print(f"[vigilante] episodio iniciado: {fs.result().message}", flush=True)
# Archivo de parada: un resto de un intento anterior no debe terminar este
try:
    os.remove(a.stop_file)
except OSError:
    pass
# Umbral y paciencia REALES del auto-stop (del nodo); si no responde, los argumentos
pp = policy_params(("neural_auto_stop_threshold", "neural_auto_stop_patience_steps", "enable_neural_auto_stop"))
done_thr = float(pp.get("neural_auto_stop_threshold", a.done_threshold))
done_pat = int(pp.get("neural_auto_stop_patience_steps", a.done_patience))
auto_stop_enabled = pp.get("enable_neural_auto_stop")
done_cross_s, done_run, n_done_seen = None, 0, 0
t_wait = time.time()
while "RESET finalizado" not in logtxt():
    rclpy.spin_once(n, timeout_sec=0.1)
    if time.time() - t_wait > 120 or os.path.exists(a.stop_file):   # la parada también vale durante el RESET
        break
t0 = time.time(); print(f"[vigilante] inferencia iniciada", flush=True)
tcp, tcp_pose_rows, reason, t_auto = [], [], None, None
last_print = 0
while True:
    rclpy.spin_once(n, timeout_sec=0.02)
    now = time.time()
    try:
        tr = buf.lookup_transform("link_base", "xarm_tcp", rclpy.time.Time())
        p = (tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z)
        if not tcp or tcp[-1][1:] != p:
            tcp.append((now - t0,) + p)
            r = tr.transform.rotation
            tcp_pose_rows.append((now - t0,) + p + (r.x, r.y, r.z, r.w))
    except Exception:
        pass
    # Seguimiento del done: primera vez que queda >= umbral durante done_pat muestras seguidas
    while n_done_seen < len(done):
        t_d, v_d = done[n_done_seen]; n_done_seen += 1
        if t_d < t0:
            continue
        done_run = done_run + 1 if v_d >= done_thr else 0
        if done_cross_s is None and done_run >= done_pat:
            done_cross_s = t_d - t0
            print(f"[vigilante] done >= {done_thr:g} x {done_pat} a los {done_cross_s:.1f} s", flush=True)
    if os.path.exists(a.stop_file):
        reason = "parada pedida por el usuario"
        try:
            os.remove(a.stop_file)
        except OSError:
            pass
        break
    if tcp and tcp[-1][3] < a.z_min:
        reason = f"VIGILANTE: brida a z={tcp[-1][3]:.3f} m < {a.z_min} m"; break
    if any(w[1] >= 40 and w[2] in ("xarm5_bridge", "ufactory_driver") and w[0] >= t0 for w in warns):
        reason = "ERROR del puente o del driver: " + [w for w in warns if w[1] >= 40][-1][3]; break
    if t_auto is None and int(now * 2) != int((now - 0.02) * 2) and "Auto-Stop Neuronal Activado" in logtxt():
        t_auto = now - t0; print(f"[vigilante] parada automática a los {t_auto:.1f} s", flush=True)
    if t_auto is not None and now - t0 > t_auto + 2.0:
        reason = "parada automática de la política"; break
    if now - t0 > a.max_s:
        reason = f"tiempo máximo ({a.max_s:.0f} s)"; break
    if now - last_print > 3 and tcp:
        last_print = now
        print(f"[vigilante] t={now - t0:5.1f}s TCP=({tcp[-1][1]:.3f}, {tcp[-1][2]:.3f}, {tcp[-1][3]:.3f}) "
              f"done={'-' if not done else format(done[-1][1], '.2f')}", flush=True)
# Desarmar SIEMPRE (no frena ni deshabilita motores: el puente vuelve a modo posición y el brazo queda sostenido)
cli.wait_for_service(timeout_sec=3.0)
f = cli.call_async(Trigger.Request()); rclpy.spin_until_future_complete(n, f, timeout_sec=5.0)
disarm_msg = f.result().message if f.result() else "SIN RESPUESTA"
print(f"[vigilante] fin: {reason} | disarm: {disarm_msg}", flush=True)
t_end = time.time()
while "last" not in imgs and time.time() - t_end < 3:
    rclpy.spin_once(n, timeout_sec=0.1)
if "last" in imgs:
    m = imgs["last"]
    im = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)
    cv2.imwrite("/tmp/vtrials/final.png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
# Profundidad final y pose del TCP; sin profundidad se avisa y se sigue. La suscripcion a la profundidad se crea
# recien aqui, con el brazo ya detenido: durante el intento cargaria el bucle del vigilante (piso de seguridad).
try:
    dcache = DepthCache(n)
    t_d = time.time()
    while time.time() - t_d < 2.0 and not (dcache.frames and dcache.info is not None):
        rclpy.spin_once(n, timeout_sec=0.05)
    save_depth(dcache, imgs.get("last"), "/tmp/vtrials/final_depth.png")
    save_pose_json(tcp_pose(buf, rclpy.time.Time(), time.time()), "/tmp/vtrials/final_tcp_pose.json")
    if not os.path.exists("/tmp/vtrials/camera_info.json"):
        save_camera_info(dcache, "/tmp/vtrials/camera_info.json")
except Exception as e:  # noqa: BLE001
    print("AVISO: captura de profundidad/pose final fallo: %s" % e, flush=True)
T = np.array(tcp)
res = {"quick_start": bool(a.quick_precheck), "quick_precheck_s": quick_s, "reason": reason, "disarm": disarm_msg, "inference_s": round(time.time() - t0, 1), "autostop_s": t_auto,
       "done_cross_s": None if done_cross_s is None else round(done_cross_s, 2), "auto_stop_enabled": auto_stop_enabled}
if len(T) > 1:
    v = np.linalg.norm(np.diff(T[:, 1:], axis=0), axis=1) / np.maximum(np.diff(T[:, 0]), 1e-3)
    res.update({"tcp_start": np.round(T[0, 1:], 4).tolist(), "tcp_end": np.round(T[-1, 1:], 4).tolist(),
                "displacement_mm": np.round((T[-1, 1:] - T[0, 1:]) * 1000, 1).tolist(),
                "path_mm": round(float(np.linalg.norm(np.diff(T[:, 1:], axis=0), axis=1).sum() * 1000), 1),
                "z_min": round(float(T[:, 3].min()), 4), "speed_p95_mm_s": round(float(np.percentile(v, 95) * 1000), 1)})
D = np.array(done)
if len(D):
    res["done_max"] = round(float(D[:, 1].max()), 3)
seen = {}
for w in warns:
    seen[(w[2], w[3][:90])] = seen.get((w[2], w[3][:90]), 0) + 1
res["warnings"] = [f"{k[0]} x{c}: {k[1]}" for k, c in list(seen.items())[:8]]
np.save("/tmp/vtrials/tcp.npy", T)
np.save("/tmp/vtrials/tcp_pose.npy", np.array(tcp_pose_rows, dtype=float).reshape(-1, 8))
# Serie temporal para tools/xarm5/plot_real_trial.py (tiempo relativo al inicio de la inferencia)
rel = lambda rows: (np.array(rows, dtype=float) - np.array([t0] + [0.0] * (len(rows[0]) - 1))) if rows else np.zeros((0, 4))  # noqa: E731
np.savez("/tmp/vtrials/timeseries.npz", tcp=T if len(T) else np.zeros((0, 4)), target_raw=rel(series["target_raw"]),
         target=rel(series["target"]), preview=rel(series["preview"]),
         done=(np.array(done, dtype=float) - np.array([t0, 0.0])) if done else np.zeros((0, 2)))
print(json.dumps(res, ensure_ascii=False))
open("/tmp/vtrials/monitor.json", "w").write(json.dumps(res, ensure_ascii=False))
n.destroy_node(); rclpy.shutdown()
