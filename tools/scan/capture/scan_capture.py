#!/usr/bin/env python3
"""Escaneo de una herramienta con la D435i: el modelo crece en pantalla y muestra qué falta; al terminar, las tomas quedan
listas para el refinado en el escritorio (splat + malla).

    # en vivo (contenedor de escaneo; la cámara corre con el perfil de escaneo en su contenedor)
    python3 tools/scan/capture/scan_capture.py --tool rociador --peso-g 412 --cotas "largo=231.5,ancho=88.0"
    # sin cámara, con una captura guardada (prueba): mide contra la malla exacta
    python3 tools/scan/capture/scan_capture.py --tool prueba --replay <carpeta> --headless --gt-mesh <carpeta>/gt_mesh.ply

Teclas: [N] siguiente cara o pasada   [P] pausa   [G] punto de sujeción (dos clics, uno por dedo)   [Q] guardar y salir.
Guarda en ``<out-root>/<herramienta>/<fecha>_<pasada>/`` (ver ``scan_core.SessionWriter``); nunca reescribe.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scan_core import (Board, Coverage, DepthScaleEstimator, FacePiece, KeyframePolicy, KeyframeSelector, K_of,  # noqa: E402
                       LiveTSDF, SessionWriter, grasp_from_fingers, lift_pixel, look_at, render_points)

REPO = HERE.parents[2]


def gpu_used_mib() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=5).stdout
        return float(out.split()[0])
    except Exception:
        return math.nan


def parse_cotas(s: str) -> dict:
    out = {}
    for part in filter(None, (p.strip() for p in s.split(","))):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out


class Pass:
    """Una pasada (una cara de la herramienta, o la pasada con talco): su TSDF, sus tomas y su carpeta."""

    def __init__(self, app, idx: int, label: str):
        self.app, self.idx, self.label = app, idx, label
        a = app.args
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out = Path(a.out_root) / a.tool / f"{stamp}_{idx:02d}_{label}"
        meta = {"herramienta": a.tool, "pasada": idx, "etiqueta": label, "peso_g": a.peso_g, "cotas_mm": parse_cotas(a.cotas),
                "fuente": "replay:" + a.replay if a.replay else "d435i", "intrinsecos_color": app.Kc, "intrinsecos_profundidad": app.Kd,
                "unidades_profundidad_m": app.src.depth_units_m, "tablero": vars(app.board_cfg), "politica_tomas": vars(app.policy),
                "pieza_union": {k: getattr(app.piece, k) for k in ("dictionary", "id_a", "id_b", "size", "thickness")},
                "vóxel_vivo_m": a.voxel, "camara": app.camera_settings}
        if not a.replay:
            meta["calibracion_nativa"] = app.src.native_calibration()
        meta["nota"] = a.nota
        self.writer = SessionWriter(out, meta) if not a.no_save else None
        if self.writer:                                                              # mismo formato que la captura sintética
            (out / "intrinsics.json").write_text(json.dumps({"color": app.Kc, "depth": app.Kd,
                                                             "depth_units_m": app.src.depth_units_m}, indent=1))
        self.tsdf = LiveTSDF(voxel=a.voxel, device=a.device)
        self.sel = KeyframeSelector(app.policy, app.target)
        self.cov = Coverage(app.target)
        self.scale = DepthScaleEstimator()
        self.pending, self.fitted, self.keys, self.grasps = [], False, 0, []
        self.t_integrate = []

    def integrate(self, depth_m, rgb, T):
        t0 = time.perf_counter()
        self.tsdf.integrate(self.scale.correct(depth_m), rgb, self.app.Kdm, T)
        self.t_integrate.append(time.perf_counter() - t0)

    def keyframe(self, fr, T, gray):
        app = self.app
        self.sel.add(T)
        self.cov.add(T)
        self.scale.add(fr.depth_m, app.Kdm, T, app.exclude_xy)
        rgb = cv2.cvtColor(cv2.resize(fr.color, (app.Kd["w"], app.Kd["h"]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        piece = {str(k): (T @ v).tolist() for k, v in app.piece.detect(gray, app.Kcm, self.scale.correct(fr.depth_m), app.Kdm).items()}
        if self.writer:
            self.writer.add(self.keys, fr.color, fr.depth_u16, {"t": fr.t, "desfase_sellos_s": fr.stamp_offset_s,
                                                                 "T_board_cam": T.tolist(), "pieza_T_board_marker": piece},
                            fr.depth_native_u16)
        self.keys += 1
        if not self.fitted:
            self.pending.append((fr.depth_m, rgb, T))
            if len(self.pending) >= app.args.scale_frames:
                self.fit = self.scale.fit()
                self.fitted = True
                for d, c, t in self.pending:
                    self.integrate(d, c, t)
                self.pending = []
        else:
            self.integrate(fr.depth_m, rgb, T)
            if self.keys % 25 == 0:
                self.fit = self.scale.fit()                                          # solo afecta a las tomas siguientes

    def close(self, extra=None):
        for d, c, t in self.pending:                                                 # menos tomas que las del ajuste
            self.fit = self.scale.fit()
            self.integrate(d, c, t)
        self.pending = []
        fit = self.scale.fit()
        info = {"escala_profundidad": fit, "cobertura": self.cov.fraction(), "cobertura_conteo": self.cov.count.tolist(),
                "puntos_sujecion": self.grasps, "tomas_clave": self.keys, **(extra or {})}
        mesh = self.final_mesh = self.tsdf.mesh()
        if self.writer:
            import open3d as o3d
            o3d.io.write_triangle_mesh(str(self.writer.out / "preview_tsdf.ply"), mesh)
            info = self.writer.close(info)
            print(f"[escaneo] pasada guardada en {self.writer.out}", flush=True)
        self.tsdf = None                                                             # libera la GPU antes de la pasada siguiente
        import gc
        gc.collect()
        try:
            import open3d as o3d
            o3d.core.cuda.release_cache()
        except Exception:
            pass
        return info


class App:
    def __init__(self, args):
        self.args = args
        if args.replay:
            from sources import ReplaySource
            self.src = ReplaySource(args.replay, fps=args.fps, hold=args.hold, depth_step_m=args.depth_step_mm / 1000,
                                    inject_scale=args.inject_scale, limit=args.limit, realtime=not args.headless and args.realtime)
        else:
            from sources import RosSource
            self.src = RosSource(args.camera_ns, depth_size=(args.depth_w, args.depth_h), reliable=args.qos == "reliable")
        self.Kc, self.Kd = self.src.intrinsics()
        self.Kcm, self.Kdm = K_of(self.Kc), K_of(self.Kd)
        self.board = Board.from_yaml(args.board) if args.board else Board()
        self.board_cfg = type("B", (), {})()
        for k in ("squares_x", "squares_y", "square", "marker", "dictionary"):
            setattr(self.board_cfg, k, getattr(self.board, k))
        self.policy = KeyframePolicy(dist_min=args.dist_min, dist_max=args.dist_max)
        self.piece = FacePiece()
        self.target = self.board.center + np.array([0, 0, -0.01])
        m = args.scale_margin
        bw, bh = self.board.squares_x * self.board.square, self.board.squares_y * self.board.square
        self.exclude_xy = ((m, m), (bw - m, bh - m))                                 # la herramienta va en el centro
        self.camera_settings = {}
        if not args.replay and not args.no_lock_camera:
            self.camera_settings = lock_camera(self.src.node_handle(), args.camera_ns)
        self.passes, self.paused, self.grasp_clicks, self.first_mesh = [], False, [], None
        self.gpu0, self.gpu_peak = gpu_used_mib(), 0.0
        self.t_frame = []
        self.cur = Pass(self, 1, "cara1")

    # -------------------------------------------------------------- interfaz
    def on_mouse(self, ev, x, y, flags, frame_state):
        if ev != cv2.EVENT_LBUTTONDOWN or not self.grasp_mode:
            return
        sx = self.Kd["w"] / self.view_w
        self.grasp_clicks.append((x * sx, y * sx))

    def panel(self, fr, chk, T):
        a = self.args
        vw = 960
        self.view_w = vw
        cam = cv2.resize(fr.color, (vw, int(vw * fr.color.shape[0] / fr.color.shape[1])))
        msg = "OK" if chk.ok else " / ".join(chk.reasons)
        col = (0, 200, 0) if chk.ok else (0, 140, 255)
        cv2.putText(cam, f"{msg}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
        info = (f"dist {chk.dist * 100:.0f} cm  vel {chk.speed * 100:.1f} cm/s  nitidez {chk.sharp:.0f}  tomas {self.cur.keys}  "
                f"cara {self.cur.idx}")
        cv2.putText(cam, info, (12, cam.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if self.grasp_mode:
            cv2.putText(cam, f"SUJECION: clic en el dedo {len(self.grasp_clicks) + 1} de 2", (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 0, 255), 2, cv2.LINE_AA)
            for u, v in self.grasp_clicks:
                s = vw / self.Kd["w"]
                cv2.circle(cam, (int(u * s), int(v * s)), 8, (255, 0, 255), 2)
        now = time.time()
        if now - getattr(self, "_last_prev", 0) > 2.0:
            self._last_prev = now
            P, C = self.cur.tsdf.point_cloud()
            c = self.target
            K = np.array([[500.0, 0, 240], [0, 500.0, 180], [0, 0, 1]])
            ang = (now / 8) % (2 * math.pi)
            v1 = render_points(P, C, look_at(c + np.array([0.0, 0.25, -0.25]), c), K, 480, 360)
            v2 = render_points(P, C, look_at(c + np.array([0.3 * math.cos(ang), 0.3 * math.sin(ang), -0.15]), c), K, 480, 360)
            self._prev = np.vstack([v1, v2])
        right = np.vstack([self._prev, cv2.resize(self.cur.cov.image(), (480, 480))])
        h = max(cam.shape[0], right.shape[0])
        pad = lambda im: np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)))
        return np.hstack([pad(cam), pad(right)])

    def next_pass(self):
        self.passes.append(self.cur.close())
        if self.first_mesh is None:
            self.first_mesh = self.cur.final_mesh
        self.cur = Pass(self, len(self.passes) + 1, input_label(len(self.passes) + 1))
        print(f"[escaneo] pasada {self.cur.idx}: da vuelta la herramienta (la pieza de unión sigue sujeta)", flush=True)

    # -------------------------------------------------------------- lazo
    def run(self):
        a = self.args
        self.grasp_mode, self._prev = False, np.zeros((720, 480, 3), np.uint8)
        last_fr = last_T = None
        if not a.headless:
            cv2.namedWindow("escaneo", cv2.WINDOW_NORMAL)
            cv2.setMouseCallback("escaneo", self.on_mouse)
        last_gpu = 0.0
        for fr in self.src:
            t0 = time.perf_counter()
            gray = cv2.cvtColor(fr.color, cv2.COLOR_BGR2GRAY)
            T, n, err = self.board.pose(gray, self.Kcm)
            chk = self.cur.sel.check(fr.t, T, n, err, gray, fr.stamp_offset_s)
            if chk.ok and not self.paused and not self.grasp_mode and self.cur.sel.is_new(T) and self.cur.keys < a.max_keys:
                self.cur.keyframe(fr, T, gray)
            self.t_frame.append(time.perf_counter() - t0)
            if T is not None:
                last_fr, last_T = fr, T
            if time.time() - last_gpu > 2.0:
                last_gpu = time.time()
                self.gpu_peak = max(self.gpu_peak, gpu_used_mib() - self.gpu0)
            if a.auto_next and self.cur.keys >= a.auto_next:                      # prueba: pasa sola a la cara siguiente
                self.next_pass()
            if a.headless:
                continue
            cv2.imshow("escaneo", self.panel(fr, chk, T))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("p"):
                self.paused = not self.paused
            if k == ord("n"):
                self.next_pass()
            if k == ord("g"):
                self.grasp_mode, self.grasp_clicks = True, []
            if self.grasp_mode and len(self.grasp_clicks) == 2 and last_fr is not None:
                pts = [lift_pixel(u, v, self.cur.scale.correct(last_fr.depth_m), self.Kdm, last_T) for u, v in self.grasp_clicks]
                if any(p is None for p in pts):
                    print("[escaneo] sin profundidad en un clic: repite [G]", flush=True)
                else:
                    g = grasp_from_fingers(*pts)
                    g["cara"] = self.cur.idx
                    self.cur.grasps.append(g)
                    print(f"[escaneo] sujeción: ancho {g['ancho_m'] * 1000:.1f} mm"
                          + ("  AVISO: pasa de la apertura del gripper (84 mm)" if g["supera_apertura"] else ""), flush=True)
                self.grasp_mode = False
        perf = {"ms_por_cuadro_mediana": round(1000 * float(np.median(self.t_frame)), 1) if self.t_frame else None,
                "ms_por_cuadro_p95": round(1000 * float(np.percentile(self.t_frame, 95)), 1) if self.t_frame else None,
                "ms_integracion_mediana": round(1000 * float(np.median(self.cur.t_integrate)), 1) if self.cur.t_integrate else None,
                "gpu_mib_pico_sobre_inicio": round(self.gpu_peak, 0), "dispositivo_tsdf": str(self.cur.tsdf.dev)}
        self.passes.append(self.cur.close({"rendimiento": perf}))
        if self.first_mesh is None:
            self.first_mesh = self.cur.final_mesh
        return perf


def input_label(i: int) -> str:
    return f"cara{i}"


def lock_camera(node, ns: str, seconds: float = 2.0) -> dict:
    """Fija exposición, ganancia y balance de blancos de la D435i en los valores automáticos actuales (color constante)."""
    import rclpy
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParameters
    rows = []
    try:
        from realsense2_camera_msgs.msg import Metadata
        sub = node.create_subscription(Metadata, f"{ns}/color/metadata", lambda m: rows.append(json.loads(m.json_data)), 10)
    except ImportError:
        sub = None
    t0 = time.time()
    while time.time() - t0 < seconds:
        time.sleep(0.05)
    if sub is not None:
        node.destroy_subscription(sub)
    if not rows:
        raise RuntimeError(f"sin metadatos en {ns}/color/metadata: no se puede fijar la exposición (obligatorio para el color)")
    med = lambda k: float(np.median([r[k] for r in rows if k in r]))
    vals = {"rgb_camera.enable_auto_exposure": False, "rgb_camera.enable_auto_white_balance": False,
            "rgb_camera.exposure": int(round(med("actual_exposure"))), "rgb_camera.gain": int(round(med("gain_level"))),
            "rgb_camera.white_balance": float(round(med("white_balance")))}
    from rcl_interfaces.srv import GetParameters                                # usar el tipo que declara el driver
    gcli = node.create_client(GetParameters, f"{ns}/get_parameters")
    if gcli.wait_for_service(timeout_sec=5.0):
        gf = gcli.call_async(GetParameters.Request(names=list(vals)))
        t0 = time.time()
        while not gf.done() and time.time() - t0 < 5.0:
            time.sleep(0.05)
        if gf.result() is not None:
            for k, v in zip(list(vals), gf.result().values):
                if v.type == ParameterType.PARAMETER_INTEGER:
                    vals[k] = int(round(float(vals[k])))
                elif v.type == ParameterType.PARAMETER_DOUBLE:
                    vals[k] = float(vals[k])
    cli = node.create_client(SetParameters, f"{ns}/set_parameters")
    if not cli.wait_for_service(timeout_sec=5.0):
        raise RuntimeError(f"sin servicio {ns}/set_parameters")
    req = SetParameters.Request()
    for k, v in vals.items():
        pv = ParameterValue()
        if isinstance(v, bool):
            pv.type, pv.bool_value = ParameterType.PARAMETER_BOOL, v
        elif isinstance(v, int):
            pv.type, pv.integer_value = ParameterType.PARAMETER_INTEGER, v
        else:
            pv.type, pv.double_value = ParameterType.PARAMETER_DOUBLE, v
        req.parameters.append(Parameter(name=k, value=pv))
    fut = cli.call_async(req)
    t0 = time.time()
    while not fut.done() and time.time() - t0 < 5.0:
        time.sleep(0.05)
    res = fut.result()
    bad = [k for k, r in zip(vals, res.results if res else []) if not r.successful]
    if res is None or bad:
        raise RuntimeError(f"no se pudo fijar la cámara: {bad or 'sin respuesta'}")
    print(f"[escaneo] cámara fija: {vals}", flush=True)
    return vals


def evaluate(app, gt_mesh: str) -> dict:
    """Solo con --replay: la TSDF en vivo de la primera pasada contra la malla exacta."""
    sys.path.insert(0, str(REPO / "tools/scan/sintetico"))
    from common import cotas, crop_mesh, roi_from_gt, surface_metrics
    import open3d as o3d
    G = o3d.io.read_triangle_mesh(gt_mesh)
    G.compute_vertex_normals()
    lo, hi = roi_from_gt(G)
    rec = crop_mesh(app.first_mesh, lo, hi)
    return {"superficie": surface_metrics(rec, G, lo, hi), "cotas": cotas(rec, G, lo, hi)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", required=True, help="nombre de la herramienta (carpeta)")
    ap.add_argument("--out-root", default=str(REPO / "datasets/scans"))
    ap.add_argument("--peso-g", type=float, default=None)
    ap.add_argument("--nota", default="", help='texto libre para meta.json (p. ej. "con talco", "pieza en el mango")')
    ap.add_argument("--cotas", default="", help='cotas medidas con calibre, "largo=231.5,espesor_hoja=2.1" (mm)')
    ap.add_argument("--board", default=str(REPO / "visuomotor_bringup/config/realsense/charuco_board.yaml"))
    ap.add_argument("--camera-ns", default="/camera/camera")
    ap.add_argument("--qos", default="sensor", choices=("sensor", "reliable"), help="si se pierden cuadros grandes, probar reliable")
    ap.add_argument("--depth-w", type=int, default=1280)
    ap.add_argument("--depth-h", type=int, default=720)
    ap.add_argument("--voxel", type=float, default=0.001)
    ap.add_argument("--device", default="auto", help="auto | CUDA:0 | CPU:0 (TSDF)")
    ap.add_argument("--dist-min", type=float, default=0.28)
    ap.add_argument("--dist-max", type=float, default=0.40)
    ap.add_argument("--scale-frames", type=int, default=8, help="tomas para el primer ajuste de la escala de la profundidad")
    ap.add_argument("--scale-margin", type=float, default=0.045, help="margen del tablero usado como plano (m desde el borde)")
    ap.add_argument("--max-keys", type=int, default=400)
    ap.add_argument("--no-lock-camera", action="store_true", help="NO fijar exposición/balance (solo para pruebas)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--replay", default="", help="carpeta de una captura guardada (prueba sin cámara)")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--hold", type=int, default=2)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--depth-step-mm", type=float, default=1.0, help="replay: paso de la profundidad (realsense-ros: 1 mm)")
    ap.add_argument("--inject-scale", type=float, default=1.0, help="replay: multiplica la profundidad (p. ej. 1/0.986)")
    ap.add_argument("--gt-mesh", default="")
    ap.add_argument("--auto-next", type=int, default=0, help="prueba: nueva pasada cada N tomas clave (como la tecla N)")
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    app = App(a)
    perf = app.run()
    rep = {"rendimiento": perf, "escala_profundidad": app.passes[-1]["escala_profundidad"], "tomas_clave": app.passes[-1]["tomas_clave"],
           "cobertura": app.passes[-1]["cobertura"]}
    if a.gt_mesh:
        rep["contra_malla_exacta"] = evaluate(app, a.gt_mesh)
    print("REPORTE " + json.dumps(rep, ensure_ascii=False), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
