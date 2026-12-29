#!/usr/bin/env python3
"""Abre el mundo de la celda en Isaac Sim, da play y lo deja corriendo. Lo lanza run_cell.sh dentro del contenedor.

    ./python.sh run_cell.py MUNDO.usda [--gui] [--max-rtf 1.0] [--duration SEGUNDOS]
Cada 5 s imprime cuánto avanza la simulación por segundo real (RTF). Se detiene con Ctrl+C o con ``run_cell.sh stop``.
"""
import argparse
import signal
import time

ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("--gui", action="store_true")
ap.add_argument("--max-rtf", type=float, default=0.0, help="tope de velocidad (1.0 = tiempo real; 0 = sin tope)")
ap.add_argument("--record", default="", help="carpeta donde guardar la vista de afuera (JPEG, 15 por segundo simulado) para armar un video")
ap.add_argument("--duration", type=float, default=0.0, help="segundos reales; 0 = hasta que se detenga")
a = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": not a.gui, "renderer": "RealTimePathTracing", "width": 1280, "height": 720,
                     "extra_args": ["--/app/omni.graph.scriptnode/enable_opt_in=false", "--/app/omni.graph.scriptnode/opt_in=true",
                                    "--/app/player/useFixedTimeStepping=true",      # el paso lo fija el USD (30 imágenes/s), como en la ventana
                                    "--/app/runLoops/main/rateLimitEnabled=false",
                                    "--/rtx/ecoMode/enabled=true", "--/rtx/post/dlss/execMode=0"]})
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402

em = omni.kit.app.get_app().get_extension_manager()
for ext in ("isaacsim.core.nodes", "omni.graph.scriptnode", "isaacsim.ros2.bridge"):
    em.set_extension_enabled_immediate(ext, True)
app.update()
omni.usd.get_context().open_stage(a.world)
while omni.usd.get_context().get_stage_loading_status()[2] > 0:
    app.update()
alive = True


def stop(*_):
    global alive
    alive = False


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
tl = omni.timeline.get_timeline_interface()
shot = None
if a.record:                                          # cámara de afuera, solo en esta sesión: no se guarda en el USD
    import os

    import cv2
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    cam = UsdGeom.Camera.Define(stage, "/World/CamaraDeAfuera")
    cam.CreateFocalLengthAttr(22.0)
    UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.55, -1.55, 1.25), Gf.Vec3d(0.42, 0.0, 0.62), Gf.Vec3d(0, 0, 1)).GetInverse())
    shot = rep.AnnotatorRegistry.get_annotator("rgb")
    shot.attach(rep.create.render_product("/World/CamaraDeAfuera", (960, 720)))
    os.makedirs(a.record, exist_ok=True)
total = 0
tl.play()
print("CELDA corriendo", flush=True)
t0 = last = time.monotonic()
s0, frames = tl.get_current_time(), 0
while alive and app.is_running() and not (a.duration and time.monotonic() - t0 > a.duration):
    t = time.monotonic()
    app.update()
    frames += 1
    total += 1
    if shot is not None and total % 2 == 0:
        im = shot.get_data()
        if im is not None and im.size:
            cv2.imwrite(f"{a.record}/{total // 2:05d}.jpg", im[:, :, 2::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    if a.max_rtf > 0:
        rest = 1.0 / (omni.usd.get_context().get_stage().GetTimeCodesPerSecond() * a.max_rtf) - (time.monotonic() - t)
        if rest > 0:
            time.sleep(rest)
    now = time.monotonic()
    if now - last > 5.0:
        s = tl.get_current_time()
        print(f"RTF {(s - s0) / (now - last):.2f} | {frames / (now - last):.1f} imágenes/s reales", flush=True)
        last, s0, frames = now, s, 0
tl.stop()
app.close()
