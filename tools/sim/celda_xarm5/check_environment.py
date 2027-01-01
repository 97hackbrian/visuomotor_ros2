#!/usr/bin/env python3
"""Comprueba el ambiente variable de la celda con el mundo corriendo (Isaac Sim sin ventana). No guarda nada en el USD.

    cd /isaac-sim && ./python.sh check_environment.py MUNDO.usda SALIDA [--semillas 0:12] [--scene auto] [--conditions '{"lighting": "low_sun"}'] [--tiempo]
Por cada semilla: imagen de la cámara de la muñeca, brillo, píxeles quemados, ArUco leídos y cuánto de la herramienta queda visible. Al
final repite una semilla (debe salir la misma imagen) y mide el costo por cuadro.
"""
import argparse
import json
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("out")
ap.add_argument("--semillas", default="0:12", help="rango a:b o lista a,b,c")
ap.add_argument("--scene", default="auto")
ap.add_argument("--conditions", type=json.loads, help="JSON; lo que falte lo sortea cada semilla con los porcentajes de la receta")
ap.add_argument("--elevacion", type=float, default=0.0, help="metros que sube la mesa")
ap.add_argument("--externa", action="store_true")
ap.add_argument("--tiempo", action="store_true")
ap.add_argument("--video", type=float, default=0.0, help="segundos por semilla: guarda la muñeca y la vista de afuera a 15 cuadros/s y no mide")
a = ap.parse_args()
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "width": 640, "height": 480,
                     "extra_args": ["--/app/omni.graph.scriptnode/enable_opt_in=false", "--/app/omni.graph.scriptnode/opt_in=true", "--/app/player/useFixedTimeStepping=true",
                                    "--/app/runLoops/main/rateLimitEnabled=false", "--/rtx/ecoMode/enabled=true", "--/rtx/post/dlss/execMode=0"]})
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Usd, UsdGeom  # noqa: E402

for ext in ("isaacsim.core.nodes", "omni.graph.scriptnode", "isaacsim.ros2.bridge"):
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(ext, True)
app.update()
os.makedirs(a.out, exist_ok=True)
omni.usd.get_context().open_stage(a.world)
while omni.usd.get_context().get_stage_loading_status()[2] > 0:
    app.update()
stage = omni.usd.get_context().get_stage()
from omni.graph.scriptnode.ogn.python.nodes import OgnScriptNode as M  # noqa: E402

tools = [str(p.GetPath()) for p in stage.GetPrimAtPath("/World/Herramientas").GetChildren()]
cam = next(str(p.GetPath()) for p in stage.Traverse() if p.GetName() == "camera_color")
with Usd.EditContext(stage, stage.GetSessionLayer()):
    from isaacsim.core.experimental.utils.semantics import add_labels
    for t in tools:
        add_labels(t, labels=["herramienta"], taxonomy="class")
    if a.externa or a.video:
        c = UsdGeom.Camera.Define(stage, "/World/CamaraDeAfuera")
        c.CreateFocalLengthAttr(20.0)
        UsdGeom.Xformable(c).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.9, -2.1, 1.05), Gf.Vec3d(0.32, 0, 0.70), Gf.Vec3d(0, 0, 1)).GetInverse())
rp = rep.create.render_product(cam, (640, 480))
seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
seg.attach(rp)
ext = None
if a.externa or a.video:
    ext = rep.AnnotatorRegistry.get_annotator("rgb")
    ext.attach(rep.create.render_product("/World/CamaraDeAfuera", (800, 600)))
tl = omni.timeline.get_timeline_interface()
tl.play()
for _ in range(40):
    app.update()
G = M.__dict__
D = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())


def ask(seed, scene, conditions=None, n=42):
    G["_ENV"].request = json.dumps({"seed": seed, "scene": scene, "conditions": conditions, "raise_m": a.elevacion})
    for _ in range(n):
        app.update()
    assert not G["_ENV"].refused, G["_ENV"].refused
    return G["_CAM"].color.copy()


def tool_pixels():
    d = seg.get_data()
    ids = [int(k) for k, v in d["info"]["idToLabels"].items() if "herramienta" in json.dumps(v)]
    return int(np.isin(np.asarray(d["data"]), ids).sum())


def lineal(im):
    x = im.reshape(-1, 3) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]


ref = ask(0, "reference")
cv2.imwrite(f"{a.out}/reference.png", ref[:, :, ::-1])
print("REF media", round(float(ref.mean()), 1), "| lineal", round(float(lineal(ref[4::12, 4::12]).mean()), 4), "| ArUco", sorted(np.ravel(D.detectMarkers(ref)[1]).tolist() if D.detectMarkers(ref)[1] is not None else []), flush=True)
seeds = list(range(*map(int, a.semillas.split(":")))) if ":" in a.semillas else list(map(int, a.semillas.split(",")))
i0 = seeds[0]
if a.video:
    n = 0
    for s in seeds:
        ask(s, a.scene, a.conditions, 30)
        for k in range(int(30 * a.video)):
            app.update()
            if k % 2 == 0:
                w, o = G["_CAM"].color, np.asarray(ext.get_data())[:, :, :3]
                cv2.imwrite(f"{a.out}/{n:05d}.jpg", np.hstack([w, cv2.resize(o, (640, 480))])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
                n += 1
        print("VIDEO", s, G["_ENV"].ep.scene, G["_ENV"].ep.conditions, G["_ENV"].ep.sky, flush=True)
    seeds = []
rows, hide = [], ("/World/Environment/loose", "/World/Environment/branch", "/World/Environment/flying")
for s in seeds:
    im = ask(s, a.scene, a.conditions)
    e, seen = G["_ENV"].ep, tool_pixels()
    state = [stage.GetPrimAtPath(p).GetAttribute("visibility").Get() for p in hide]
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        [stage.GetPrimAtPath(p).GetAttribute("visibility").Set("invisible") for p in hide]
    for _ in range(4):
        app.update()
    total = tool_pixels()
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        [stage.GetPrimAtPath(p).GetAttribute("visibility").Set(v) for p, v in zip(hide, state)]
    ids = D.detectMarkers(im)[1]
    r = {"semilla": s, "escenario": e.scene, "condiciones": e.conditions, "cielo": e.sky, "media": round(float(im.mean()), 1), "quemados_%": round(100 * float((im.min(2) >= 253).mean()), 2),
         "oscuros_%": round(100 * float((im.max(2) <= 6).mean()), 2), "visible": round(seen / max(total, 1), 3), "aruco_tapado": e.hidden, "leidos": sorted(np.ravel(ids).tolist()) if ids is not None else [],
         "mesa": list(e.table), "expo": round(G["_CAM"].expo or 0, 5)}
    rows.append(r)
    print("AMB", json.dumps(r, ensure_ascii=False), flush=True)
    cv2.imwrite(f"{a.out}/s{s:03d}.png", im[:, :, ::-1])
    if ext is not None:
        cv2.imwrite(f"{a.out}/s{s:03d}_ext.png", np.asarray(ext.get_data())[:, :, 2::-1])
json.dump(rows, open(f"{a.out}/resumen.json", "w"), indent=1, ensure_ascii=False)
if not a.video:
    # Sorteo de 1000 demostraciones, sin dibujarlas
    q = [G["_episode"](s) for s in range(1000)]
    r = lambda v, k=1000: np.round(k * np.percentile(v, [0, 50, 100]), 1).tolist()
    print("SORTEO de 1000: real_table", sum(e.real for e in q), "| corrimiento de la mesa mm min/med/max: real_table", r([np.hypot(*e.table) for e in q if e.real]), "outdoor", r([np.hypot(*e.table) for e in q if e.outdoor]),
          "| con algún ArUco tapado", sum(e.conditions["aruco"] != ["uncovered"] * 2 for e in q), flush=True)

    # Rastro: la misma escena (los dos ArUco sin tapar) viniendo de la referencia y viniendo de otra con una tela sobre el ArUco. Debe dar lo mismo que
    # repetirla. Sin el reinicio del DLSS en environment_node.py da "MAL".
    bare, cloth = {"aruco": ["uncovered", "uncovered"]}, {"aruco": ["partial", "uncovered"], "aruco_cover": ["cloth", None]}

    def mean(seed, scene, conditions=None):
        ask(seed, scene, conditions)
        w = []
        for _ in range(6):
            app.update()
            w.append(G["_CAM"].color.astype(np.float32).mean(-1))
        return cv2.GaussianBlur(np.mean(w, 0), (0, 0), 1.0)[130:260, 410:560]      # alrededor del ArUco de la derecha, lejos de la herramienta

    w = []
    for before in ((0, "reference"), (0, "reference"), (1, "real_table", cloth)):
        mean(*before)
        w.append(mean(2, "real_table", bare))
    d = [np.abs(w[0] - v - np.median(w[0] - v)).mean() for v in w[1:]]
    print("RASTRO de la escena anterior (niveles):", round(float(d[1]), 2), "| al repetir la misma:", round(float(d[0]), 2), "|", "bien" if d[1] < d[0] + 0.5 else "MAL", flush=True)
    x = ask(i0, a.scene, a.conditions).astype(int)
    ask(i0 + 1, a.scene, a.conditions)
    y = ask(i0, a.scene, a.conditions).astype(int)
    print("REPETIR misma semilla: diferencia media", round(float(np.abs(x - y).mean()), 2), "niveles; distinta semilla:", round(float(np.abs(x - ask(i0 + 1, a.scene, a.conditions).astype(int)).mean()), 2), flush=True)
if a.tiempo:
    seg.detach()
    if ext is not None:
        ext.detach()
    still, heavy = {"wind": "none", "leaves_on_tool": "none"}, {"lighting": "leaf_shadow", "wind": "strong", "leaves_on_tool": "several", "dust": "present", "branch": "present"}
    for tag, args in (("reference", (0, "reference")), ("real_table", (3, "real_table")), ("outdoor, quieto", (3, "outdoor", still)), ("outdoor, con todo", (3, "outdoor", heavy)), ("outdoor, con todo, b", (5, "outdoor", heavy))):
        ask(*args)
        t = time.perf_counter()
        for _ in range(90):
            app.update()
        print("COSTO", tag, round(1000 * (time.perf_counter() - t) / 90, 1), "ms/cuadro", flush=True)
tl.stop()
app.close()
