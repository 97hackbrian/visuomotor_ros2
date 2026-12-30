"""Cámara D435i de la celda (guion del Script Node "camara_d435i"): color y profundidad como los publica realsense2_camera.

Color rgb8 y profundidad 16UC1 en milímetros (0 = sin dato), con la misma marca de tiempo. Imita lo que hace la cámara real cuando cambia
la luz: exposición y balance de blancos automáticos, con retardo. También compone el polvo, con la profundidad de cada píxel. El nodo
"ambiente" dice qué aplicar; sin él, o en modo referencia, la imagen sale tal cual. No se edita aquí: lo escribe build_cell.py.
"""
import array
import math
import sys
import types

import numpy as np
import omni.usd
import warp as wp

_CAM = types.SimpleNamespace(listo=False, ultimo=None, expo=None, blancos=np.ones(3), t=0.0, motas=None, semilla=None)


@wp.func
def _lineal(c: wp.vec3):
    return wp.vec3(wp.pow((c[0] + 0.055) / 1.055, 2.4), wp.pow((c[1] + 0.055) / 1.055, 2.4), wp.pow((c[2] + 0.055) / 1.055, 2.4))


@wp.func
def _codigo(x: float):
    v = wp.clamp(x, 0.0, 1.0)
    return wp.uint8(wp.clamp((1.055 * wp.pow(v, 1.0 / 2.4) - 0.055) * 255.0 + 0.5, 0.0, 255.0))


@wp.kernel
def _componer(img: wp.array(dtype=wp.uint8, ndim=3), prof: wp.array(dtype=wp.float32, ndim=2), motas: wp.array(dtype=wp.vec4), n_motas: int, beta: float,
              aire: wp.vec3, ganancia: wp.vec3, t: float, deriva: wp.vec2, semilla: int, sal: wp.array(dtype=wp.uint8, ndim=3)):
    i, j = wp.tid()
    c = _lineal(wp.vec3(float(img[i, j, 0]) / 255.0, float(img[i, j, 1]) / 255.0, float(img[i, j, 2]) / 255.0))
    c = wp.cw_mul(c, ganancia)
    if beta > 0.0:
        d = prof[i, j]
        if not wp.isfinite(d) or d <= 0.0:
            d = 5.0
        x, y = float(j) / 170.0 - deriva[0] * t, float(i) / 170.0 - deriva[1] * t
        s = wp.rand_init(semilla)
        n = wp.noise(s, wp.vec3(x, y, 0.15 * t)) + 0.5 * wp.noise(s, wp.vec3(2.3 * x, 2.3 * y, 0.3 * t))
        tr = wp.exp(-beta * wp.max(0.2, 1.0 + 1.1 * n) * wp.min(d, 5.0))
        c = c * tr + aire * (1.0 - tr)
    for k in range(n_motas):                       # motas cerca del lente: discos desenfocados y tenues
        m = motas[k]
        r = wp.length(wp.vec2(float(j) - m[0], float(i) - m[1])) / m[2]
        if r < 1.4:
            a = m[3] * wp.smoothstep(1.4, 0.7, r)
            c = c * (1.0 - a) + aire * (1.2 * a)
    for q in range(3):
        sal[i, j, q] = _codigo(c[q])


def _iniciar(db):
    import omni.replicator.core as rep
    import rclpy
    from sensor_msgs.msg import Image
    if not rclpy.ok():
        rclpy.init()
    c = _CAM
    c.disp = "cuda:0" if wp.is_cuda_available() else "cpu"
    c.rgb = rep.AnnotatorRegistry.get_annotator("rgb", device=c.disp)
    c.prof = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device=c.disp)
    c.ref = rep.AnnotatorRegistry.get_annotator("ReferenceTime")
    for a in (c.rgb, c.prof, c.ref):
        a.attach(db.inputs.render)
    c.Image = Image
    c.nodo = rclpy.create_node("camera_celda")
    c.pub_color = c.nodo.create_publisher(Image, db.inputs.topico_color, 10)
    c.pub_prof = c.nodo.create_publisher(Image, db.inputs.topico_profundidad, 10)
    c.attr_expo = omni.usd.get_context().get_stage().GetPrimAtPath(db.inputs.camara).GetAttribute("exposure:time")
    c.expo0 = float(db.inputs.exposicion_base)
    c.listo = True


def _motas(p):
    c = _CAM
    if c.semilla != (p["semilla"], p["motas"]):
        r = np.random.default_rng([p["semilla"], 5])
        n = p["motas"]
        c.motas = np.c_[r.uniform(0, 640, n), r.uniform(0, 480, n), r.uniform(2, 9, n), r.uniform(0.05, 0.22, n)]
        c.motas_v = r.normal(0, 25, (n, 2)) * (0.3 + p["viento"])
        c.semilla = (p["semilla"], p["motas"])
    m = c.motas.copy()
    if len(m):
        m[:, :2] = (m[:, :2] + c.motas_v * c.t + 20) % [680, 520] - 20
    return m


def _automatica(p, muestra, dt):
    """Exposición y blancos automáticos de la D435i: corrigen el cuadro siguiente, no el actual."""
    c = _CAM
    x = muestra.reshape(-1, 3).astype(np.float32) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    y = lin @ [0.2126, 0.7152, 0.0722]
    meta = c.objetivo0 * p["objetivo"]
    k = 0.75 if c.arranque > 0 else 1 - math.exp(-dt / c.tau_e)
    c.arranque -= 1
    c.expo = float(np.clip(c.expo * (meta / max(float(y.mean()), 1e-4)) ** k, 1e-6, 5.0))
    c.attr_expo.Set(c.expo)
    util = (y > 0.08) & (y < 0.92)
    if p["blancos"] > 0 and util.sum() > 200:
        m = lin[util].mean(0) / c.blancos                       # color antes de la ganancia anterior
        g = (m[1] / np.maximum(m, 1e-4)) ** p["blancos"]
        c.blancos += (np.clip(g / g[1], 0.6, 1.7) - c.blancos) * (0.6 if c.arranque > 0 else 1 - math.exp(-dt / c.tau_b))


def _mensaje(datos, codigo, canales, marco, ns):
    m = _CAM.Image()
    m.header.stamp.sec, m.header.stamp.nanosec = ns // 10**9, ns % 10**9
    m.header.frame_id = marco
    m.height, m.width, m.encoding, m.is_bigendian, m.step = datos.shape[0], datos.shape[1], codigo, 0, datos.shape[1] * canales
    m.data = array.array("B", datos.tobytes())
    return m


def compute(db):
    c = _CAM
    if not db.inputs.render:
        return True
    if not c.listo:
        c.objetivo0, c.tau_e, c.tau_b = db.inputs.objetivo_base, db.inputs.tau_exposicion_s, db.inputs.tau_blancos_s
        c.arranque = 0
        _iniciar(db)
        return True
    r = c.ref.get_data()
    cuadro = (int(r["referenceTimeNumerator"]), int(r["referenceTimeDenominator"])) if r else None
    rgb, prof = c.rgb.get_data(), c.prof.get_data()
    if not cuadro or not cuadro[1] or cuadro == c.ultimo or rgb is None or getattr(rgb, "ndim", 0) != 3 or prof is None or prof.ndim != 2:
        return True
    c.ultimo = cuadro
    from isaacsim.core.simulation_manager import SimulationManager
    t = SimulationManager._simulation_manager_interface.get_simulation_time_monotonic_at_time(cuadro)
    dt = min(max(t - c.t, 0.0), 0.2)
    c.t = t
    p = getattr(sys.modules.get("celda_compartido"), "imagen", None) or {"automatica": False, "bruma": 0.0, "motas": 0}
    if not isinstance(rgb, wp.array):
        rgb, prof = wp.array(np.ascontiguousarray(rgb), device=c.disp), wp.array(np.ascontiguousarray(prof), dtype=wp.float32, device=c.disp)
    if p.get("reinicio"):
        p["reinicio"] = False
        c.arranque, c.blancos = 14, np.ones(3)
        c.expo = c.expo or c.expo0
        if not p["automatica"]:
            c.expo = c.expo0
            c.attr_expo.Set(c.expo0)
    if p["automatica"] or p["bruma"] > 0 or p["motas"] > 0:
        h, w = rgb.shape[:2]
        if getattr(c, "sal", None) is None:
            c.sal = wp.empty((h, w, 3), dtype=wp.uint8, device=c.disp)
        motas = _motas(p)
        g = c.blancos
        a = p["viento"] * 0.8 + 0.1
        aire = np.array(db.inputs.color_polvo)
        wp.launch(_componer, dim=(h, w), device=c.disp, outputs=[c.sal],
                  inputs=[rgb, prof, wp.array(motas if len(motas) else np.zeros((1, 4)), dtype=wp.vec4, device=c.disp), len(motas),
                          -math.log(max(1.0 - p["bruma"], 1e-3)) / 0.8, wp.vec3(*map(float, aire)), wp.vec3(*map(float, g)), float(c.t % 1000.0),
                          wp.vec2(a, 0.4 * a), int(p.get("semilla", 0))])
        color = c.sal.numpy()
        if p["automatica"]:
            _automatica(p, color[4::12, 4::12], dt)
    else:
        color = np.ascontiguousarray(rgb.numpy()[:, :, :3])
    c.color = color
    d = prof.numpy()
    zmin, zmax = db.inputs.rango_m
    ok = np.isfinite(d) & (d >= zmin) & (d <= zmax)
    mm = np.where(ok, np.rint(np.where(ok, d, 0.0) * 1000.0), 0).astype(np.uint16)
    ns = int(round(t * 1e9))
    c.pub_color.publish(_mensaje(color, "rgb8", 3, db.inputs.marco, ns))
    c.pub_prof.publish(_mensaje(mm, "16UC1", 2, db.inputs.marco, ns))
    return True


def cleanup(db):
    c = _CAM
    if c.listo:
        for a in (c.rgb, c.prof, c.ref):
            a.detach()
        c.nodo.destroy_node()
    c.listo, c.ultimo = False, None
