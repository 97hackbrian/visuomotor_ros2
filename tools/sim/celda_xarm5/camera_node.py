"""Cámara D435i de la celda (guion del Script Node "camara_d435i"): color y profundidad como los publica realsense2_camera.

Color rgb8 y profundidad 16UC1 en milímetros (0 = sin dato), con la misma marca de tiempo. Imita lo que hace la cámara real cuando cambia
la luz: exposición y balance de blancos automáticos, con retardo. También compone el polvo, con la profundidad de cada píxel. El nodo
"environment" dice qué aplicar; sin él, o en modo referencia, la imagen sale tal cual. No se edita aquí: lo escribe build_cell.py.
"""
import array
import collections
import json
import math
import sys
import types

import numpy as np
import carb
import omni.usd
import warp as wp
from pxr import Usd

_CAM = types.SimpleNamespace(listo=False, publicar=True, grabar=None, cola=collections.deque(maxlen=60), ultimo=None, expo=None, blancos=np.ones(3), brillo=None, t=0.0, motas=None, semilla=None)


@wp.func
def _lineal(c: wp.vec3):
    return wp.vec3(wp.pow((c[0] + 0.055) / 1.055, 2.4), wp.pow((c[1] + 0.055) / 1.055, 2.4), wp.pow((c[2] + 0.055) / 1.055, 2.4))


@wp.func
def _codigo(x: float):
    v = wp.clamp(x, 0.0, 1.0)
    return wp.clamp((1.055 * wp.pow(v, 1.0 / 2.4) - 0.055) * 255.0, 0.0, 255.0)


@wp.kernel
def _componer(img: wp.array(dtype=wp.uint8, ndim=3), prof: wp.array(dtype=wp.float32, ndim=2), motas: wp.array(dtype=wp.vec4), n_motas: int, beta: float,
              aire: wp.vec3, ganancia: wp.vec3, t: float, deriva: wp.vec2, semilla: int, sal: wp.array(dtype=wp.vec3, ndim=2)):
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
    sal[i, j] = wp.vec3(_codigo(c[0]), _codigo(c[1]), _codigo(c[2]))


@wp.kernel
def _defectos(ent: wp.array(dtype=wp.vec3, ndim=2), plano: wp.array(dtype=wp.vec3, ndim=2), k1: float, k2: float, rojo: float, negro: float,
              ruido: float, semilla: int, sal: wp.array(dtype=wp.uint8, ndim=3)):
    """Afilado interno de la D435i, defecto de color según el lugar de la imagen, nivel de negro y ruido."""
    i, j = wp.tid()
    h, w = ent.shape[0], ent.shape[1]
    s = wp.vec3(0.0, 0.0, 0.0)
    for a in range(-1, 2):
        for b in range(-1, 2):
            g = 1.0
            if a != 0:
                g = g * k1
            if b != 0:
                g = g * k1
            s = s + ent[wp.clamp(i + a, 0, h - 1), wp.clamp(j + b, 0, w - 1)] * (g / k2)
    s = wp.cw_mul(wp.cw_mul(s, plano[i, j]), wp.vec3(rojo, 1.0, 1.0))
    s = s + (wp.vec3(255.0, 255.0, 255.0) - s) * (negro / 255.0)
    r = wp.rand_init(semilla, i * w + j)
    for q in range(3):
        sal[i, j, q] = wp.uint8(wp.clamp(s[q] + ruido * wp.randn(r) + 0.5, 0.0, 255.0))


def _lector(rep, disp):
    """Entrega cada imagen en una cola, en el orden en que se dibujó. Preguntar por «la última» pierde una cuando dos terminan en el mismo ciclo."""
    class LectorCelda(rep.Writer):
        def __init__(self):
            self.version = "1.0.0"
            self.annotators = [rep.AnnotatorRegistry.get_annotator("rgb", device=disp), rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device=disp),
                               rep.AnnotatorRegistry.get_annotator("ReferenceTime")]

        def write(self, data):
            r, rgb, prof = data["ReferenceTime"], data["rgb"], data["distance_to_image_plane"]
            rgb, prof = (x["data"] if isinstance(x, dict) else x for x in (rgb, prof))
            if getattr(rgb, "ndim", 0) == 3 and getattr(prof, "ndim", 0) == 2:
                copia = wp.clone if isinstance(rgb, wp.array) else np.array                       # el simulador reutiliza esa memoria en el cuadro siguiente
                _CAM.cola.append(((int(r["referenceTimeNumerator"]), int(r["referenceTimeDenominator"])), copia(rgb), copia(prof)))

    try:
        rep.WriterRegistry.unregister("LectorCelda")
    except Exception:  # noqa: BLE001 - la primera vez no está
        pass
    rep.WriterRegistry.register(LectorCelda)
    w = rep.WriterRegistry.get("LectorCelda")
    w.initialize()
    return w


def _iniciar(db):
    import omni.replicator.core as rep
    import rclpy
    from sensor_msgs.msg import Image
    if not rclpy.ok():
        rclpy.init()
    c = _CAM
    c.disp = "cuda:0" if wp.is_cuda_available() else "cpu"
    c.cola.clear()
    c.lector = _lector(rep, c.disp)
    c.lector.attach([db.inputs.render])
    c.Image = Image
    c.nodo = rclpy.create_node("camera_celda")
    c.pub_color = c.nodo.create_publisher(Image, db.inputs.topico_color, 10)
    c.pub_prof = c.nodo.create_publisher(Image, db.inputs.topico_profundidad, 10)
    c.attr_expo = omni.usd.get_context().get_stage().GetPrimAtPath(db.inputs.camara).GetAttribute("exposure:time")
    c.expo0, c.real = float(db.inputs.exposicion_base), json.loads(db.inputs.real)
    # Curva lineal: la que trae el simulador (ACES) oscurece hasta 3 veces los tonos oscuros y cambiaría el color de lo escaneado
    carb.settings.get_settings().set("/rtx/post/tonemap/op", 1)
    c.listo = True


def _motas(p, t):
    """Las motas, ``t`` segundos después de poner la escena."""
    c = _CAM
    if c.semilla != (p["semilla"], p["motas"]):
        r = np.random.default_rng([p["semilla"], 5])
        n = p["motas"]
        c.motas = np.c_[r.uniform(0, 640, n), r.uniform(0, 480, n), r.uniform(2, 9, n), r.uniform(0.05, 0.22, n)]
        c.motas_v = r.normal(0, 25, (n, 2)) * (0.3 + p["viento"])
        c.semilla = (p["semilla"], p["motas"])
    m = c.motas.copy()
    if len(m):
        m[:, :2] = (m[:, :2] + c.motas_v * t + 20) % [680, 520] - 20
    return m


def _exponer(segundos):
    """La exposición va en la capa de sesión. Isaac escribe ahí la suya (0,02 s) para la cámara que dibuja, y esa capa manda sobre la del archivo: escrita en la otra, la exposición automática
    no hacía nada y afuera todo salía quemado u oscuro, sin ningún aviso (2026-12-31)."""
    st = omni.usd.get_context().get_stage()
    with Usd.EditContext(st, st.GetSessionLayer()):
        _CAM.attr_expo.Set(float(segundos))


def _automatica(p, muestra, dt):
    """Exposición y blancos automáticos de la D435i: corrigen el cuadro siguiente, no el actual."""
    c = _CAM
    x = muestra.reshape(-1, 3).astype(np.float32) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    y = lin @ [0.2126, 0.7152, 0.0722]
    meta = c.objetivo0 * p["objetivo"]
    c.brillo = float(y.mean()) / meta                           # 1 = expuesta como se pidió; lo comprueban el grabador y el evaluador
    k = 0.75 if c.arranque > 0 else 1 - math.exp(-dt / c.tau_e)
    c.arranque -= 1
    c.expo = float(np.clip(c.expo * (meta / max(float(y.mean()), 1e-4)) ** k, 1e-6, 5.0))
    _exponer(c.expo)
    util = (y > 0.12) & (y < 0.92) & (lin.max(1) - lin.min(1) < 0.45 * lin.max(1))      # claros y poco coloridos: el mantel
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
    while c.cola:
        _procesar(db, *c.cola.popleft())
    return True


def _procesar(db, cuadro, rgb, prof):
    """Una imagen del render -> lo que entregaría la D435i, publicada con su hora de simulación."""
    c = _CAM
    if not cuadro[1] or cuadro == c.ultimo:
        return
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
        c.expo, c.brillo = c.expo or c.expo0, None
        if not p["automatica"]:
            c.expo = c.expo0
            _exponer(c.expo0)
    if p["automatica"] or p["bruma"] > 0 or p["motas"] > 0:
        h, w = rgb.shape[:2]
        if getattr(c, "sal", None) is None:
            c.medio, c.sal = wp.empty((h, w), dtype=wp.vec3, device=c.disp), wp.empty((h, w, 3), dtype=wp.uint8, device=c.disp)
            yy, xx = np.mgrid[0:h, 0:w]
            u, v = (xx * 640 / w - 322) / 400, (yy * 480 / h - 240) / 400
            f = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v, (u * u + v * v) ** 2], -1) @ np.array(c.real["coef"]).T
            f = f * c.real["tint"] if c.real["color_defect"] else np.ones((h, w, 3))
            c.plano = wp.array(f.astype(np.float32), dtype=wp.vec3, device=c.disp)
            c.neutro = wp.array(np.ones((h, w, 3), np.float32), dtype=wp.vec3, device=c.disp)
        # Las motas, la bruma y el ruido siguen el tiempo de esta escena: contaban desde que se abrió el simulador, y la misma demostración salía distinta según cuántas hubiera antes (2027-01-01)
        propio = t - p.get("since", 0.0)
        motas = _motas(p, propio)
        g = c.blancos
        a = p["viento"] * 0.8 + 0.1
        aire = np.array(db.inputs.color_polvo)
        wp.launch(_componer, dim=(h, w), device=c.disp, outputs=[c.medio],
                  inputs=[rgb, prof, wp.array(motas if len(motas) else np.zeros((1, 4)), dtype=wp.vec4, device=c.disp), len(motas),
                          -math.log(max(1.0 - p["bruma"], 1e-3)) / 0.8, wp.vec3(*map(float, aire)), wp.vec3(*map(float, g)), float(propio),
                          wp.vec2(a, 0.4 * a), int(p.get("semilla", 0))])
        real = p.get("real")
        k1 = -c.real["sharpening"] if real else 0.0                 # peso de los vecinos: negativo afila, como hace la D435i
        wp.launch(_defectos, dim=(h, w), device=c.disp, outputs=[c.sal],
                  inputs=[c.medio, c.plano if real else c.neutro, k1, (1 + 2 * k1) ** 2, float(p.get("rojo", 1.0)),
                          float(c.real["black_level"]) if real else 0.0, float(c.real["noise"]) if real else 0.0,
                          (int(p.get("semilla", 0)) * 100003 + round(1000 * propio)) & 0x7FFFFFFF])
        color = c.sal.numpy()
        if p["automatica"]:                                      # la cámara decide antes de su defecto de color
            _automatica(p, c.medio.numpy()[4::12, 4::12], dt)
    else:
        color = np.ascontiguousarray(rgb.numpy()[:, :, :3])
    c.color = color
    d = prof.numpy()
    zmin, zmax = db.inputs.rango_m
    ok = np.isfinite(d) & (d >= zmin) & (d <= zmax)
    mm = np.where(ok, np.rint(np.where(ok, d, 0.0) * 1000.0), 0).astype(np.uint16)
    ns = int(round(t * 1e9))
    c.mm = mm
    if c.grabar is not None:
        c.grabar.append((t, color, mm))
    if c.publicar:                                               # el grabador rápido lee color, mm y t directo de aquí
        c.pub_color.publish(_mensaje(color, "rgb8", 3, db.inputs.marco, ns))
        c.pub_prof.publish(_mensaje(mm, "16UC1", 2, db.inputs.marco, ns))


def cleanup(db):
    c = _CAM
    if c.listo:
        c.lector.detach()
        c.nodo.destroy_node()
    c.listo, c.ultimo = False, None
