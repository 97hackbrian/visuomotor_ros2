"""Profundidad alineada al color, como la publica realsense2_camera: 16UC1 en milímetros, 0 = sin dato (guion del Script Node
"profundidad_mm"). Lleva la misma marca de tiempo que la imagen de color del mismo cuadro. No se edita aquí: lo escribe build_cell.py.
"""
import array
import types

import numpy as np

_PROF = types.SimpleNamespace(pub=None, nodo=None, prof=None, ref=None, ultimo=None)


def _iniciar(db):
    import omni.replicator.core as rep
    import rclpy
    from sensor_msgs.msg import Image
    if not rclpy.ok():
        rclpy.init()
    p = _PROF
    p.prof, p.ref = (rep.AnnotatorRegistry.get_annotator(n) for n in ("distance_to_image_plane", "ReferenceTime"))
    for a in (p.prof, p.ref):
        a.attach(db.inputs.render)
    p.Image = Image
    p.nodo = rclpy.create_node("d435i_profundidad")
    p.pub = p.nodo.create_publisher(Image, db.inputs.topico, 10)


def compute(db):
    p = _PROF
    if not db.inputs.render:
        return True
    if p.pub is None:
        _iniciar(db)
        return True
    r = p.ref.get_data()
    cuadro = (int(r["referenceTimeNumerator"]), int(r["referenceTimeDenominator"])) if r else None
    d = np.asarray(p.prof.get_data())
    if not cuadro or not cuadro[1] or cuadro == p.ultimo or d.ndim != 2 or d.size == 0:
        return True
    p.ultimo = cuadro
    from isaacsim.core.simulation_manager import SimulationManager
    t = SimulationManager._simulation_manager_interface.get_simulation_time_monotonic_at_time(cuadro)      # el mismo reloj que /clock
    zmin, zmax = db.inputs.rango_m
    ok = np.isfinite(d) & (d >= zmin) & (d <= zmax)
    mm = np.where(ok, np.rint(np.where(ok, d, 0.0) * 1000.0), 0).astype(np.uint16)
    m = p.Image()
    ns = int(round(t * 1e9))
    m.header.stamp.sec, m.header.stamp.nanosec = ns // 10**9, ns % 10**9
    m.header.frame_id = db.inputs.marco
    m.height, m.width, m.encoding, m.is_bigendian, m.step = d.shape[0], d.shape[1], "16UC1", 0, 2 * d.shape[1]
    m.data = array.array("B", mm.tobytes())
    p.pub.publish(m)
    return True


def cleanup(db):
    p = _PROF
    if p.pub is not None:
        for a in (p.prof, p.ref):
            a.detach()
        p.nodo.destroy_node()
    p.pub = p.ultimo = None
