"""Caja de control del xArm5 dentro del USD (guion del Script Node "caja_de_control").

En cada paso de física: juntas medidas -> caja -> mando de las juntas. El driver oficial de UFACTORY se conecta a ``inputs:ip`` como
al robot real. El código de la caja va en ``inputs:codigo_caja`` (tools/sim/celda_xarm5/virtual_control_box.py). No se edita aquí:
lo escribe build_cell.py.
"""
import time
import types

import carb
import numpy as np
import omni.timeline

_CAJA = types.SimpleNamespace(caja=None, art=None, idx=None, sub=None, siguiente=0.0)


def _al_parar(evento):
    if evento.type == int(omni.timeline.TimelineEventType.STOP):      # al volver a dar play, el robot parte de su pose inicial
        _CAJA.art = None


def _np(x):
    return x.numpy() if hasattr(x, "numpy") else np.asarray(x)


def setup(db):
    codigo = types.ModuleType("caja_de_control")
    exec(compile(db.inputs.codigo_caja, "virtual_control_box.py", "exec"), codigo.__dict__)
    puerto = db.inputs.puerto
    try:
        _CAJA.caja = codigo.VirtualControlBox(ip=db.inputs.ip, port_control=puerto)
    except PermissionError:                                            # los puertos < 1024 piden permiso: ver run_cell.sh
        puerto += 1000
        _CAJA.caja = codigo.VirtualControlBox(ip=db.inputs.ip, port_control=puerto)
        carb.log_warn(f"[caja xArm5] sin permiso para el puerto {puerto - 1000}: escucha en {puerto} y el driver oficial no la encontrará")
    _CAJA.sub = omni.timeline.get_timeline_interface().get_timeline_event_stream().create_subscription_to_pop(_al_parar)
    print(f"[caja xArm5] lista en {db.inputs.ip}:{puerto}", flush=True)


def _conectar(db):
    from isaacsim.core.experimental.prims import Articulation
    art = Articulation(db.inputs.robot)
    if not art.is_physics_tensor_entity_valid():                       # en el primer paso la física todavía no entrega juntas
        return False
    nombres = list(art.dof_names)
    _CAJA.idx = [nombres.index(f"joint{i}") for i in range(1, 6)] + [nombres.index("drive_joint")]
    q = _np(art.get_dof_positions())[0]
    _CAJA.caja.reset([float(q[i]) for i in _CAJA.idx[:5]], float(q[_CAJA.idx[5]]))
    _CAJA.art = art
    return True


def compute(db):
    c = _CAJA
    if c.art is None and not _conectar(db):
        return True
    # Entre dos pasos de física deja un mínimo de tiempo real: así los nodos de ROS alcanzan a leer el reloj y a contestar
    falta = c.siguiente - time.perf_counter()
    if falta > 0:
        time.sleep(falta)
    c.siguiente = time.perf_counter() + db.inputs.ms_min_por_paso * 1e-3
    q, dq = _np(c.art.get_dof_positions())[0], _np(c.art.get_dof_velocities())[0]
    tau = _np(c.art.get_dof_projected_joint_forces())[0] if any(c.caja._clients.values()) else np.zeros(len(q))      # solo va en los reportes
    j, g = c.idx[:5], c.idx[5]
    c.caja.set_measured(q[j].tolist(), dq[j].tolist(), tau[j].tolist(), float(q[g]))
    c.caja.step(db.inputs.dt)
    mando = np.array([c.caja.joint_targets() + [c.caja.gripper_target()]], dtype=np.float32)
    c.art.set_dof_position_targets(mando, dof_indices=c.idx)
    return True


def cleanup(db):
    if _CAJA.caja is not None:
        _CAJA.caja.close()
    _CAJA.caja = _CAJA.art = _CAJA.sub = None
