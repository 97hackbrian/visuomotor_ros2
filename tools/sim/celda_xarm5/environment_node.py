"""Ambiente de la celda (guion del Script Node "ambiente"): cielo, sol, nubes, follaje, viento, oclusiones, posición de la mesa y mantel.

Cada demostración pide un ambiente por ``/sim/ambiente/comando`` (JSON: {"semilla": 12, "escenario": "auto|exterior|mesa_real|
referencia", "nivel": 0..3}) y lee lo aplicado en ``/sim/ambiente/estado``. La misma semilla da siempre el mismo ambiente. Nada de esto
cambia el estado del robot. No se edita aquí: lo escribe build_cell.py (tools/sim/celda_xarm5/environment_node.py).
"""
import json
import math
import sys
import types

import carb
import numpy as np
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

_AMB = types.SimpleNamespace(p=None, nodo=None, ep=None, t=0.0, cuadro=0, cache={})
_DIMS = ("escenario nivel cielo giro altura nubosidad tinte luz_lab temp_lab follaje follaje_c persona oclusion oclusion_n delante viento viento_az "
         "polvo bruma motas objetivo mesa_r mesa_a aruco_0 aruco_1 aruco_tipo_0 aruco_tipo_1 mantel relieve tono calidez").split()
_PRIMOS = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127]
A = "/World/Ambiente"


def _compartido():
    return sys.modules.setdefault("celda_compartido", types.ModuleType("celda_compartido"))


def _sorteo(semilla):
    """Halton con dígitos permutados: cubre bien los rangos con pocas demostraciones y no repite patrones entre factores."""
    u = {}
    for d, b in zip(_DIMS, _PRIMOS):
        perm = np.r_[0, 1 + np.random.default_rng(1000 + b).permutation(b - 1)] if b > 2 else np.array([0, 1])
        i, f, x = int(semilla) + 1, 1.0, 0.0
        while i > 0:
            f /= b
            x += f * perm[i % b]
            i //= b
        u[d] = (x + np.random.default_rng(b).random()) % 1.0
    return u


def _entre(r, u):
    return r[0] + (r[1] - r[0]) * u


def _elige(pesos, u):
    nombres, w = list(pesos), np.cumsum(list(pesos.values()))
    return nombres[int(np.searchsorted(w / w[-1], u, side="right").clip(0, len(nombres) - 1))]


def _attr(ruta, nombre):
    k = (ruta, nombre)
    if k not in _AMB.cache:
        _AMB.cache[k] = omni.usd.get_context().get_stage().GetPrimAtPath(ruta).GetAttribute(nombre)
    return _AMB.cache[k]


def _pon(ruta, nombre, valor):
    _attr(ruta, nombre).Set(valor)


def _ver(ruta, si):
    _pon(ruta, "visibility", "inherited" if si else "invisible")


def _quat(ejes_grados):
    """Euler XYZ en grados (n, 3) -> cuaterniones (n, 4) como i, j, k, real."""
    h = np.radians(np.asarray(ejes_grados, float)) / 2
    (sx, sy, sz), (cx, cy, cz) = np.sin(h).T, np.cos(h).T
    return np.stack([sx * cy * cz - cx * sy * sz, cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz, cx * cy * cz + sx * sy * sz], -1)


def _hojas(ruta, pos, giro, escala=None, tipo=None):
    _pon(ruta, "positions", Vt.Vec3fArray.FromNumpy(np.asarray(pos, np.float32)))
    _pon(ruta, "orientations", Vt.QuathArray.FromNumpy(_quat(giro).astype(np.float16)))
    if escala is not None:
        _pon(ruta, "scales", Vt.Vec3fArray.FromNumpy(np.repeat(np.asarray(escala, np.float32)[:, None], 3, 1)))
        _pon(ruta, "protoIndices", Vt.IntArray.FromNumpy(np.asarray(tipo, np.int32)))


# ------------------------------------------------------------------------------------------------ una demostración
def _apoyo_al_azar(b, f):
    """Cuál de las posiciones naturales de una herramienta que rueda (asentar_herramienta.py) le toca al número ``f`` entre 0 y 1. ``None`` si no rueda."""
    if not b.get("apoyos"):
        return None
    w = np.array([q["peso"] for q in b["apoyos"]], float)
    w = np.cumsum(0.5 * w / w.sum() + 0.5 / len(w))   # mitad según lo que pasa al soltarla y mitad parejo: que las raras también aparezcan
    return int(min(np.searchsorted(w, f, side="right"), len(w) - 1))


def _apoyada(b, k):
    """Los datos de la herramienta en su posición ``k``. ``centro``, ``eje`` y ``cierre_deg``: en su marco sin rodar; ``agarre`` y ``cuat``: pegados a ella."""
    if k is None:
        return {**b, "centro": b["agarre"], "desp": [0.0, 0.0, 0.0], "cuat_apoyo": [1.0, 0.0, 0.0, 0.0]}
    q = b["apoyos"][k]                                # si hay que alinearse con hacia dónde mira, el marco de sujeción es fijo a la herramienta (``cuat`` de siempre)
    return {**b, **{v: q[v] for v in ("centro", "desp", "cuat_apoyo", "eje", "cierre_deg", "ancho_m", "huella", "mira" if b.get("mira") else "cuat")}}


def _episodio(semilla, escenario, nivel, herramienta=None, xy=None, giro=None, elevacion=0.0, apoyo=None):
    p, u, todas = _AMB.p, _sorteo(semilla), _AMB.c["herramientas"]
    ruta = next((r for r in todas if r.split("/")[-1] == herramienta), None) if herramienta else next(iter(todas), None)
    if herramienta and ruta is None:
        raise ValueError(f"no hay una herramienta {herramienta}: {[r.split('/')[-1] for r in todas]}")
    rng = np.random.default_rng([int(semilla), 77])
    if escenario == "auto":
        escenario = "mesa_real" if u["escenario"] < p["mezcla"]["mesa_real"] else "exterior"
    if nivel is None:
        w = p["mezcla"]["niveles_" + ("mesa_real" if escenario == "mesa_real" else "exterior")]
        nivel = int(_elige({i: x + 1e-9 for i, x in enumerate(w)}, u["nivel"]))
    ref = escenario == "referencia"
    s = 0.0 if ref else p["fuerza"][nivel]
    e = types.SimpleNamespace(semilla=int(semilla), escenario=escenario, nivel=0 if ref else nivel, s=s, ref=ref, u=u, rng=rng, fuera=escenario == "exterior", real=escenario == "mesa_real",
                              herramienta=ruta, sujecion=None, pose_xy=[float(v) for v in xy] if xy is not None else (todas[ruta]["pos"][:2] if ruta else None),
                              pose_giro=float(giro) if giro is not None else (todas[ruta]["giro"] if ruta else 0.0), apoyo=None, b=None)
    if ruta:                                          # la que rueda, siempre en una posición natural: la pedida o una al azar según la semilla
        n = len(todas[ruta].get("apoyos") or [])
        e.apoyo = None if not n else (int(apoyo) % n if apoyo is not None else _apoyo_al_azar(todas[ruta], np.random.default_rng([int(semilla), 78]).uniform()))
        e.b = _apoyada(todas[ruta], e.apoyo)
    m = {**p["mesa"], "radio_max_m": p["mesa_real"]["radio_max_m"] if e.real else p["mesa"]["radio_max_m"]}
    e.elevacion = min(max(float(elevacion or 0.0), 0.0), _AMB.c["elevacion_max_m"])
    donde = p["mesa_real"]["elevada" if e.elevacion > 0.05 else "baja"]                           # la real quedó en otro lugar al elevarla
    cx, cy = donde["centro_m"] if e.real else (0.0, 0.0)
    e.giro_mesa = donde["giro_deg"] + p["mesa_real"]["giro_max_deg"] * (2 * u["giro"] - 1) if e.real else 0.0
    e.rojo = _entre(p["mesa_real"]["rojo"], u["calidez"] ** 2) if e.real else 1.0
    r, a = m["radio_max_m"] * math.sqrt(u["mesa_r"]), 2 * math.pi * u["mesa_a"]
    dx, dy = cx + r * math.cos(a), cy + r * math.sin(a)
    e.mesa = (0.0, 0.0) if ref else (round(abs(dx) if dx < -m["hacia_el_robot_max_m"] else dx, 4), round(dy, 4))
    estado = lambda x: "libre" if x < p["aruco"]["libre"] else ("parcial" if x < p["aruco"]["libre"] + p["aruco"]["parcial"] else "tapado")
    e.aruco = ["libre", "libre"] if ref else [estado(u["aruco_0"]), estado(u["aruco_1"])]
    e.viento = 0.0 if not e.fuera else s * (0.25 + 0.75 * u["viento"])
    e.viento_az = 2 * math.pi * u["viento_az"]
    e.follaje = e.fuera and s > 0 and u["follaje"] < p["follaje"]["probabilidad"]
    e.oclusion = 0 if (not e.fuera or s == 0 or u["oclusion"] > p["oclusion"]["probabilidad"]) else 1 + int(u["oclusion_n"] * (p["oclusion"]["hojas_max"] - 1) * s + 0.5)
    e.delante = e.fuera and s > 0 and u["delante"] < p["oclusion"]["delante"] * s
    con_polvo = e.fuera and s > 0 and u["polvo"] < p["polvo"]["probabilidad"]
    e.bruma = p["polvo"]["bruma_a_08m"] * s * (0.3 + 0.7 * u["bruma"]) if con_polvo else 0.0
    e.motas = int(round(p["polvo"]["motas"] * s * u["motas"])) if con_polvo else 0
    e.objetivo = 1.0 if ref else _entre(p["mesa_real" if e.real else "camara"]["objetivo"], u["objetivo"])
    return e


def _luz(e):
    p, c, u = _AMB.p, _AMB.c, e.u
    domo, sol = "/World/Luces/ambiente", A + "/sol"
    for i in range(c["tubos"]):
        _ver(f"/World/Luces/techo_{i}", not e.fuera)
    e.sol_I, e.nubes, e.sol_dir = 0.0, [], None
    if not e.fuera:
        k = 1 + p["mesa_real"]["luz"] * e.s * (2 * u["luz_lab"] - 1)
        kt = p["mesa_real"]["temperatura_k"] * e.s * (2 * u["temp_lab"] - 1)
        _pon(domo, "inputs:texture:file", Sdf.AssetPath(""))
        _pon(domo, "inputs:enableColorTemperature", True)
        _pon(domo, "inputs:intensity", float(c["domo_lab"] * k))
        for i in range(c["tubos"]):
            _pon(f"/World/Luces/techo_{i}", "inputs:intensity", float(c["techo_lab"] * k * (1 + 0.5 * e.s * (e.rng.random() - 0.5))))
            _pon(f"/World/Luces/techo_{i}", "inputs:colorTemperature", float(c["temp_lab"] + kt))
        _pon(domo, "inputs:colorTemperature", float(c["temp_lab"] + kt))
        _ver(sol, False)
        e.cielo = None
        return
    x = p["exterior"]
    e.cielo = _elige(x["cielos"], u["cielo"])
    q = c["cielos"][e.cielo]
    giro = 360.0 * u["giro"]
    altura = float(np.clip(q["altura_deg"] + x["altura_sol_vaiven_deg"] * e.s * (2 * u["altura"] - 1), x["altura_sol_min_deg"], 80))
    rel = min(x["relacion_max"], max(x["relacion_min"], q["relacion_sol"])) * (1 - 0.85 * e.s * u["nubosidad"]) if q["sol"] else 0.0
    _pon(domo, "inputs:texture:file", Sdf.AssetPath(q["archivo"]))
    _pon(domo, "inputs:enableColorTemperature", False)
    _pon(domo, "inputs:intensity", float(x["intensidad_cielo"]))
    _pon(domo, "xformOp:rotateZ", float(giro))
    az, el = math.radians(q["azimut_deg"] + giro), math.radians(altura)
    d = Gf.Vec3d(math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    _ver(sol, rel > 0.02)
    _pon(sol, "xformOp:orient", Gf.Rotation(Gf.Vec3d(0, 0, 1), d).GetQuat())
    t = x["tinte_sol"] * (0.7 + 0.6 * u["tinte"])
    _pon(sol, "inputs:color", Gf.Vec3f(*(1 + t * (np.array(q["color_sol"]) - 1)).clip(0.05, 3).tolist()))
    _pon(sol, "inputs:angle", float(0.6 + 5 * e.s * u["nubosidad"] ** 2))
    e.sol_I = rel * x["intensidad_cielo"] * q["luz_horizontal"] / (math.pi * math.sin(el))         # ver prepare_sky.py
    e.sol_dir, e.altura, e.relacion, e.giro = np.array(d), altura, rel, giro
    n, tn = p["nubes"], 0.0
    while e.s > 0 and rel > 0.3 and tn < 180:                                                      # nubes que pasan delante del sol
        tn += _entre(n["cada_s"], e.rng.random())
        baja = 1 - (1 - _entre(n["baja_a"], e.rng.random())) * e.s
        a, b, z = _entre(n["rampa_s"], e.rng.random()), _entre(n["dura_s"], e.rng.random()), _entre(n["rampa_s"], e.rng.random())
        e.nubes.append((tn, tn + a, tn + a + b, tn + a + b + z, baja))
        tn += a + b + z


def _lleva(e):
    """Función que pasa un punto (x, y) de la mesa nominal a la de esta demostración."""
    g = math.radians(e.giro_mesa)
    c0, R = np.array(_AMB.c["mesa_centro"]), np.array([[math.cos(g), -math.sin(g)], [math.sin(g), math.cos(g)]])
    return lambda q: R @ (np.asarray(q, float) - c0) + c0 + e.mesa


def _prever_sujecion(e):
    """Dónde quedará el punto de sujeción, sin mover nada: en link_base, hacia dónde cierran los dedos (da igual sumar 180), eje de la parte que se toma y ancho."""
    if not e.herramienta:
        return None
    b = e.b
    a = math.radians(e.pose_giro)
    gx, gy, gz = b["centro"]
    q = _lleva(e)([e.pose_xy[0] + gx * math.cos(a) - gy * math.sin(a), e.pose_xy[1] + gx * math.sin(a) + gy * math.cos(a)])
    g, (ex, ey, ez) = a + math.radians(e.giro_mesa), b["eje"]
    return {"xyz_m": [round(float(v), 4) for v in (*q, b["pos"][2] + gz + e.elevacion - _AMB.c["base_z"])],
            "cierre_deg": round((b["cierre_deg"] + e.pose_giro + e.giro_mesa + 90) % 180 - 90, 2), "ancho_m": round(b["ancho_m"], 4),
            "mesa_m": round(_AMB.c["mesa_z"] + e.elevacion - _AMB.c["base_z"], 4),
            "eje": [round(v, 4) for v in (ex * math.cos(g) - ey * math.sin(g), ex * math.sin(g) + ey * math.cos(g), ez)],
            "brida_m": b.get("brida_m"), "despeje_m": b.get("despeje_m"),
            "mira": b.get("mira") and [round(v, 4) for v in (b["mira"][0] * math.cos(g) - b["mira"][1] * math.sin(g), b["mira"][0] * math.sin(g) + b["mira"][1] * math.cos(g), b["mira"][2])]}


def _sobra_en_la_mesa(e):
    """Metros entre la herramienta y el borde más cercano de la mesa (negativo: cuelga). La mesa y la herramienta se corren juntas: basta la pose nominal."""
    lx, ly, g = _AMB.c["mesa_lados"]
    d, g = np.array(e.pose_xy) - _AMB.c["mesa_centro"], math.radians(g)
    x, y = d[0] * math.cos(g) + d[1] * math.sin(g), -d[0] * math.sin(g) + d[1] * math.cos(g)
    llega = lambda grados: max(e.b["huella"][int(k) % 72] for k in (math.floor((grados - e.pose_giro + math.degrees(g)) / 5), math.ceil((grados - e.pose_giro + math.degrees(g)) / 5)))
    return min(lx / 2 - x - llega(0), lx / 2 + x - llega(180), ly / 2 - y - llega(90), ly / 2 + y - llega(270))


def _volcada(e):
    """Grados entre cómo se pidió la herramienta y cómo está ahora, sin contar el giro sobre la mesa."""
    q = _cuerpos()[e.herramienta].get_world_poses()[1]
    q = np.asarray(q.numpy() if hasattr(q, "numpy") else q, float)[0]
    arriba = Gf.Rotation(Gf.Quatd(*map(float, e.b["cuat_apoyo"])).GetInverse()).TransformDir(Gf.Vec3d(0, 0, 1))
    return math.degrees(math.acos(min(max(Gf.Rotation(Gf.Quatd(*q.tolist())).TransformDir(arriba)[2], -1.0), 1.0)))


def _objetos(e):
    p, c, rng = _AMB.p, _AMB.c, e.rng
    dx, dy = e.mesa
    top = c["mesa_z"] + e.elevacion
    lleva = _lleva(e)
    t = lleva([0.0, 0.0])
    for ruta in ("/World/Mesa", "/World/Marcadores"):
        _pon(ruta, "xformOp:translate", Gf.Vec3d(float(t[0]), float(t[1]), e.elevacion))
        _pon(ruta, "xformOp:rotateZ", float(e.giro_mesa))
    if not e.ref or _AMB.ep is not None:              # al abrir el mundo la herramienta ya está en su lugar
        _cuerpos()
        for ruta, base in c["herramientas"].items():
            if ruta == e.herramienta:
                h, (ox, oy, oz) = math.radians(e.pose_giro), e.b["desp"]          # al rodar, el punto de sujeción queda sobre el mismo lugar de la mesa
                q = np.array(e.pose_xy) + [ox * math.cos(h) - oy * math.sin(h), ox * math.sin(h) + oy * math.cos(h)]
                _mover_herramienta(ruta, [*lleva(q), base["pos"][2] + oz + e.elevacion + 0.002], e.pose_giro + e.giro_mesa, e.b["cuat_apoyo"])
            else:
                _mover_herramienta(ruta, base["espera"], 0.0)
            _ver(ruta, ruta == e.herramienta)
    # Mantel: relieve, tono y suciedad
    k = "/World/Materiales/mantel/Shader"
    v = lambda n: 0.5 if e.ref else e.u[n]
    e.mantel = None if e.ref else int(e.u["mantel"] * len(c["mantel_fotos" if e.real else "mantel_normales"]))
    _pon(k, "inputs:diffuse_texture", Sdf.AssetPath(c["mantel_fotos"][e.mantel] if e.real else ""))
    _pon(k, "inputs:normalmap_texture", Sdf.AssetPath(c["mantel_normales"][0 if not e.fuera else e.mantel]))
    _pon(k, "inputs:bump_factor", float(c["mantel_relieve"] if e.ref else (p["mesa_real"]["relieve"] if e.real else _entre(p["mantel"]["relieve"], e.u["relieve"]))))
    for t, rgb in (p["mesa_real"]["tapas_rgb"] if e.real else c["tapas_rgb"]).items():
        _pon(f"/World/Materiales/{t}/Shader", "inputs:diffuse_color_constant", Gf.Vec3f(*map(float, rgb)))
    tono = 1.0 if not e.fuera else _entre(p["mantel"]["tono"], e.u["tono"])
    cal = p["mantel"]["calidez"] * (2 * v("calidez") - 1) if e.fuera else 0.0
    _pon(k, "inputs:diffuse_color_constant", Gf.Vec3f(*(np.array(c["mantel_color"]) * tono * [1 + cal, 1, 1 - cal]).clip(0, 0.95).tolist()))
    e.sujecion = _prever_sujecion(e)
    agarre = [np.array(e.sujecion["xyz_m"][:2])] if e.sujecion else []
    largo = [c["herramientas"][e.herramienta]["radio_m"]] if e.sujecion else []
    # ArUco: libre, tapado en parte o del todo, con papel, trapo u hojas. El montón de hojas, nunca sobre el punto de sujeción
    for i, (xy, est) in enumerate(zip(c["aruco_xy"], e.aruco)):
        x = e.u[f"aruco_tipo_{i}"]
        tipo = ("papel" if x < 0.55 else "trapo") if e.real else ("papel" if x < 0.4 else ("trapo" if x < 0.7 else "hojas"))
        xy = lleva(xy) - [dx, dy]
        if tipo == "hojas" and any(np.linalg.norm(xy + [dx, dy] - g) < p["aruco"]["hojas_lejos_del_agarre_m"] for g in agarre):
            tipo = "papel"
        for t in ("papel", "trapo", "hojas"):
            _ver(f"{A}/tapa_{i}/{t}", est != "libre" and t == tipo)
        lejos = 0.0 if est == "tapado" else rng.uniform(0.045, 0.06)
        a = rng.uniform(0, 2 * math.pi)
        _pon(f"{A}/tapa_{i}", "xformOp:translate", Gf.Vec3d(xy[0] + dx + lejos * math.cos(a), xy[1] + dy + lejos * math.sin(a), top))
        _pon(f"{A}/tapa_{i}", "xformOp:rotateZ", float(rng.uniform(0, 360)))
    # Hojas sobre la herramienta y la mesa; nunca encima del punto de sujeción
    n, pos = c["n_sueltas"], []
    for i in range(n):
        for _ in range(60):
            if i < e.oclusion and agarre:
                g = agarre[i % len(agarre)]
                a = rng.uniform(0, 2 * math.pi)
                q = g + rng.uniform(p["oclusion"]["radio_libre_m"] + 0.03, largo[i % len(agarre)]) * np.array([math.cos(a), math.sin(a)])
            else:
                q = np.array([rng.uniform(0.44, 1.06) + dx, rng.uniform(-0.34, 0.32) + dy])
            if all(np.linalg.norm(q - g) > p["oclusion"]["radio_libre_m"] + 0.03 for g in agarre):
                break
        pos.append([*q, top + (0.024 if i < e.oclusion else 0.006)])
    ver = e.fuera and e.s > 0
    esc = rng.uniform(0.045, 0.075, n) * (np.arange(n) < (e.oclusion + (4 + int(8 * e.s) if e.fuera else 0)))
    e.sueltas = np.array(pos)
    e.sueltas_giro = np.c_[rng.uniform(-14, 14, n), rng.uniform(-14, 14, n), rng.uniform(0, 360, n)]
    _ver(A + "/sueltas", ver)
    if ver:
        _hojas(A + "/sueltas", e.sueltas, e.sueltas_giro, np.maximum(esc, 1e-4), rng.integers(0, 4, n))
    # Follaje entre la mesa y el sol: da sombra sobre la mesa sin entrar en la imagen
    _ver(A + "/follaje", e.follaje)
    if e.follaje:
        n = p["follaje"]["hojas"]
        d = e.sol_dir if e.sol_dir is not None else np.array([0.2, -0.3, 0.93])
        g = max(3, int(26 * (0.25 + 0.75 * e.u["follaje_c"]) * (0.4 + 0.6 * e.s)))
        base = np.c_[rng.uniform(0.35, 1.15, g) + dx, rng.uniform(-0.42, 0.40, g) + dy, np.full(g, top)]
        ramas = base + d * rng.uniform(*p["follaje"]["distancia_m"], g)[:, None]
        e.follaje_pos = ramas[rng.integers(0, g, n)] + rng.normal(0, 0.075, (n, 3))
        e.follaje_giro = np.c_[rng.uniform(-55, 55, n), rng.uniform(-55, 55, n), rng.uniform(0, 360, n)]
        e.follaje_fase = rng.uniform(0, 2 * math.pi, (n, 3))
        _hojas(A + "/follaje", e.follaje_pos, e.follaje_giro, rng.uniform(0.04, 0.085, n), rng.integers(0, 2, n))
    # Ramita entre la cámara y la mesa, a un lado del camino del gripper
    _ver(A + "/ramita", e.delante)
    if e.delante:
        lado = 1 if rng.random() < 0.5 else -1
        e.ramita = np.array([rng.uniform(0.40, 0.55), lado * rng.uniform(0.13, 0.20), rng.uniform(0.86, 0.95)])
        _pon(A + "/ramita", "xformOp:translate", Gf.Vec3d(*e.ramita.tolist()))
        _pon(A + "/ramita", "xformOp:rotateZ", float(rng.uniform(0, 360)))
    e.persona = None
    if e.sol_dir is not None and e.s >= 0.6 and 18 < e.altura < 62 and e.u["persona"] < p["persona"]["probabilidad"]:
        h = e.sol_dir[:2] / np.linalg.norm(e.sol_dir[:2])
        dist = min(1.9, 0.55 + 1.0 / math.tan(math.radians(e.altura)))
        centro = np.array([0.75, 0.0]) + h * dist
        if np.linalg.norm(centro) > 1.0:                                                           # no camina a través del robot
            e.persona = (centro, np.array([-h[1], h[0]]), _entre(p["persona"]["velocidad_m_s"], rng.random()), rng.uniform(3, 10))
    _ver(A + "/persona", False)
    _ver(A + "/volando", False)
    e.vuelos = [] if e.viento < 0.15 else list(np.cumsum(rng.exponential(p["viento"]["hoja_volando_cada_s"] / e.viento, 12)))


def _cuerpos():
    """Los cuerpos rígidos de TODAS las herramientas, antes de mover ninguna: crear uno hace que PhysX relea la escena y devuelva las demás a la pose del
    archivo. Con varias herramientas, la primera orden dejaba la suya sin mover (y la mesa, al subir, la atravesaba)."""
    from isaacsim.core.experimental.prims import RigidPrim
    for ruta, d in _AMB.c["herramientas"].items():
        if ruta not in _AMB.cuerpos:
            _AMB.cuerpos[ruta] = RigidPrim(ruta + "/cuerpo" if d.get("bisagra") else ruta)
            if d.get("bisagra"):                          # una tijera con bisagra son dos cuerpos: abierta, los dos tienen la misma pose
                _AMB.brazos[ruta] = RigidPrim(ruta + "/brazo")
    return _AMB.cuerpos


def _pose(cuerpo):
    """Posición (Gf.Vec3d) y orientación (Gf.Quatd) de un cuerpo rígido, ahora."""
    p, q = (np.asarray(v.numpy() if hasattr(v, "numpy") else v, float)[0] for v in cuerpo.get_world_poses())
    return Gf.Vec3d(*p.tolist()), Gf.Quatd(*q.tolist())


def _bisagra(e):
    """Cuántos grados se cerró la tijera desde abierta. ``None`` si la herramienta no tiene bisagra."""
    if not (e.herramienta and e.b.get("bisagra")):
        return None
    (_, a), (_, b) = _pose(_cuerpos()[e.herramienta]), _pose(_AMB.brazos[e.herramienta])
    return 2 * math.degrees(math.acos(min(abs((a.GetInverse() * b).GetReal()), 1.0)))


def _resorte(e):
    """El resorte de una tijera con bisagra, estirado entre sus dos mitades. Solo se ve: la fuerza la hace la bisagra."""
    b, ruta = e.b["bisagra"], e.herramienta
    (pc, qc), (pb, qb) = _pose(_cuerpos()[ruta]), _pose(_AMB.brazos[ruta])
    a0, b0 = np.array(b["resorte_cuerpo_m"]), np.array(b["resorte_brazo_m"])
    a1 = np.array(pc + Gf.Rotation(qc).TransformDir(Gf.Vec3d(*a0.tolist())))
    b1 = np.array(pb + Gf.Rotation(qb).TransformDir(Gf.Vec3d(*b0.tolist())))
    base = lambda u, z: np.stack([u, np.cross(z, u), z])                       # filas: a lo largo, de costado, arriba
    l0, l1 = np.linalg.norm(b0 - a0), np.linalg.norm(b1 - a1)
    u1, z1 = (b1 - a1) / l1, np.array(Gf.Rotation(qc).TransformDir(Gf.Vec3d(0, 0, 1)))
    z1 = z1 - u1 * (z1 @ u1)
    m = np.eye(4)
    m[:3, :3] = base((b0 - a0) / l0, np.array([0.0, 0.0, 1.0])).T @ np.diag([l1 / l0, 1.0, 1.0]) @ base(u1, z1 / np.linalg.norm(z1))
    m[3, :3] = a1 - a0 @ m[:3, :3]
    raiz = UsdGeom.XformCache().GetLocalToWorldTransform(omni.usd.get_context().get_stage().GetPrimAtPath(ruta))
    _pon(ruta + "/resorte", "xformOp:transform", Gf.Matrix4d(*m.flatten().tolist()) * raiz.GetInverse())


def _mover_herramienta(ruta, pos, giro_deg, apoyo=(1.0, 0.0, 0.0, 0.0)):
    """Con la física corriendo se mueve el cuerpo rígido; si no, su transformación. ``apoyo``: cómo está rodada (cuaternión), antes del giro sobre la mesa."""
    pos, h = [float(v) for v in pos], math.radians(giro_deg) / 2
    q = Gf.Quatd(math.cos(h), 0.0, 0.0, math.sin(h)) * Gf.Quatd(*map(float, apoyo))
    giro = [q.GetReal(), *q.GetImaginary()]
    try:
        for c in filter(None, (_cuerpos()[ruta], _AMB.brazos.get(ruta))):
            c.set_world_poses(np.array([pos], np.float32), np.array([giro], np.float32))
            c.set_velocities(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32))
    except Exception:  # noqa: BLE001 - sin física lista
        _pon(ruta, "xformOp:translate", Gf.Vec3d(*pos))


def _sesion():
    """Los cambios van a la capa de sesión: el archivo del mundo nunca queda modificado."""
    st = omni.usd.get_context().get_stage()
    return Usd.EditContext(st, st.GetSessionLayer())


def aplicar(semilla, escenario="auto", nivel=None, **herramienta):
    e = _episodio(semilla, escenario, nivel, **herramienta)
    with _sesion():
        _luz(e)
        _objetos(e)
    _AMB.ep, _AMB.t, _AMB.cuadro = e, 0.0, 0
    im = _compartido()
    im.imagen = {"automatica": not e.ref, "objetivo": e.objetivo, "bruma": e.bruma, "motas": e.motas, "viento": e.viento, "semilla": e.semilla, "reinicio": True,
                 "blancos": 0.0 if e.ref else (1.0 if e.real else _AMB.p["camara"]["fuerza_blancos"]), "real": not e.ref, "rojo": e.rojo}
    with _sesion():
        _continuo(e, 0.0)
    return e


def _continuo(e, t):
    if e.fuera and e.sol_I > 0:
        k = 1.0
        for a, b, c_, d, baja in e.nubes:
            if a < t < d:
                x = (t - a) / (b - a) if t < b else (1.0 if t < c_ else (d - t) / (d - c_))
                k = 1 - (1 - baja) * x * x * (3 - 2 * x)
        _pon(A + "/sol", "inputs:intensity", float(e.sol_I * k))
        e.nube = k
    w = e.viento
    rafaga = w * (0.55 + 0.45 * math.sin(0.55 * t + e.u["viento"] * 6) * math.sin(0.23 * t + 1)) if w else 0.0
    dirv = np.array([math.cos(e.viento_az), math.sin(e.viento_az), 0.0])
    if e.follaje and w and _AMB.cuadro % 2 == 0:
        f = e.follaje_fase
        osc = np.sin(2 * math.pi * np.array([0.7, 1.1, 1.6]) * t + f)
        _hojas(A + "/follaje", e.follaje_pos + rafaga * (0.05 * osc[:, :1] * dirv + 0.05 * dirv + 0.012 * osc), e.follaje_giro + 24 * rafaga * osc)
    if e.delante and w:
        _pon(A + "/ramita", "xformOp:translate", Gf.Vec3d(*(e.ramita + 0.02 * rafaga * np.array([math.sin(5 * t), math.sin(6.3 * t + 1), 0.3 * math.sin(4 * t)])).tolist()))
    vuela = next((v for v in e.vuelos if v < t < v + 1.2), None)
    if vuela is not None:
        s = (t - vuela) * (0.9 + 0.8 * w) - 0.7
        q = np.array([0.62, 0.0, 0.66]) + s * dirv + [0, 0, 0.05 * math.sin(9 * t)]
        _pon(A + "/volando", "xformOp:translate", Gf.Vec3d(*q.tolist()))
        _pon(A + "/volando", "xformOp:rotateXYZ", Gf.Vec3f(400 * t % 360, 260 * t % 360, 0))
    if getattr(e, "_vuela", None) != (vuela is not None):
        e._vuela = vuela is not None
        _ver(A + "/volando", e._vuela)
    if e.persona:
        centro, lado, v, t0 = e.persona
        s = (t - t0) * v - 1.6
        q = centro + lado * s
        dentro = -1.6 <= s <= 1.6
        if dentro:
            _pon(A + "/persona", "xformOp:translate", Gf.Vec3d(float(q[0]), float(q[1]), 0.0))
        if getattr(e, "_persona", None) != dentro:
            e._persona = dentro
            _ver(A + "/persona", dentro)
    # Vibración de la cámara: solo en la imagen, el estado del robot no la ve
    v = _AMB.p["viento"]
    if w or getattr(e, "_vibro", False):
        n = lambda k: math.sin(2 * math.pi * (3.1 + 1.7 * k) * t + k) * 0.6 + math.sin(2 * math.pi * (6.3 + 0.9 * k) * t + 2 * k) * 0.4
        mm, deg = v["vibracion_mm"] * rafaga, v["vibracion_deg"] * rafaga
        R = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), deg * n(0)) * Gf.Rotation(Gf.Vec3d(0, 1, 0), deg * n(1)) * Gf.Rotation(Gf.Vec3d(0, 0, 1), deg * n(2)))
        R.SetTranslateOnly(Gf.Vec3d(*(1e-3 * mm * np.array([n(3), n(4), n(5)])).tolist()))
        _pon(_AMB.c["camara"], "xformOp:transform", R * _AMB.cam0)
        e._vibro = True


def _sujecion_ahora(e):
    """Dónde está AHORA el punto de sujeción (la herramienta puede moverse): posición en link_base y cuaternión. x = hacia donde cierran los dedos; y = eje de la parte.
    En una tijera con bisagra, a medio camino entre las dos mitades: al cerrarla giran al revés una de la otra y ese punto no se mueve."""
    b, L = e.b, [_pose(c) for c in (_cuerpos()[e.herramienta], _AMB.brazos.get(e.herramienta)) if c is not None]
    p = sum((p + Gf.Rotation(q).TransformDir(Gf.Vec3d(*b["agarre"])) for p, q in L), Gf.Vec3d(0)) / len(L)
    v = [np.array([q.GetReal(), *q.GetImaginary()]) for _, q in L]
    q = sum(x if x @ v[0] >= 0 else -x for x in v)
    o = Gf.Quatd(*(q / np.linalg.norm(q)).tolist()) * Gf.Quatd(*b["cuat"])
    return (p[0], p[1], p[2] - _AMB.c["base_z"]), o


def _publicar_sujecion(e):
    p, o = _sujecion_ahora(e)
    m = _AMB.Pose()
    from isaacsim.core.simulation_manager import SimulationManager
    ns = int(round(SimulationManager._simulation_manager_interface.get_simulation_time_monotonic() * 1e9))
    m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id = ns // 10**9, ns % 10**9, "link_base"
    m.pose.position.x, m.pose.position.y, m.pose.position.z = p
    m.pose.orientation.w, (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z) = o.GetReal(), o.GetImaginary()
    _AMB.pub_sujecion.publish(m)


def _estado(e, listo):
    """Todo lo sorteado y aplicado: va al tópico de estado y a cada demostración grabada."""
    return {"semilla": e.semilla, "escenario": e.escenario, "nivel": e.nivel, "listo": listo, "mesa_dx_dy_m": list(e.mesa), "mesa_giro_deg": round(e.giro_mesa, 2), "elevacion_m": e.elevacion,
         "herramienta": e.herramienta and e.herramienta.split("/")[-1], "apoyo": e.apoyo, "rodado_deg": None if e.apoyo is None else e.b["apoyos"][e.apoyo]["rodado_deg"], "sujecion": e.sujecion, "aruco": e.aruco, "cielo": e.cielo,
         "sol": None if not e.fuera or not e.sol_I else {"altura_deg": round(e.altura, 1), "azimut_deg": round(math.degrees(math.atan2(e.sol_dir[1], e.sol_dir[0])) % 360, 1), "relacion": round(e.relacion, 2)},
         "nubes": len(e.nubes), "follaje": bool(e.follaje), "hojas_sobre_herramienta": e.oclusion, "ramita": bool(e.delante), "persona": e.persona is not None,
         "viento": round(e.viento, 2), "bruma": round(e.bruma, 3), "motas": e.motas, "mantel": e.mantel,
         "sorteo": {k: round(v, 4) for k, v in e.u.items()}}


def _publicar(e, listo):
    if _AMB.nodo is not None:
        from std_msgs.msg import String
        _AMB.pub.publish(String(data=json.dumps(_estado(e, listo))))


def setup(db):
    _AMB.p, _AMB.c = json.loads(db.inputs.parametros), json.loads(db.inputs.celda)
    _AMB.cuerpos, _AMB.brazos, _AMB.cache, _AMB.pedido = {}, {}, {}, None
    raiz = omni.usd.get_context().get_stage().GetRootLayer()
    for q in _AMB.c["cielos"].values():
        q["archivo"] = raiz.ComputeAbsolutePath(q["archivo"])
    for k in ("mantel_normales", "mantel_fotos"):
        _AMB.c[k] = [raiz.ComputeAbsolutePath(x) for x in _AMB.c[k]]
    _AMB.cam0 = Gf.Matrix4d(_attr(_AMB.c["camara"], "xformOp:transform").Get())
    try:
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String
        if not rclpy.ok():
            rclpy.init()
        _AMB.nodo = rclpy.create_node("ambiente_celda")
        _AMB.pub = _AMB.nodo.create_publisher(String, _AMB.p["topicos"]["estado"], QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        from geometry_msgs.msg import PoseStamped
        _AMB.pub_sujecion, _AMB.Pose = _AMB.nodo.create_publisher(PoseStamped, _AMB.p["topicos"]["sujecion"], 10), PoseStamped
        _AMB.nodo.create_subscription(String, _AMB.p["topicos"]["comando"], lambda m: setattr(_AMB, "pedido", m.data), 5)
    except Exception as x:  # noqa: BLE001 - sin ROS el ambiente funciona igual
        print("[ambiente] sin ROS:", x, flush=True)
    i = _AMB.p["inicial"]
    aplicar(i["semilla"], i["escenario"], i["nivel"])


def compute(db):
    if _AMB.nodo is not None:
        import rclpy
        rclpy.spin_once(_AMB.nodo, timeout_sec=0)
        if _AMB.pedido is not None:
            texto, _AMB.pedido = _AMB.pedido, None
            try:
                q = json.loads(texto)
                aplicar(int(q.get("semilla", 0)), q.get("escenario", "auto"), q.get("nivel"), **{k: q[k] for k in ("herramienta", "xy", "giro", "elevacion", "apoyo") if k in q})
                _publicar(_AMB.ep, False)
            except (ValueError, KeyError, TypeError) as x:
                print("[ambiente] pedido inválido:", texto[:120], x, flush=True)
    e = _AMB.ep
    _AMB.cuadro += 1
    _AMB.t += db.inputs.dt
    with _sesion():
        _continuo(e, _AMB.t)
        if e.herramienta and e.b.get("bisagra") and _AMB.cuadro > 1:
            try:
                _resorte(e)
            except Exception as x:  # noqa: BLE001 - en los primeros cuadros la física todavía no entrega poses
                if _AMB.cuadro == int(db.inputs.cuadros_listo):
                    print("[ambiente] el resorte no se mueve:", x, flush=True)
    if _AMB.nodo is not None and e.herramienta and _AMB.cuadro > 1:
        try:
            _publicar_sujecion(e)
        except Exception as x:  # noqa: BLE001 - en los primeros cuadros la física todavía no entrega poses
            if _AMB.cuadro == int(db.inputs.cuadros_listo):
                print("[ambiente] sin pose de la herramienta:", x, flush=True)
    # DLSS guarda los cuadros anteriores: sin este reinicio queda un rastro de la escena previa (lo tapado, la herramienta movida) por cientos
    # de cuadros. Dos veces: al cambiar los objetos y cuando ya cargaron las texturas.
    if _AMB.cuadro in (2, 5, 13, 16):
        carb.settings.get_settings().set("/rtx-transient/post/dlss/forceParamReset", _AMB.cuadro in (2, 13))
    if _AMB.cuadro == int(db.inputs.cuadros_listo):          # la textura del cielo y la exposición ya se asentaron
        _publicar(e, True)
    return True


def cleanup(db):
    if _AMB.nodo is not None:
        _AMB.nodo.destroy_node()
    _AMB.nodo = _AMB.ep = None
