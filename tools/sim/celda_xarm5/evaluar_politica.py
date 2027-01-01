#!/usr/bin/env python3
"""Evalúa una política en la celda simulada (dentro de Isaac, sin ROS), con posiciones fijadas de antemano. No guarda episodios.

    ./python.sh evaluar_politica.py MUNDO.usda preparar POSICIONES.json [--por-celda 10]          # una vez, antes de tener modelos
    ./python.sh evaluar_politica.py MUNDO.usda evaluar POSICIONES.json SALIDA --politica servidor [--puerto 5791]
    ./python.sh evaluar_politica.py MUNDO.usda evaluar POSICIONES.json SALIDA --politica experto   # comprobación: debe dar ~100 %
La política corre en otro proceso (``politica_servidor.py``, contenedor de ROS 2 con ``visuomotor_core``) y recibe lo que recibe en la Jetson: imagen 256 × 256
(cv2.INTER_AREA desde 640 × 480, como ``demo_writer.py``) y el estado de 8 D de ``build_sim_dataset.py``. Su acción se ejecuta como en el robot: posición
+ HOME3, cuaternión normalizado, binarizador del gripper con histéresis (``xarm5_real_params.yaml``), auto-stop de ``jetson_policy_params.yaml`` (umbral y
paciencia) que congela brazo y gripper, y los límites de ``xarm5_bridge`` (``simulated_bridge.py``).

Por intento: si cerró, dónde (mm y grados contra la pose de cierre del experto), cuánto se movió el brazo desde que empezó a cerrar, si paró sola, si la herramienta
sube con la garra (la prueba de ``record_demos.py``), choques o errores de la caja (C31, C35, …), tiempos e imagen final. Escribe ``intentos.csv``,
``intentos.jsonl``, ``imagenes/<id>.jpg`` y ``resumen.json``. Si el CSV ya tiene un intento, lo salta: el mismo comando sigue donde quedó.
"""
import argparse
import collections
import csv
import json
import math
import socket
import sys
import traceback
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("modo", choices=["preparar", "evaluar"])
ap.add_argument("posiciones")
ap.add_argument("out", nargs="?")
ap.add_argument("--politica", default="servidor", choices=["servidor", "experto"])
ap.add_argument("--puerto", type=int, default=5791)
ap.add_argument("--por-celda", type=int, default=10, help="preparar: intentos por herramienta, escena y altura de la mesa")
ap.add_argument("--semilla", type=int, default=20261230, help="preparar: semilla del lugar de cada herramienta")
ap.add_argument("--semilla-ambiente", type=int, default=None, help="preparar: primera semilla de ambiente (sin esto, la de evaluacion_params.yaml); otra por juego de posiciones")
ap.add_argument("--recipe", default=str(HERE / "demo_recipe.yaml"), help="preparar: los porcentajes de las demostraciones")
ap.add_argument("--solo", default="", help="evaluar: ids separados por comas, o un rango a:b de la lista")
ap.add_argument("--instancia", type=int, default=0, help="evaluar: con --de N, este simulador hace uno de cada N intentos (IP de la caja y puerto de la política propios)")
ap.add_argument("--de", type=int, default=1)
ap.add_argument("--etiqueta", default="", help="nombre de la política en el CSV")
ap.add_argument("--jetson-delays", action="store_true", help="the policy sees late and the arm keeps moving while it thinks, as on the real robot: the last check before it, not for comparing models")
ap.add_argument("--umbral-garra", type=float, default=None, help="cierra con action[7] <= este valor; sin esto, el de xarm5_real_params.yaml (sensibilidad)")
ap.add_argument("--params", default=str(HERE / "grabacion_params.yaml"))
ap.add_argument("--eval-params", default=str(HERE / "evaluacion_params.yaml"))
ap.add_argument("--politica-params", default=str(HERE / "jetson_policy_params.yaml"))
ap.add_argument("--puente", nargs="+", default=[str(HERE / "xarm5_real_params.yaml"), str(HERE / "xarm5_wrist_v2_params.yaml")])
a = ap.parse_args()
sys.path.insert(0, str(HERE))
import demo_recipe  # noqa: E402
from celda_sesion import abrir  # noqa: E402
from world_fingerprint import world_fingerprint  # noqa: E402

c = abrir(a.world, a.params, a.puente, instancia=a.instancia)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import jetson_loop as J  # noqa: E402
import yaml  # noqa: E402

E, I, B, P = c.E, c.I, c.B, c.P
EV = yaml.safe_load(open(a.eval_params))
JP = yaml.safe_load(open(a.politica_params))["policy_node"]["ros__parameters"]
G_BR = {}
for f in a.puente:
    G_BR.update(yaml.safe_load(open(f))["xarm5_bridge"]["ros__parameters"])
UMBRAL_GARRA = float(G_BR["gripper_close_threshold"] if a.umbral_garra is None else a.umbral_garra)
HOME = np.array(c.HOME, float)
Q_REF = np.asarray(I.rpy_to_quat(*HOME[3:]))
FPS = c.FPS


# ----------------------------------------------------------------------------------------------------------------- posiciones fijadas de antemano
def preparar():
    """Las posiciones de una evaluación, con la misma receta que las demostraciones salvo lo que diga ``recipe`` en evaluacion_params.yaml: los porcentajes, también exactos. Cada celda del
    diseño (herramienta x escena x altura de la mesa) recibe la misma cantidad."""
    out = Path(a.posiciones)
    assert not out.exists(), f"ya existe {out}: las posiciones de una evaluación no se reescriben"
    raw = {**yaml.safe_load(open(a.recipe)), **EV["recipe"]}
    if a.semilla_ambiente is not None:
        raw["seed"] = a.semilla_ambiente
    recipe, tools, z, trials = demo_recipe.load(raw, c.ENV.p), c.herramientas(), P["zona"], []
    n = a.por_celda * len(recipe["tool"]) * 4
    rows = demo_recipe.batch(recipe, n, {t: len(c.info_herramienta(t).get("rest_poses") or []) for t in tools})
    for d in rows:
        info, rng = c.info_herramienta(d["tool"]), np.random.default_rng([a.semilla, d["demo"]])
        only, x0 = info.get("robot_yaw_deg"), max(z["x_m"][0], info.get("x_min_m") or 0.0)
        for k in range(300):
            u = rng.uniform(size=3)
            xy = [x0 + (z["x_m"][1] - x0) * u[0], z["y_m"][0] + (z["y_m"][1] - z["y_m"][0]) * u[1]]
            yaw = z["giro_deg"] * (2 * u[2] - 1)
            if only:
                yaw = (math.degrees(math.atan2(xy[1], xy[0])) + only[0] + only[1] * (2 * u[2] - 1) + 180) % 360 - 180
            q = {"seed": d["seed"], "scene": d["scene"], "conditions": demo_recipe.conditions(d), "tool": d["tool"], "xy": [round(v, 4) for v in xy], "yaw": round(yaw, 2),
                 "raise_m": c.ENV.c["raise_m"] if d["table"] == "raised" else 0.0, "rest_pose": d["rest_pose"]}
            s = c.prever(q)
            g = E.meta(s)
            if c.sobra(q) >= P["margen_mesa_m"] and c.bridge.reachable(g) and not (s["facing"] and E.desvio(g, s["facing"]) > P["mira_desvio_max_deg"]) and not c.no_cabe(q):
                break
        else:
            raise RuntimeError(f"{d}: 300 posiciones seguidas que no sirven")
        trials.append({"id": d["demo"], "cell": f"{d['tool']}|{d['scene']}|{d['table']}", "request": q, "plan": d, "redraws": k})
    cells = collections.Counter(t["cell"] for t in trials)
    assert len(cells) == 4 * len(recipe["tool"]) and set(cells.values()) == {a.por_celda}, cells
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"format": "cell_evaluation_positions", "version": 2, "pose_seed": a.semilla, "per_cell": a.por_celda, "zone": z, "recipe": recipe, "recipe_sha256": demo_recipe.fingerprint(recipe),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": "Environment seeds from recipe.seed on; the demonstrations use 10000 to 14999 and run_experts.py 5000 + i."}
    out.write_text(json.dumps({**meta, "trials": trials}, indent=1, ensure_ascii=False))
    print(f"PREPARADAS {len(trials)} posiciones en {len(cells)} celdas, {sum(t['redraws'] for t in trials)} lugares vueltos a sortear -> {out}", flush=True)


# -------------------------------------------------------------------------------------------------------------------------------- la política
class Servidor:
    """Habla con politica_servidor.py: una línea JSON y, si lleva imagen, sus bytes; contesta una línea JSON."""

    def __init__(self, puerto):
        self.s = socket.create_connection(("127.0.0.1", puerto), timeout=120)
        self.f = self.s.makefile("rb")
        self.info = self._pedir({"tipo": "info"})

    def _pedir(self, msg, datos=b""):
        self.s.sendall((json.dumps(msg) + "\n").encode() + datos)
        r = json.loads(self.f.readline())
        assert "error" not in r, r["error"]
        return r

    def reiniciar(self, semilla, _ctx):
        self._pedir({"tipo": "reinicio", "semilla": int(semilla)})

    def accion(self, imagen, estado, _ctx):
        return np.array(self._pedir({"tipo": "paso", "estado": [float(v) for v in estado], "forma": list(imagen.shape)}, imagen.tobytes())["accion"], float)


class Experto:
    """El experto de las demostraciones como «política perfecta», con salida de 9 D como la del dataset: ve el punto de sujeción real (trampa a propósito)."""
    info = {"politica": "experto"}

    def reiniciar(self, _semilla, ctx):
        self.e, self.cmd, self.fase, self.t = E.EXPERTS[EV["experto"]](), c.brida(), "aprox", 0.0

    def accion(self, _imagen, _estado, ctx):
        if self.fase == "aprox":
            self.cmd, listo = self.e.step(self.cmd, c.meta(self.cmd[4]), c.sujecion()[0])
            if listo:
                self.fase, self.t = "antes", 0.0
        else:
            self.t += 1.0 / FPS
            if self.fase == "antes" and self.t >= P["antes_de_cerrar_s"]:
                self.fase, self.t = "cierre", 0.0
        cerrar = self.fase == "cierre"
        done = cerrar and self.t >= P["cierre_s"] + 0.3                       # build_sim_dataset.py: done cuando la apertura ya no cambia
        return np.r_[self.cmd[:3] - HOME[:3], c.quat_of(self.cmd), -0.01 if cerrar else 0.0, 1.0 if done else 0.0]


class ThroughJetson:
    """A policy with the delays of the Jetson (jetson_loop.py): late images and poses, a slow inference while the arm keeps moving, commands in bursts and the pose smoother. It is the last evaluation of a
    model before the real robot; the demonstrations and the comparisons between models go without delays (user, 2027-01-01). The expert, seen this way, is the ceiling."""

    def __init__(self, pol):
        self.pol, self.expert = pol, isinstance(pol, Experto)
        self.info = {**pol.info, "jetson_delays": {k: v for k, v in vars(J.TIMING).items() if not k.startswith("skip")}}

    def reiniciar(self, seed, ctx):
        self.pol.reiniciar(seed, ctx)
        self.ctx, self.rpy, self.last, self.command, self.closing = ctx, None, -1.0, None, None
        self.field, self.close = J.FieldPolicy(sees_speed=False), I.GripperBinarizer(UMBRAL_GARRA, float(G_BR["gripper_hysteresis"]))
        self.chunks, self.tool = J.Chunks(self.field), (c.meta(c.brida()[4]), c.sujecion()[0])
        self.loop = J.JetsonLoop(self.from_expert if self.expert else self.from_network, J.timing(camera_hz=J.TIMING.camera_hz if self.expert else None), c.sim_time(), angles=3)
        c.hook = self.between_images

    def pack(self, xyz, quat, rest):
        """Position, roll, pitch and yaw without jumps, which is what pose_smoother smooths, and the rest as it comes."""
        n = np.linalg.norm(quat)
        rpy = np.array(I.quat_to_rpy(np.asarray(quat, float) / n)) if np.isfinite(n) and n > 1e-6 else self.rpy
        self.rpy = rpy if self.rpy is None else np.unwrap([self.rpy, rpy], axis=0)[1]
        return np.r_[xyz, self.rpy, rest]

    def from_network(self, _k, image, state):
        a = self.pol.accion(imagen_256(image), state, self.ctx)
        return self.pack(a[:3], a[3:7], a[7:9])

    def from_expert(self, k, view, flange):
        x, late = self.chunks(k, view, flange), 0.0 if self.closing is None else c.sim_time() - self.closing
        return self.pack(x[:3] - HOME[:3], c.quat_of(x), [x[5], 1.0 if late >= P["cierre_s"] + 0.3 else 0.0])

    def between_images(self):
        """At every step of the physics."""
        t = c.sim_time()
        if self.expert:
            self.loop.see(t, (c.brida(), *self.tool), c.brida())
        else:
            self.loop.see(t, pose=estado_8d())
            for when, color, *_ in c.CAM.grabar:
                if when > self.last:
                    self.loop.see(when, color)
                    self.last = when
        x = self.loop.step(t)
        if x is not None:
            self.command = np.r_[x[:3], I.rpy_to_quat(*x[3:6]), x[6:]]
            c.bridge.target = (x[:3] + HOME[:3], self.command[3:7])
            if self.close.update(float(x[6])) and self.closing is None:
                self.closing, self.field.closed = t, True

    def accion(self, _image, _state, ctx):
        """What the bridge has now."""
        self.tool = c.meta(c.brida()[4]), c.sujecion()[0]
        return np.r_[estado_8d()[:7], 0.0, 0.0] if self.command is None else self.command

    def parar(self):
        """The policy has said that it is done: policy_node keeps sending its last pose, and the smoother ends up there."""
        if c.hook is not None and self.loop.log:
            x = self.loop.log[-1][1]
            c.bridge.target = (x[:3] + HOME[:3], I.rpy_to_quat(*x[3:6]))
        c.hook = None


# ------------------------------------------------------------------------------------------------------------------------------ un intento
def estado_8d():
    """El estado de build_sim_dataset.py: brida respecto de HOME3, cuaternión en el hemisferio de HOME3 y apertura medida (0 abierto, -0,01 cerrado)."""
    m = B.forward(c.S["q"][c.arm].tolist())
    q = np.asarray(I.rpy_to_quat(*m[3:]))
    q = q if q @ Q_REF >= 0 else -q
    return np.r_[np.array(m[:3]) - HOME[:3], q, c.apertura()].astype(np.float32)


def imagen_256(color):
    lado = int(P["imagen"]["lado"])
    return cv2.resize(color, (lado, lado), interpolation=cv2.INTER_AREA)


def error_cierre(f, goal):
    """Brida frente a la pose de cierre del experto: xy y z en mm, inclinación y giro en grados (giro módulo 180: la garra es simétrica). La cámara no lo es:
    ``hojas_adelante`` dice si las hojas quedaron arriba en la imagen, como en las demostraciones (regla del usuario)."""
    return {"error_xy_mm": round(1000 * float(np.linalg.norm(f[:2] - goal[:2])), 2), "error_z_mm": round(1000 * float(f[2] - goal[2]), 2),
            "error_inclinacion_deg": round(math.degrees(f[3] - goal[3]), 2), "error_giro_deg": round((math.degrees(f[4] - goal[4]) + 90) % 180 - 90, 2),
            "hojas_adelante": abs((math.degrees(f[4] - goal[4]) + 180) % 360 - 180) < 90}


def intento(item, pol, salida):
    q = item["request"]
    c.colocar_brazo(c.bridge.home)                                        # HOME3 exacto, como en el robot real
    corrida = c.pedir_ambiente(q)
    r = {"id": item["id"], "celda": item["cell"], "herramienta": q["tool"], "escenario": q["scene"], "elevacion_m": q["raise_m"],
         "semilla_ambiente": q["seed"], "corrida_mm": round(corrida, 1), **{k: v for k, v in item["plan"].items() if k not in ("demo", "tool", "scene", "table", "turn", "seed")},
         "scene_sha": c.ENV.ep.scene_sha}                                 # qué quedó puesto y dónde: tiene que ser igual en cualquier equipo
    if corrida > P["herramienta_corrida_max_mm"]:
        return {**r, "valido": False, "motivo": f"la herramienta quedó a {corrida:.0f} mm de su lugar"}
    if (tilt := c.volcada()) > P["herramienta_volcada_max_deg"]:
        return {**r, "valido": False, "motivo": f"la herramienta se volcó {tilt:.0f} grados"}
    if c.ENV.ep.misses or c.ENV.ep.conditions != q["conditions"]:
        return {**r, "valido": False, "motivo": f"el ambiente no es el de la receta: {c.ENV.ep.misses}"}
    frames = []
    c.CAM.grabar = frames
    c.armar()
    c.S["near"] = (1.0, "", "")
    binar = I.GripperBinarizer(UMBRAL_GARRA, float(G_BR["gripper_hysteresis"]))
    thr, pac = float(JP["neural_auto_stop_threshold"]), max(1, int(JP.get("neural_auto_stop_patience_steps", 1)))
    quieto = c.brida()
    for _ in range(int(EV["quieto_inicio_s"] * FPS)):                     # la cámara entrega imágenes y el puente queda armado
        c.orden(quieto, False)
    pol.reiniciar(EV["semilla_politica"] + item["id"], r)
    p0, t0, quat_ok = c.sujecion()[0], c.sim_time(), Q_REF
    racha, t_stop, t_close, cierre, done_max, n_pasos, ultima, b_cierre, mueve = 0, None, None, None, 0.0, 0, None, None, 0.0
    cerrar = False
    while c.sim_time() - t0 < EV["tiempo_max_s"] and not c.BOX.err:
        if t_stop is None:
            if a.politica == "servidor":                                       # el experto no mira la imagen
                c.esperar_imagen()
            assert frames, "la cámara no entrega imágenes"
            accion = pol.accion(imagen_256(frames[-1][1]), estado_8d(), r)
            n_pasos += 1
            nq = np.linalg.norm(accion[3:7])
            if np.isfinite(nq) and nq > 1e-6:
                quat_ok = accion[3:7] / nq                                # si la norma colapsa, la última válida (policy_node._canonical_quat)
            cerrar = binar.update(float(accion[7]))
            if cerrar and t_close is None:
                t_close = c.sim_time() - t0
                b_cierre, cierre = c.brida()[:3], error_cierre(c.brida(), c.meta(c.brida()[4]))
            done_max = max(done_max, float(accion[8]))
            racha = racha + 1 if accion[8] >= thr else 0
            if racha >= pac:
                t_stop = c.sim_time() - t0                                # auto-stop: brazo y gripper quedan como están
            ultima = (accion[:3] + HOME[:3], quat_ok)
        elif c.sim_time() - t0 - t_stop >= EV["tras_termino_s"]:
            break
        if t_stop is None:
            c.orden_pose(*ultima, cerrar)
        else:
            if c.hook is not None:
                pol.parar()
            c.cuadro()
        if b_cierre is not None:
            mueve = max(mueve, 1000 * float(np.linalg.norm(c.brida()[:3] - b_cierre)))
        if len(frames) > 4:
            del frames[:-4]
    c.hook, err = None, int(c.BOX.err)
    for _ in range(3):
        c.cuadro()
    c.esperar_imagen()                                                         # para que la imagen final sea del mismo instante en cualquier equipo
    final = frames[-1][1].copy() if frames else None
    c.CAM.grabar = None
    p, f = c.sujecion()[0], c.brida()
    r.update(valido=True, pasos_politica=n_pasos, cerro=t_close is not None, t_cierre_s=None if t_close is None else round(t_close, 2),
             paro_solo=t_stop is not None, t_termino_s=None if t_stop is None else round(t_stop, 2), done_max=round(done_max, 3), error_caja=err,
             empuje_mm=round(1000 * float(np.linalg.norm(p - p0)), 1), apertura_final=round(c.apertura(), 5), bisagra_deg=None if c.bisagra() is None else round(c.bisagra(), 1), brazo_al_cerrar_mm=None if b_cierre is None else round(mueve, 2), **{k + "_al_cerrar": v for k, v in (cierre or {}).items()},
             **{k + "_final": v for k, v in error_cierre(f, c.meta(f[4])).items()})
    subio = 0.0
    if not err:                                                            # la prueba de record_demos.py, con el gripper como lo dejó la política
        t, z0, base = P["prueba_de_agarre"], c.sujecion()[0][2], c.brida()
        steps = int(t["segundos"] * FPS)
        for k in range(steps):
            c.orden(base + np.array([0, 0, t["sube_m"] * min(1.0, 1.25 * (k + 1) / steps), 0, 0]), cerrar)
        subio = 1000 * float(c.sujecion()[0][2] - z0)
    r["subio_mm"] = round(subio, 1)
    r["sujeta"] = subio >= 1000 * P["prueba_de_agarre"]["minimo_m"]
    r.update(self_distance_mm=round(1000 * c.S["near"][0], 1), self_pair=f"{c.S['near'][1]} - {c.S['near'][2]}", made_room=c.bridge.made_room, slowed=c.bridge.slowed)      # lo más cerca que estuvo el brazo de sí mismo, y en cuántas órdenes el puente tuvo que apartarlo
    r["exito"] = bool(r["sujeta"] and r["paro_solo"] and not err)          # criterio único (plan_evaluacion_simulada_5_herramientas.md)
    r["motivo"] = "" if r["exito"] else ("error de la caja %d" % err if err else ("no cerró" if not r["cerro"] else ("no quedó sujeta" if not r["sujeta"] else "no paró sola")))
    if final is not None:
        cv2.imwrite(str(salida / "imagenes" / f"{item['id']:04d}.jpg"), final[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return r


CAMPOS = ["id", "celda", "herramienta", "escenario", "elevacion_m", "semilla_ambiente", "rest_pose", "lighting", "aruco_1", "aruco_1_cover", "aruco_2", "aruco_2_cover", "leaves_on_tool", "wind", "dust", "branch", "passerby", "scene_sha", "politica", "valido", "exito", "motivo", "cerro", "sujeta", "paro_solo", "error_caja",
          "t_cierre_s", "t_termino_s", "done_max", "subio_mm", "empuje_mm", "apertura_final", "bisagra_deg", "brazo_al_cerrar_mm", "self_distance_mm", "self_pair", "made_room", "slowed", "error_xy_mm_al_cerrar", "error_z_mm_al_cerrar", "error_inclinacion_deg_al_cerrar",
          "error_giro_deg_al_cerrar", "hojas_adelante_al_cerrar", "error_xy_mm_final", "error_z_mm_final", "error_inclinacion_deg_final", "error_giro_deg_final", "corrida_mm", "pasos_politica", "reloj_s", "simulado_s"]


def evaluar():
    data = json.loads(Path(a.posiciones).read_text())
    items = data["trials"]
    if a.solo:
        if ":" in a.solo:
            i0, i1 = map(int, a.solo.split(":"))
            items = items[i0:i1]
        else:
            want = {int(x) for x in a.solo.split(",")}
            items = [x for x in items if x["id"] in want]
    items = items[a.instancia::a.de]
    salida = Path(a.out)
    (salida / "imagenes").mkdir(parents=True, exist_ok=True)
    pol = Servidor(a.puerto + a.instancia) if a.politica == "servidor" else Experto()
    pol = ThroughJetson(pol) if a.jetson_delays else pol
    etiqueta = a.etiqueta or pol.info.get("politica", a.politica)
    csv_path = salida / "intentos.csv"
    hechos = set()
    if csv_path.exists():
        hechos = {int(row["id"]) for row in csv.DictReader(open(csv_path)) if row["id"]}
    nuevo = not csv_path.exists() and a.instancia == 0
    while a.instancia and not csv_path.exists():                              # el encabezado lo escribe la primera instancia
        time.sleep(0.5)
    meta_path = salida / "evaluacion.json"
    import hashlib
    huella = {k: hashlib.sha256(Path(f).read_bytes()).hexdigest() for k, f in (("mundo_sha256", a.world), ("posiciones_sha256", a.posiciones))}
    huella["mundo_completo_sha256"] = world_fingerprint(a.world)                      # con las herramientas y las texturas: el .usda solo las nombra
    if meta_path.exists():                                                    # solo se sigue lo que empezó con este mismo mundo y estas mismas posiciones
        antes = json.loads(meta_path.read_text())
        assert all(antes.get(k) == v for k, v in huella.items()), f"{salida}: esos intentos son de otro mundo o de otras posiciones; usa otro nombre"
    else:
        meta_path.write_text(json.dumps({**huella, "posiciones": a.posiciones, "politica": pol.info, "etiqueta": etiqueta,
                                         "parametros_evaluacion": EV, "auto_stop": {"umbral": JP["neural_auto_stop_threshold"], "paciencia": JP.get("neural_auto_stop_patience_steps")},
                                         "gripper": {"umbral": UMBRAL_GARRA, "umbral_del_puente": G_BR["gripper_close_threshold"], "histeresis": G_BR["gripper_hysteresis"]},
                                         "creado_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1, ensure_ascii=False, default=str))
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAMPOS, extrasaction="ignore")
        if nuevo:
            w.writeheader()
            fh.flush()
        for item in items:
            if item["id"] in hechos:
                continue
            wall, s0 = time.monotonic(), c.sim_time()
            r = intento(item, pol, salida)
            r.update(politica=etiqueta, reloj_s=round(time.monotonic() - wall, 1), simulado_s=round(c.sim_time() - s0, 1))
            w.writerow(r)
            fh.flush()
            with open(salida / "intentos.jsonl", "a") as j:
                j.write(json.dumps(r, ensure_ascii=False) + "\n")
            print("INTENTO", json.dumps({k: r.get(k) for k in ("id", "celda", "exito", "motivo", "t_cierre_s", "t_termino_s", "error_xy_mm_al_cerrar", "subio_mm", "reloj_s")},
                                        ensure_ascii=False), flush=True)
    rows = list(csv.DictReader(open(csv_path)))
    val = [x for x in rows if x["valido"] == "True"]
    por = {}
    for x in val:
        por.setdefault(x["herramienta"], []).append(x["exito"] == "True")
    res = {"intentos": len(rows), "validos": len(val), "exitos": sum(x["exito"] == "True" for x in val),
           "por_herramienta": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(por.items())}}
    (salida / "resumen.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("RESUMEN", json.dumps(res, ensure_ascii=False), flush=True)


try:
    preparar() if a.modo == "preparar" else evaluar()
except BaseException:
    traceback.print_exc()                                                     # app.close() termina el proceso: sin esto, el error no se ve
    sys.stderr.flush()
    raise
finally:
    c.app.close()
