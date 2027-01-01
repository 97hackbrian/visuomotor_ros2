"""La celda simulada abierta dentro de Isaac, sin ROS: lo que comparten el evaluador de políticas y, más adelante, el grabador.

    from celda_sesion import abrir
    c = abrir(mundo, params, puente)        # antes de importar nada de Isaac: crea la SimulationApp
    c.colocar_brazo(c.bridge.home); c.pedir_ambiente({...}); c.armar(); c.orden(q, cerrar); c.cuadro()
Es la misma preparación y las mismas funciones que ``record_demos.py`` (líneas de apertura, ``frame``, ``flange``, ``grasp``, ``order``,
``place_arm`` y la espera de la herramienta quieta), con la misma cadena: orden a 20 Hz -> límites de xarm5_bridge (30 Hz) -> caja de control virtual
y física (120 Hz) -> cámara de la muñeca (20 imágenes/s). ``record_demos.py`` todavía no lo usa: pasarlo exige comprobar que graba lo mismo, y grabar
no está autorizado (2026-12-30). Cuando se pueda, ``record_demos.py --comparar`` antes y después debe dar los mismos archivos.
"""
import json
import math
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent


def abrir(world, params, puente, instancia=0, app_name="isaacsim.exp.base.zero_delay.kit", kit="", prepare=None):
    """Abre el mundo y devuelve un espacio de nombres con la celda lista (simulación corriendo, brazo donde esté). ``prepare(stage)``: cambios solo para esta sesión, antes de que empiece la física."""
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "width": 640, "height": 480, "disable_viewport_updates": True,
                         "extra_args": ["--/app/omni.graph.scriptnode/enable_opt_in=false", "--/app/omni.graph.scriptnode/opt_in=true", "--/app/player/useFixedTimeStepping=true",
                                        "--/app/runLoops/main/rateLimitEnabled=false", "--/rtx/ecoMode/enabled=true", "--/rtx/post/dlss/execMode=0",
                                        "--/app/hydraEngine/waitIdle=true", "--/app/updateOrder/checkForHydraRenderComplete=1000", *kit.split()]},
                        experience=f"{os.environ['EXP_PATH']}/{app_name}" if app_name else "")
    import carb
    import numpy as np
    import omni.kit.app
    import omni.timeline
    import omni.usd
    import yaml
    from pxr import Usd

    sys.path.insert(0, str(HERE))
    import experts as E
    import virtual_control_box as B
    import xarm5_interface as I
    from simulated_bridge import Bridge, quat_of
    from simulated_bridge import flange as flange_of

    P = yaml.safe_load(open(params))
    E.V, E.W = P["limites"]["lineal_m_s"], P["limites"]["angular_rad_s"]
    for ext in ("isaacsim.core.nodes", "omni.graph.scriptnode", "isaacsim.ros2.bridge"):
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(ext, True)
    app.update()
    omni.usd.get_context().open_stage(str(world))
    while omni.usd.get_context().get_stage_loading_status()[2] > 0:
        app.update()
    stage, tl = omni.usd.get_context().get_stage(), omni.timeline.get_timeline_interface()
    FPS = float(P["imagenes_hz"])
    carb.settings.get_settings().set("/persistent/simulation/minFrameRate", int(FPS // 2))
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.SetTimeCodesPerSecond(FPS)
        box_node = next(p for p in stage.Traverse() if p.GetAttribute("inputs:ms_min_por_paso"))
        box_node.GetAttribute("inputs:ms_min_por_paso").Set(0.0)
        box_node.GetAttribute("inputs:ip").Set(f"127.0.0.{5 + instancia}")
        if prepare:
            prepare(stage)
    tl.set_time_codes_per_second(FPS)
    tl.play()
    for _ in range(30):
        app.update()
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
    from omni.graph.scriptnode.ogn.python.nodes import OgnScriptNode

    G = OgnScriptNode.__dict__
    CAM, ENV, BOX = G["_CAM"], G["_ENV"], G["_CAJA"].caja
    CAM.publicar = False
    npa = lambda x: x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    art = Articulation("/World/xarm5")
    names = list(art.dof_names)
    arm, grip = [names.index(f"joint{i}") for i in range(1, 6)], names.index("drive_joint")
    sim_time = lambda: SimulationManager._simulation_manager_interface.get_simulation_time_monotonic()
    PHYS_HZ = round(1.0 / SimulationManager.get_physics_dt())
    bridge = Bridge(puente, P["limites"], BOX)
    S = {"k": 0, "q": npa(art.get_dof_positions())[0], "t": sim_time(), "near": (1.0, "", "")}

    def before_step(*_):
        if c.hook is not None:                                                # lo que corre entre dos imágenes: los retardos de la Jetson (jetson_loop.py)
            c.hook()
        if S["k"] % round(PHYS_HZ / bridge.hz) == 0:
            bridge.tick()

    def after_step(*_):
        S["k"] += 1
        S["q"], S["t"] = npa(art.get_dof_positions())[0], sim_time()
        if bridge.on and S["k"] % 4 == 0:                                         # 30 veces por segundo, con las juntas de la física: cuánto se acerca el brazo a sí mismo
            S["near"] = min(S["near"], bridge.self_distance(S["q"][arm].tolist()))

    SimulationManager.register_callback(before_step, SimulationEvent.PHYSICS_PRE_STEP)
    SimulationManager.register_callback(after_step, SimulationEvent.PHYSICS_POST_STEP)
    c = types.SimpleNamespace(app=app, P=P, E=E, B=B, I=I, G=G, CAM=CAM, ENV=ENV, BOX=BOX, bridge=bridge, S=S, FPS=FPS, PHYS_HZ=PHYS_HZ, sim_time=sim_time,
                              quat_of=quat_of, HOME=B.forward(bridge.home), arm=arm, grip=grip, np=np, hook=None)

    def cuadro():
        app.update()

    def esperar_imagen():
        """Hasta tener la imagen de este mismo instante, sin que pase el tiempo. El render la entrega uno o dos cuadros después, según el equipo (2027-01-01: 50 ms en el escritorio y 100 en la portátil):
        sin esto, una política vería la escena atrasada respecto del brazo, y distinto en cada uno. El grabador no lo necesita: empareja la pose con la marca de tiempo de cada imagen."""
        play = "/app/player/playSimulations"
        for _ in range(8):
            if CAM.t > sim_time() - 1e-3:
                return
            t, k = ENV.t, ENV.frame
            ENV.t, ENV.frame = t - 1.0 / FPS, k - 1                            # el nodo de ambiente suma un cuadro cada vez que corre: así queda en el mismo instante
            carb.settings.get_settings().set(play, False)
            try:
                app.update()
            finally:
                carb.settings.get_settings().set(play, True)
                ENV.t, ENV.frame = t, k
        raise RuntimeError("el render no entrega la imagen de este instante")

    def brida():
        """Estado de la brida que ven los expertos: [x, y, z, inclinación, giro]."""
        return flange_of(S["q"][arm].tolist())

    def sujecion():
        """Punto de sujeción ahora: posición, hacia dónde cierran los dedos, cuaternión y eje de la parte que se toma."""
        p, o = G["_grasp_now"](ENV.ep)
        w, (x, y, z) = o.GetReal(), o.GetImaginary()
        return np.array(p), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), (x, y, z, w), np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])

    def meta(yaw):
        """Pose de cierre del experto con la herramienta donde está ahora."""
        p, close, o, axis = sujecion()
        s = ENV.ep.grasp
        return E.meta({**s, "xyz_m": p, "close_deg": math.degrees(close), "axis": axis, "facing": s["facing"] and E.mira_de(o)}, yaw)

    def orden_pose(xyz, quat, cerrar):
        """Una orden al puente (posición de la brida y cuaternión en link_base) y un cuadro: 20 por segundo, como la política."""
        bridge.target = (np.asarray(xyz, float), tuple(quat))
        bridge.grip(cerrar)
        cuadro()

    def orden(q, cerrar):
        """Igual, con el estado de los expertos [x, y, z, inclinación, giro]."""
        orden_pose(q[:3], quat_of(q), cerrar)

    def colocar_brazo(joints):
        bridge.on = False
        q = np.zeros((1, len(names)), np.float32)
        q[0, arm] = joints
        art.set_dof_positions(q)
        art.set_dof_velocities(np.zeros_like(q))
        art.set_dof_position_targets(q)
        BOX.reset(list(joints), 0.0)

    def pedir_ambiente(pedido):
        """Aplica el ambiente y la herramienta (las claves del pedido: environment_node.py), espera a que quede quieta y devuelve cuántos mm quedó de donde se pidió."""
        ENV.request = json.dumps(pedido)
        cuadro()
        last, calm = None, 0
        for _ in range(90):
            cuadro()
            p = sujecion()[0]
            calm = calm + 1 if last is not None and np.linalg.norm(p - last) < 1e-4 else 0
            last = p
            if ENV.frame >= 24 and calm >= 5:
                break
        if ENV.refused or ENV.ep.seed != pedido.get("seed", 0):
            raise ValueError(f"el nodo de ambiente no aplicó el pedido: {ENV.refused}")
        if CAM.brillo is not None and not 0.8 < CAM.brillo < 1.25:
            raise RuntimeError(f"la exposición automática no actúa: la imagen quedó a {CAM.brillo:.2f} veces el brillo pedido, con {CAM.expo:.4g} s (camera_node.py, _exponer)")
        return 1000 * float(np.linalg.norm(sujecion()[0] - ENV.ep.grasp["xyz_m"]))

    def episodio(pedido):
        return G["_episode"](**pedido)

    def prever(pedido):
        """Dónde quedará el punto de sujeción con ese pedido, sin mover nada."""
        return episodio(pedido).grasp

    def sobra(pedido):
        """Metros entre la herramienta y el borde de la mesa con ese pedido (negativo: cuelga)."""
        return G["_table_margin"](episodio(pedido))

    def no_cabe(pedido):
        """Lo que ese pedido quiere sobre los ArUco o la herramienta y no entra con la herramienta en ese lugar. Lista vacía: entra todo."""
        e = episodio(pedido)
        G["_plan_covers"](e)
        return e.misses

    def herramientas():
        return [p.split("/")[-1] for p in ENV.c["tools"]]

    def info_herramienta(nombre):
        return next(v for k, v in ENV.c["tools"].items() if k.split("/")[-1] == nombre)

    def other_tools():
        """Las demás herramientas de la mesa: nombre, dónde está ahora su punto de sujeción, a cuántos mm de donde se pidió y cuántos grados se volcó."""
        L = [(o, np.array(G["_grasp_now"](o)[0])) for o in ENV.ep.others]
        return [(o.tool.split("/")[-1], p, 1000 * float(np.linalg.norm(p - o.grasp["xyz_m"])), G["_tipped_deg"](o)) for o, p in L]

    def apertura():
        """Apertura medida del gripper en la escala de la política: 0 abierto, -0,01 cerrado (demo_writer.py)."""
        return -0.01 * float(S["q"][grip]) / bridge.closed

    c.__dict__.update(cuadro=cuadro, esperar_imagen=esperar_imagen, brida=brida, sujecion=sujecion, orden=orden, orden_pose=orden_pose, colocar_brazo=colocar_brazo, pedir_ambiente=pedir_ambiente,
                      prever=prever, herramientas=herramientas, info_herramienta=info_herramienta, apertura=apertura, armar=bridge.arm, meta=meta, sobra=sobra, no_cabe=no_cabe, other_tools=other_tools, volcada=lambda: G["_tipped_deg"](ENV.ep), bisagra=lambda: G["_hinge_deg"](ENV.ep),
                      estado_ambiente=lambda: G["_state"](ENV.ep, True))
    return c


def halton(i, b):
    f, r = 1.0, 0.0
    while i:
        f /= b
        r += f * (i % b)
        i //= b
    return r
