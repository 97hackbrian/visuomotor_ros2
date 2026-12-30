"""Node Graph de la celda (OmniGraph escrito con la biblioteca de USD). Lo usa build_cell.py.

``/World/Control/robot``   en cada paso de física: caja de control del xArm5 (Script Node) y después el reloj ``/clock``.
``/World/Control/camara``  en cada imagen: color, info y profundidad con los tópicos de realsense2_camera.
``/World/Control/ambiente``  cielo, luz, viento, oclusiones y mesa por demostración (build_environment.py).
"""
from __future__ import annotations

import json
from pathlib import Path

from pxr import Gf, Sdf, Usd

HERE = Path(__file__).resolve().parent
T = Sdf.ValueTypeNames
EXEC = {"isExecution": True}


def _attr(prim, name, typ, value=None, custom_data=None):
    a = prim.CreateAttribute(name, typ, custom=True)
    if value is not None:
        a.Set(value)
    if custom_data:
        a.SetCustomData(custom_data)
    return a


def make_graph(stage, path, pipeline):
    g = stage.DefinePrim(path, "OmniGraph")
    for name, typ, value in (("evaluationMode", T.Token, "Automatic"), ("evaluator:type", T.Token, "execution"),
                             ("fabricCacheBacking", T.Token, "Shared"), ("fileFormatVersion", T.Int2, Gf.Vec2i(1, 9)),
                             ("pipelineStage", T.Token, pipeline)):
        g.CreateAttribute(name, typ, custom=False).Set(value)
    return path


def node(stage, graph, name, kind, version, values=(), wires=(), execs=(), outs=(), targets=(), pos=(0, 0)):
    """``values``: (atributo, tipo, valor). ``wires``: (entrada, tipo, 'nodo.salida'). ``execs``: salidas de ejecución.
    ``outs``: (salida, tipo). ``targets``: (relación, ruta)."""
    n = stage.DefinePrim(f"{graph}/{name}", "OmniGraphNode")
    n.AddAppliedSchema("NodeGraphNodeAPI")
    n.CreateAttribute("node:type", T.Token, custom=False).Set(kind)
    n.CreateAttribute("node:typeVersion", T.Int, custom=False).Set(version)
    n.CreateAttribute("ui:nodegraph:node:pos", T.Float2, custom=False, variability=Sdf.VariabilityUniform).Set(Gf.Vec2f(*pos))
    for attr, typ, value in values:
        _attr(n, f"inputs:{attr}", typ, value)
    for attr in execs:
        _attr(n, f"outputs:{attr}", T.UInt, custom_data=EXEC)
    for attr, typ in outs:
        _attr(n, f"outputs:{attr}", typ)
    for attr, typ, src in wires:
        is_exec = typ == "exec"
        a = _attr(n, f"inputs:{attr}", T.UInt if is_exec else typ, custom_data=EXEC if is_exec else None)
        other, out = src.split(".")
        a.AddConnection(f"{graph}/{other}.outputs:{out}")
    for rel, path in targets:
        r = n.CreateRelationship(f"inputs:{rel}", custom=True)
        r.SetCustomData({"omni": {"graph": {"relType": "target"}}})
        r.SetTargets([Sdf.Path(path)])
    return n


def add_control(stage, robot_path, ctl):
    g = make_graph(stage, "/World/Control/robot", "pipelineStageOnDemand")
    node(stage, g, "paso_de_fisica", "isaacsim.core.nodes.OnPhysicsStep", 1, execs=["step"], outs=[("deltaSimulationTime", T.Double)], pos=(0, 0))
    node(stage, g, "caja_de_control", "omni.graph.scriptnode.ScriptNode", 2,
         values=[("script", T.String, (HERE / "control_box_node.py").read_text()), ("usePath", T.Bool, False),
                 ("codigo_caja", T.String, (HERE / "virtual_control_box.py").read_text()),
                 ("robot", T.String, robot_path), ("ip", T.String, ctl["robot_ip_simulado"]), ("puerto", T.Int, int(ctl["puerto"])),
                 ("ms_min_por_paso", T.Double, float(ctl["ms_min_por_paso"]))],
         wires=[("execIn", "exec", "paso_de_fisica.step"), ("dt", T.Double, "paso_de_fisica.deltaSimulationTime")], execs=["execOut"], pos=(320, 0))
    node(stage, g, "tiempo", "isaacsim.core.nodes.IsaacReadSimulationTime", 1, values=[("resetOnStop", T.Bool, False)],
         outs=[("simulationTime", T.Double)], pos=(320, 260))
    node(stage, g, "contexto", "isaacsim.ros2.bridge.ROS2Context", 2, values=[("useDomainIDEnvVar", T.Bool, True)], outs=[("context", T.UInt64)], pos=(320, 420))
    node(stage, g, "reloj", "isaacsim.ros2.bridge.ROS2PublishClock", 1, values=[("topicName", T.String, "/clock")],
         wires=[("execIn", "exec", "caja_de_control.execOut"), ("timeStamp", T.Double, "tiempo.simulationTime"), ("context", T.UInt64, "contexto.context")], pos=(700, 120))


def add_camera_topics(stage, camera_path, cam, amb):
    g = make_graph(stage, "/World/Control/camara", "pipelineStageSimulation")
    w, h = cam["tamano"]
    node(stage, g, "imagen", "omni.graph.action.OnPlaybackTick", 2, execs=["tick"], pos=(0, 0))
    node(stage, g, "una_vez", "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame", 1, wires=[("execIn", "exec", "imagen.tick")], execs=["step"], pos=(240, 0))
    node(stage, g, "render", "isaacsim.core.nodes.IsaacCreateRenderProduct", 3, values=[("width", T.UInt, w), ("height", T.UInt, h), ("enabled", T.Bool, True)],
         wires=[("execIn", "exec", "una_vez.step")], execs=["execOut"], outs=[("renderProductPath", T.Token)], targets=[("cameraPrim", camera_path)], pos=(480, 0))
    node(stage, g, "contexto", "isaacsim.ros2.bridge.ROS2Context", 2, values=[("useDomainIDEnvVar", T.Bool, True)], outs=[("context", T.UInt64)], pos=(480, 280))
    base = [("execIn", "exec", "render.execOut"), ("renderProductPath", T.Token, "render.renderProductPath"), ("context", T.UInt64, "contexto.context")]
    common = [("frameId", T.String, cam["marco"]), ("resetSimulationTimeOnStop", T.Bool, False), ("useSystemTime", T.Bool, False)]
    for i, (name, kind, version, extra) in enumerate((
            ("color_info", "ROS2CameraInfoHelper", 1, [("topicName", T.String, cam["topico_color_info"])]),
            ("profundidad_info", "ROS2CameraInfoHelper", 1, [("topicName", T.String, cam["topico_profundidad_info"])]))):
        node(stage, g, name, f"isaacsim.ros2.bridge.{kind}", version, values=common + extra, wires=base, pos=(820, 180 * i - 120))
    a = amb["camara"]
    real = {**amb["camara_real"], "coef": json.loads((HERE / "camara_real.json").read_text())["ganancia_coef_rgb"]}
    node(stage, g, "camara_d435i", "omni.graph.scriptnode.ScriptNode", 2,             # color y profundidad como la cámara real
         values=[("script", T.String, (HERE / "camera_node.py").read_text()), ("usePath", T.Bool, False), ("camara", T.String, camera_path),
                 ("topico_color", T.String, cam["topico_color"]), ("topico_profundidad", T.String, cam["topico_profundidad"]),
                 ("marco", T.String, cam["marco"]), ("rango_m", T.Double2, Gf.Vec2d(*cam["profundidad_rango_m"])),
                 ("color_polvo", T.Double3, Gf.Vec3d(*amb["polvo"]["color_lineal"])), ("exposicion_base", T.Double, float(a["exposicion_base"])),
                 ("objetivo_base", T.Double, float(a["objetivo_base"])), ("tau_exposicion_s", T.Double, float(a["tau_exposicion_s"])),
                 ("tau_blancos_s", T.Double, float(a["tau_blancos_s"])), ("real", T.String, json.dumps(real))],
         wires=[("execIn", "exec", "imagen.tick"), ("render", T.Token, "render.renderProductPath")], execs=["execOut"], pos=(820, 300))


def find_camera(stage, robot_path):
    return next(str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(robot_path)) if p.GetName() == "camera_color")
