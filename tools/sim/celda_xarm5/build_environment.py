"""Objetos y nodo del ambiente variable de la celda (lo usa build_cell.py). Todo queda oculto hasta que el nodo lo pide."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom, UsdLux, UsdShade, Vt

import build_cell as B
from build_graph import T, make_graph, node

A = "/World/Ambiente"
MAX_LOOSE = 14


def leaf_points(n=9, bend=0.10, width=0.36):
    t = np.linspace(0, 1, n)
    w = width * np.sin(np.pi * t ** 0.85) ** 0.9
    z = bend * np.sin(np.pi * t)
    return np.r_[np.c_[t - 0.5, w, z], np.c_[t[::-1] - 0.5, -w[::-1], z[::-1]]]


def leaf(stage, path, mat, **kw):
    p = leaf_points(**kw)
    m = B.add_mesh(stage, path, p, [len(p)], list(range(len(p))), mat)
    m.CreateDoubleSidedAttr(True)
    return m


def instancer(stage, path, protos, n):
    pi = UsdGeom.PointInstancer.Define(stage, path)
    paths = []
    for i, (mat, kw) in enumerate(protos):
        paths.append(leaf(stage, f"{path}/tipo_{i}", mat, **kw).GetPath())
    pi.CreatePrototypesRel().SetTargets(paths)
    pi.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(np.zeros((n, 3), np.float32)))
    pi.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.zeros(n, np.int32)))
    pi.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.full((n, 3), 1e-4, np.float32)))
    pi.CreateOrientationsAttr(Vt.QuathArray.FromNumpy(np.tile(np.array([0, 0, 0, 1], np.float16), (n, 1))))
    pi.CreateVisibilityAttr("invisible")


def add_environment(stage, isaac, params, c, tools, markers, top, robot_camera, amb):
    """Crea los objetos y el nodo. ``tools``: ruta de cada herramienta y sus datos (add_tool). ``markers``: centros (x, y) de los ArUco."""
    cell = Path(isaac) / "celda_xarm5"
    skies = json.loads((cell / "cielos" / "cielos.json").read_text())
    for k, s in skies.items():
        s["archivo"] = f"./celda_xarm5/cielos/{k}.hdr"
    UsdGeom.Xform.Define(stage, A)
    dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Luces/ambiente"))
    dome.CreateTextureFileAttr("")
    dome.AddRotateZOp().Set(0.0)
    sun = UsdLux.DistantLight.Define(stage, A + "/sol")
    sun.CreateIntensityAttr(1000.0)
    sun.CreateAngleAttr(0.6)
    sun.CreateColorAttr(Gf.Vec3f(1))
    sun.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1, 0, 0, 0))
    sun.GetPrim().CreateAttribute("visibleInPrimaryRay", T.Bool).Set(False)     # el sol que se ve es el de la foto del cielo
    sun.CreateVisibilityAttr("invisible")
    g1, g2 = B.matte(stage, "/World/Materiales/hoja_1", (0.09, 0.20, 0.035), 0.6, 0.3), B.matte(stage, "/World/Materiales/hoja_2", (0.17, 0.27, 0.06), 0.6, 0.3)
    s1, s2 = B.matte(stage, "/World/Materiales/hoja_seca_1", (0.33, 0.19, 0.06), 0.8), B.matte(stage, "/World/Materiales/hoja_seca_2", (0.42, 0.31, 0.10), 0.8)
    covers = {"papel": [0.66, 0.63, 0.55], "trapo": [0.16, 0.20, 0.27]}
    paper, rag = B.matte(stage, "/World/Materiales/papel", covers["papel"], 0.9), B.matte(stage, "/World/Materiales/trapo", covers["trapo"], 0.95)
    instancer(stage, A + "/follaje", [(g1, {}), (g2, {"width": 0.28})], int(amb["follaje"]["hojas"]))
    for q in stage.GetPrimAtPath(A + "/follaje").GetChildren():       # el árbol queda fuera de cuadro: da sombra, pero ninguna cámara lo ve
        UsdGeom.PrimvarsAPI(q).CreatePrimvar("hideForCamera", T.Bool).Set(True)
    instancer(stage, A + "/sueltas", [(s1, {}), (s2, {"width": 0.30, "bend": 0.18}), (g1, {}), (g2, {"width": 0.26})], MAX_LOOSE)
    r = UsdGeom.Xform.Define(stage, A + "/ramita")
    r.AddTranslateOp().Set(Gf.Vec3d(0.45, 0.16, 0.9))
    r.AddRotateZOp().Set(0.0)
    r.CreateVisibilityAttr("invisible")
    rng = np.random.default_rng(4)
    for i in range(6):
        h = leaf(stage, f"{A}/ramita/h{i}", [g1, g2][i % 2])
        h.AddTranslateOp().Set(Gf.Vec3d(0.028 * i - 0.07, 0.018 * (-1) ** i, 0.004 * i))
        h.AddRotateXYZOp().Set(Gf.Vec3f(float(rng.uniform(-25, 25)), float(rng.uniform(-25, 25)), 60.0 * (-1) ** i))
        h.AddScaleOp().Set(Gf.Vec3f(float(rng.uniform(0.045, 0.065))))
    v = leaf(stage, A + "/volando", s2)
    v.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1))
    v.AddRotateXYZOp().Set(Gf.Vec3f(0))
    v.AddScaleOp().Set(Gf.Vec3f(0.06))
    v.CreateVisibilityAttr("invisible")
    p = UsdGeom.Xform.Define(stage, A + "/persona")
    p.AddTranslateOp().Set(Gf.Vec3d(3, 3, 0))
    p.CreateVisibilityAttr("invisible")
    cloth = B.matte(stage, "/World/Materiales/ropa", (0.10, 0.12, 0.18), 0.9)
    for name, kind, z, size in (("cuerpo", UsdGeom.Capsule, 0.95, (0.21, 1.05)), ("cabeza", UsdGeom.Sphere, 1.62, (0.115,))):
        g = kind.Define(stage, f"{A}/persona/{name}")
        g.CreateRadiusAttr(size[0])
        if len(size) > 1:
            g.CreateHeightAttr(size[1])
        g.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
        B.bind(g, cloth)
    for i in range(len(markers)):
        k = UsdGeom.Xform.Define(stage, f"{A}/tapa_{i}")
        k.AddTranslateOp().Set(Gf.Vec3d(*markers[i], top))
        k.AddRotateZOp().Set(0.0)
        n = 14                                                        # papel y trapo con una ondulación leve
        gx, gy = np.meshgrid(np.linspace(-0.5, 0.5, n), np.linspace(-0.5, 0.5, n))
        idx = np.array([[a, a + 1, a + n + 1, a + n] for a in range(n * (n - 1)) if (a + 1) % n])
        for name, mat, size, amp in (("papel", paper, 0.098, 0.0012), ("trapo", rag, 0.115, 0.0040)):
            z = 0.0025 + amp * (1 + np.sin(9 * gx + 3 * gy + i) * np.cos(7 * gy - i))
            edge = 1 + (0.05 if name == "trapo" else 0.0) * np.sin(14 * np.arctan2(gy, gx))
            m = B.add_mesh(stage, f"{A}/tapa_{i}/{name}", np.c_[(gx * size * edge).ravel(), (gy * size * edge).ravel(), z.ravel()], [4] * len(idx), idx.ravel(), mat)
            m.CreateDoubleSidedAttr(True)
            m.CreateVisibilityAttr("invisible")
        h = UsdGeom.Xform.Define(stage, f"{A}/tapa_{i}/hojas")
        h.CreateVisibilityAttr("invisible")
        for j in range(7):
            a = 2 * math.pi * j / 6
            q = leaf(stage, f"{A}/tapa_{i}/hojas/h{j}", [s1, s2, g1][j % 3], width=0.42)
            q.AddTranslateOp().Set(Gf.Vec3d(0 if j == 6 else 0.026 * math.cos(a), 0 if j == 6 else 0.026 * math.sin(a), 0.003 + 0.0012 * j))
            q.AddRotateZOp().Set(math.degrees(a) + 70)
            q.AddScaleOp().Set(Gf.Vec3f(0.068))
    for path in ("/World/Mesa", "/World/Marcadores"):                 # la mesa se corre entera, con sus ArUco
        x = UsdGeom.Xform.Define(stage, path)
        x.AddTranslateOp().Set(Gf.Vec3d(0))
        x.AddRotateZOp().Set(0.0)
    UsdShade.Shader(stage.GetPrimAtPath("/World/Materiales/mantel/Shader")).CreateInput("diffuse_texture", T.Asset).Set("")
    photos = sorted((cell / "texturas").glob("mantel_real_*.png"), key=lambda f: int(f.stem.split("_")[-1]))
    assert photos, "faltan las fotos del mantel: extract_real_cloth.py"
    m = c["mesa"]
    n_tex = int(amb["mantel"]["texturas"])
    normals = [f"./celda_xarm5/texturas/mantel_normal{'' if i == 0 else '_' + str(i)}.png" for i in range(n_tex)]
    info = {"cielos": skies, "tubos": len(c["luz"]["tubos_xy_m"]), "domo_lab": c["luz"]["ambiente_intensidad"], "techo_lab": c["luz"]["techo_intensidad"],
            "temp_lab": c["luz"]["temperatura_k"], "mesa_z": top, "base_z": -float(c["suelo"]["z_m"]), "elevacion_max_m": c["mesa"]["elevacion_opcional_m"] + 0.02, "aruco_xy": [list(map(float, m)) for m in markers], "n_sueltas": MAX_LOOSE,
            "mantel_normales": normals, "mantel_fotos": [f"./celda_xarm5/texturas/{f.name}" for f in photos],
            "mesa_lados": [m["largo_x_m"], m["ancho_y_m"], m["giro_deg"]],
            "mesa_centro": [m["borde_cercano_x_m"] + m["largo_x_m"] / 2, m["centro_y_m"]], "mantel_relieve": c["mesa"]["relieve_mantel"], "tapas_rgb": covers, "mantel_color": c["mesa"]["color_rgb_lineal"], "camara": robot_camera, "herramientas": tools}
    g = make_graph(stage, "/World/Control/ambiente", "pipelineStageSimulation")
    node(stage, g, "imagen", "omni.graph.action.OnPlaybackTick", 2, execs=["tick"], outs=[("deltaSeconds", T.Double)], pos=(0, 0))
    node(stage, g, "ambiente", "omni.graph.scriptnode.ScriptNode", 2,
         values=[("script", T.String, (B.HERE / "environment_node.py").read_text()), ("usePath", T.Bool, False), ("parametros", T.String, json.dumps(amb)),
                 ("celda", T.String, json.dumps(info)), ("cuadros_listo", T.Int, 24)],
         wires=[("execIn", "exec", "imagen.tick"), ("dt", T.Double, "imagen.deltaSeconds")], execs=["execOut"], pos=(320, 0))
