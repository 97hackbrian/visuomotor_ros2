"""Objects and node of the cell's changing environment (used by build_cell.py). Everything stays hidden until the node asks for it."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom, UsdLux, UsdShade, Vt

import build_cell as B
import demo_recipe
import leaves as H
from build_graph import T, make_graph, node

A = "/World/Environment"
LOOSE = [{}, {"width": 0.30, "bend": 0.18}, {}, {"width": 0.26}]        # the shapes of the loose leaves; the node makes them again to lay them down


def leaf_points(n=9, bend=0.10, width=0.36):
    t = np.linspace(0, 1, n)
    w = width * np.sin(np.pi * t ** 0.85) ** 0.9
    z = bend * np.sin(np.pi * t)
    return np.r_[np.c_[t - 0.5, w, z], np.c_[t[::-1] - 0.5, -w[::-1], z[::-1]]]


BRANCH = [[round(0.028 * i - 0.07, 3), 0.018 * (-1) ** i, 0.004 * i] for i in range(6)]      # the centre of each leaf of the branch


def leaf(stage, path, mat, flat=True, **kw):
    """``flat``: a single polygon, for those that only throw a shadow or fly past. The ones seen at rest have their midrib (leaves.py)."""
    p = leaf_points(**kw) if flat else H.leaf_shape(**kw)
    p, f = (p, [np.arange(len(p))]) if flat else p
    m = B.add_mesh(stage, path, p, [len(q) for q in f], np.concatenate(f), mat)
    m.CreateDoubleSidedAttr(True)
    return m


def pile(stage, path, mats, leaves=((0.030, 7), (0.013, 4), (0.0, 1))):
    """The pile of leaves over an ArUco, in rings (radius, how many): each one rests on the ones before. Together they hide the whole marker. -> its height map, so that neither the tool nor the
    loose leaves go through it."""
    m, r, P, size = H.HeightMap((-0.14, 0.14), (-0.14, 0.14)), np.random.default_rng(11), [], 0.070
    for ring, (radius, count) in enumerate(leaves):
        for k in range(count):
            a = 2 * math.pi * (k + 0.5 * ring) / count
            spot = radius * np.array([math.cos(a), math.sin(a)])
            for _ in range(60):
                o = H.drop(m, H.leaf_shape(width=0.42)[0] * size, spot, a + math.radians(70) + r.normal(0, 0.3), r.random() < 0.3)
                if o is not None and o[3] < 25:
                    break
                spot = spot + r.normal(0, 0.004, 2)
            else:
                continue
            q = leaf(stage, f"{path}/h{len(P)}", mats[len(P) % len(mats)], flat=False, width=0.42)
            i, j, l, w = H.quaternion(o[1])
            q.AddTranslateOp().Set(Gf.Vec3d(*map(float, o[0])))
            q.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(w), float(i), float(j), float(l)))
            q.AddScaleOp().Set(Gf.Vec3f(size))
            m.paint(o[2])
            P.append(o[2])
    F = H.leaf_shape()[1]
    F = np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]]
    return H.save_roof(np.concatenate(P), np.concatenate([F + i * len(P[0]) for i in range(len(P))]), 0.001)              # fine: it tells how much of the marker it hides


def instancer(stage, path, protos, n, flat=True):
    pi = UsdGeom.PointInstancer.Define(stage, path)
    paths = []
    for i, (mat, kw) in enumerate(protos):
        paths.append(leaf(stage, f"{path}/kind_{i}", mat, flat, **kw).GetPath())
    pi.CreatePrototypesRel().SetTargets(paths)
    pi.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(np.zeros((n, 3), np.float32)))
    pi.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.zeros(n, np.int32)))
    pi.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.full((n, 3), 1e-4, np.float32)))
    pi.CreateOrientationsAttr(Vt.QuathArray.FromNumpy(np.tile(np.array([0, 0, 0, 1], np.float16), (n, 1))))
    pi.CreateVisibilityAttr("invisible")


def node_script():
    """The text of the environment node with leaves.py inside: the world does not depend on the files in git."""
    text, mark = (B.HERE / "environment_node.py").read_text(), "# <<leaves.py>>\n"
    assert text.count(mark) == 1
    return text.replace(mark, (B.HERE / "leaves.py").read_text())


def add_environment(stage, isaac, params, c, tools, markers, top, robot_camera, env):
    """Creates the objects and the node. ``tools``: path of each tool and its data (add_tool). ``markers``: the four corners (x, y) of each ArUco."""
    cell = Path(isaac) / "celda_xarm5"
    skies = json.loads((cell / "cielos" / "cielos.json").read_text())
    skies = {k: {"file": f"./celda_xarm5/cielos/{k}.hdr", "sun": s["sol"], "elevation_deg": s["altura_deg"], "azimuth_deg": s["azimut_deg"], "sun_color": s["color_sol"],
                 "sun_sky_ratio": s["relacion_sol"], "horizontal_light": s["luz_horizontal"]} for k, s in skies.items()}      # written by prepare_sky.py
    UsdGeom.Xform.Define(stage, A)
    dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Luces/ambiente"))
    dome.CreateTextureFileAttr("")
    dome.AddRotateZOp().Set(0.0)
    sun = UsdLux.DistantLight.Define(stage, A + "/sun")
    sun.CreateIntensityAttr(1000.0)
    sun.CreateAngleAttr(0.6)
    sun.CreateColorAttr(Gf.Vec3f(1))
    sun.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1, 0, 0, 0))
    sun.GetPrim().CreateAttribute("visibleInPrimaryRay", T.Bool).Set(False)     # the sun that is seen is the one in the photo of the sky
    sun.CreateVisibilityAttr("invisible")
    g1, g2 = B.matte(stage, "/World/Materiales/hoja_1", (0.09, 0.20, 0.035), 0.6, 0.3), B.matte(stage, "/World/Materiales/hoja_2", (0.17, 0.27, 0.06), 0.6, 0.3)
    s1, s2 = B.matte(stage, "/World/Materiales/hoja_seca_1", (0.33, 0.19, 0.06), 0.8), B.matte(stage, "/World/Materiales/hoja_seca_2", (0.42, 0.31, 0.10), 0.8)
    covers = {k: B.matte(stage, f"/World/Materiales/cover_{k}", env["outdoor"]["covers_rgb"][k], rough) for k, rough in (("paper", 0.9), ("cloth", 0.95))}
    instancer(stage, A + "/foliage", [(g1, {}), (g2, {"width": 0.28})], int(env["foliage"]["leaves"]))
    for q in stage.GetPrimAtPath(A + "/foliage").GetChildren():       # the tree is out of frame: it throws its shadow, but no camera sees it
        UsdGeom.PrimvarsAPI(q).CreatePrimvar("hideForCamera", T.Bool).Set(True)
    loose = int(env["leaves"]["several"][1] + env["leaves"]["on_table"][1])
    instancer(stage, A + "/loose", list(zip((s1, s2, g1, g2), LOOSE)), loose, flat=False)
    r = UsdGeom.Xform.Define(stage, A + "/branch")
    r.AddTranslateOp().Set(Gf.Vec3d(0.45, 0.16, 0.9))
    r.AddRotateZOp().Set(0.0)
    r.CreateVisibilityAttr("invisible")
    rng = np.random.default_rng(4)
    for i, at in enumerate(BRANCH):
        h = leaf(stage, f"{A}/branch/h{i}", [g1, g2][i % 2])
        h.AddTranslateOp().Set(Gf.Vec3d(*at))
        h.AddRotateXYZOp().Set(Gf.Vec3f(float(rng.uniform(-25, 25)), float(rng.uniform(-25, 25)), 60.0 * (-1) ** i))
        h.AddScaleOp().Set(Gf.Vec3f(float(rng.uniform(0.045, 0.065))))
    v = leaf(stage, A + "/flying", s2)
    v.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1))
    v.AddRotateXYZOp().Set(Gf.Vec3f(0))
    v.AddScaleOp().Set(Gf.Vec3f(0.06))
    v.CreateVisibilityAttr("invisible")
    p = UsdGeom.Xform.Define(stage, A + "/passerby")
    p.AddTranslateOp().Set(Gf.Vec3d(3, 3, 0))
    p.CreateVisibilityAttr("invisible")
    cloth = B.matte(stage, "/World/Materiales/ropa", (0.10, 0.12, 0.18), 0.9)
    for name, kind, z, size in (("body", UsdGeom.Capsule, 0.95, (0.21, 1.05)), ("head", UsdGeom.Sphere, 1.62, (0.115,))):
        g = kind.Define(stage, f"{A}/passerby/{name}")
        g.CreateRadiusAttr(size[0])
        if len(size) > 1:
            g.CreateHeightAttr(size[1])
        g.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
        UsdGeom.PrimvarsAPI(g).CreatePrimvar("hideForCamera", T.Bool).Set(True)                     # only the shadow is seen
        B.bind(g, cloth)
    for i in range(len(markers)):
        k = UsdGeom.Xform.Define(stage, f"{A}/cover_{i}")
        k.AddTranslateOp().Set(Gf.Vec3d(*map(float, np.mean(markers[i], 0)), top))
        k.AddRotateZOp().Set(0.0)
        n = 48                                                        # paper and cloth, slightly wavy
        idx = np.array([[a, a + 1, a + n + 1, a + n] for a in range(n * (n - 1)) if (a + 1) % n])
        for name, mat in covers.items():
            p = H.cover_shape(name, i, n)
            m = B.add_mesh(stage, f"{A}/cover_{i}/{name}", p, [4] * len(idx), idx.ravel(), mat)
            g = p.reshape(n, n, 3)
            nrm = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0)).reshape(-1, 3)                    # no facets
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((nrm / np.linalg.norm(nrm, axis=1, keepdims=True)).astype(np.float32)))
            m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            m.CreateDoubleSidedAttr(True)
            m.CreateVisibilityAttr("invisible")
        UsdGeom.Xform.Define(stage, f"{A}/cover_{i}/leaves").CreateVisibilityAttr("invisible")
        leaf_pile = pile(stage, f"{A}/cover_{i}/leaves", [s1, s2, g1])
    for path in ("/World/Mesa", "/World/Marcadores"):                 # the whole table shifts, with its ArUco
        x = UsdGeom.Xform.Define(stage, path)
        x.AddTranslateOp().Set(Gf.Vec3d(0))
        x.AddRotateZOp().Set(0.0)
    UsdShade.Shader(stage.GetPrimAtPath("/World/Materiales/mantel/Shader")).CreateInput("diffuse_texture", T.Asset).Set("")
    photos = sorted((cell / "texturas").glob("mantel_real_*.png"), key=lambda f: int(f.stem.split("_")[-1]))
    assert photos, "the photos of the tablecloth are missing: extract_real_cloth.py"
    m = c["mesa"]
    normals = [f"./celda_xarm5/texturas/mantel_normal{'' if i == 0 else '_' + str(i)}.png" for i in range(int(env["tablecloth"]["textures"]))]
    info = {"skies": skies, "tubes": len(c["luz"]["tubos_xy_m"]), "dome_lab": c["luz"]["ambiente_intensidad"], "ceiling_lab": c["luz"]["techo_intensidad"], "temperature_lab": c["luz"]["temperatura_k"],
            "table_z": top, "base_z": -float(c["suelo"]["z_m"]), "raise_m": m["elevacion_opcional_m"], "raise_max_m": m["elevacion_opcional_m"] + 0.02, "table_sides": [m["largo_x_m"], m["ancho_y_m"], m["giro_deg"]],
            "table_center": [m["borde_cercano_x_m"] + m["largo_x_m"] / 2, m["centro_y_m"]], "aruco_corners": [np.asarray(q, float).tolist() for q in markers], "aruco_border_m": m["margen_papel_aruco_m"],
            "loose_leaves": loose, "branch_leaves": BRANCH, "leaf_shapes": LOOSE, "leaf_pile": leaf_pile, "cloth_normals": normals, "cloth_photos": [f"./celda_xarm5/texturas/{f.name}" for f in photos],
            "passerby_height_m": 1.62 + 0.115, "cloth_relief": m["relieve_mantel"], "cloth_color": m["color_rgb_lineal"], "camera": robot_camera, "tools": tools}
    g = make_graph(stage, "/World/Control/environment", "pipelineStageSimulation")
    node(stage, g, "frame", "omni.graph.action.OnPlaybackTick", 2, execs=["tick"], outs=[("deltaSeconds", T.Double)], pos=(0, 0))
    node(stage, g, "environment", "omni.graph.scriptnode.ScriptNode", 2,
         values=[("script", T.String, node_script()), ("usePath", T.Bool, False), ("params", T.String, json.dumps({**env, "recipe": demo_recipe.load(environment=env)})),
                 ("cell", T.String, json.dumps(info)), ("ready_frames", T.Int, 24)],
         wires=[("execIn", "exec", "frame.tick"), ("dt", T.Double, "frame.deltaSeconds")], execs=["execOut"], pos=(320, 0))
