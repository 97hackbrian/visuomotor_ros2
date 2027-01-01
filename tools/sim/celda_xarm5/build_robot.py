#!/usr/bin/env python3
"""Arma el robot de la celda: xArm5 XF1305 con gripper G1 (URDF oficial ya importado) y, en la muñeca, el acople y la D435i del
CAD del usuario. Escribe ``celda_xarm5/robot/xarm5_gripper.usd``; no toca lo importado ni el CAD.

Solo usa la biblioteca de USD (tarda un segundo). En el contenedor de Isaac:
    bash usd_python.sh build_robot.py --isaac-dir /workspace/isaac_worlds

Todo sale de ``cell_params.yaml`` (secciones ``muneca`` y ``robot``): pose e inclinación de la cámara, intrínsecos, masas, fuerza del
gripper y pose inicial. La raíz es link_base: x hacia la mesa, z arriba, metros.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

from build_cell import HERE, matte, yaml

IMPORTED = "import/xarm5_1305_g1_celda/xarm5_1305_g1_celda.usda"
CAD_ROOT = "/XF1305_M/XF1305_M/tn__aaa0ab9"
FOLLOWERS = ("left_finger_joint", "left_inner_knuckle_joint", "right_outer_knuckle_joint", "right_finger_joint", "right_inner_knuckle_joint")
# Inercia reflejada (armadura, kg·m²) en las juntas del gripper. Los eslabones del URDF pesan 23-48 g, con 2e-6 a 2e-5 kg·m² en su eje:
# frente al brazo, PhysX no alcanza a sostener los topes y, apoyada en la mesa, la garra se abría hasta 0,6 rad más allá de 0 aunque las
# juntas estuvieran trabadas (límites [0, 0]), con mimic o sin él, con 64 iteraciones y con PGS. Con 0,001 el tope aguanta y con 0,0001 no
# (check_gripper_stop.py, 2026-12-30). 0,005 deja cinco veces de margen; el motor y la reducción del AG1011 real tienen la suya (sin medir).
GRIPPER_ARMATURE = 0.005
KNUCKLE_ARM_M = 0.050          # brazo medio de la articulación al apretar: 0,042 m abierto y 0,054 m cerrado (URDF)


def set_attr(prim, name, typ, value):
    a = prim.GetAttribute(name)
    (a if a else prim.CreateAttribute(name, typ)).Set(value)


def camera_axes(tilt_deg):
    """Ejes de la cámara USD (x derecha, y arriba, -z adelante) en el marco de la brida, inclinada hacia la garra."""
    a = math.radians(tilt_deg)
    forward = np.array([-math.sin(a), 0.0, math.cos(a)])
    up = np.array([math.cos(a), 0.0, math.sin(a)])                # arriba de la imagen: se aleja de la garra
    return np.cross(forward, up), up, -forward


def add_camera(stage, eef, m):
    c = m["camara_color"]
    k, w, h = c["intrinsecos_640x480"], 640, 480
    pivot = UsdGeom.Xform.Define(stage, eef + "/d435i_color")
    pivot.AddTranslateOp().Set(Gf.Vec3d(*c["xyz_m"]))
    cam = UsdGeom.Camera.Define(stage, eef + "/d435i_color/camera_color")
    x, y, z = camera_axes(c["inclinacion_hacia_garra_deg"])
    t = np.eye(4)
    t[0, :3], t[1, :3], t[2, :3] = x, y, z
    cam.AddTransformOp().Set(Gf.Matrix4d(*t.flatten().tolist()))
    ha = 20.955
    f = k["fx"] * ha / w
    cam.CreateFocalLengthAttr(f)
    cam.CreateHorizontalApertureAttr(ha)
    cam.CreateVerticalApertureAttr(h * f / k["fy"])
    cam.CreateHorizontalApertureOffsetAttr((w / 2 - k["cx"]) * f / k["fx"])
    cam.CreateVerticalApertureOffsetAttr((k["cy"] - h / 2) * f / k["fy"])
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    # Los mismos intrínsecos como lente OpenCV: de aquí los toma camera_info (con la apertura sola daría el centro en w/2, h/2)
    p, lens = cam.GetPrim(), "omni:lensdistortion:opencvPinhole:"
    p.AddAppliedSchema("OmniLensDistortionOpenCvPinholeAPI")
    p.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token).Set("opencvPinhole")
    p.CreateAttribute(lens + "imageSize", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(w, h))
    for name in ("fx", "fy", "cx", "cy"):
        p.CreateAttribute(lens + name, Sdf.ValueTypeNames.Float).Set(float(k[name]))
    for name in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4"):
        p.CreateAttribute(lens + name, Sdf.ValueTypeNames.Float).Set(0.0)


def add_wrist(stage, eef, m, cad_rel, cad_path):
    """Acople y D435i del ensamble. CAD en mm con Y arriba; en la brida: x = -Z, y = +X, z = -Y."""
    ox, oy, oz = m["cad_origen_brida_mm"]
    g = UsdGeom.Xform.Define(stage, eef + "/cad_muneca")
    g.AddTransformOp().Set(Gf.Matrix4d(0, .001, 0, 0, 0, 0, -.001, 0, -.001, 0, 0, 0, oz * .001, -ox * .001, oy * .001, 1))
    cad = Usd.Stage.Open(str(cad_path))
    names = [c.GetName() for c in cad.GetPrimAtPath(CAD_ROOT).GetChildren()]
    pick = lambda key: next(n for n in names if key in n)
    root = "/xarm5_gripper/Materiales"
    UsdGeom.Scope.Define(stage, root)
    mats = {"acople": matte(stage, root + "/acople", m["acople_color_rgb_lineal"], 0.6, 0.3),
            "cuerpo": matte(stage, root + "/d435i_aluminio", (0.42, 0.43, 0.45), 0.35, 0.5),
            "vidrio": matte(stage, root + "/d435i_frente", (0.004, 0.004, 0.005), 0.12, 0.5)}
    for name, key, approx in (("acople", "wrist_support", "convexDecomposition"), ("d435i", "RealSense", "convexHull")):
        comp = pick(key)
        g = UsdGeom.Xform.Define(stage, f"{eef}/cad_muneca/{name}").GetPrim()
        g.GetReferences().AddReference(cad_rel, f"{CAD_ROOT}/{comp}")
        g.SetInstanceable(False)                                  # como instancia no admite ni material ni colisión propios
        meshes = [q for q in Usd.PrimRange(g) if q.IsA(UsdGeom.Mesh)]
        assert meshes, f"sin mallas en {comp}"
        largest = max(meshes, key=lambda x: len(x.GetAttribute("points").Get()))
        for q in meshes:
            body = q == largest
            mat = mats["acople"] if name == "acople" else mats["cuerpo" if body else "vidrio"]
            UsdShade.MaterialBindingAPI.Apply(q).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
            if body:                                              # choca como en la realidad; el gripper ya trae las suyas
                UsdPhysics.CollisionAPI.Apply(q)
                UsdPhysics.MeshCollisionAPI.Apply(q).CreateApproximationAttr(approx)
    prim = stage.GetPrimAtPath(eef)                               # el URDF no le da masa y PhysX pondría 1 kg
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(float(m["masa_acople_y_camara_kg"]))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*m["centro_de_masa_m"]))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(1.5e-4, 3.0e-4, 3.5e-4))


def add_gripper_physics(stage, m):
    for j in FOLLOWERS:                                           # el importador solo escribe el mimic de Newton; PhysX usa este
        p = stage.GetPrimAtPath(f"/xarm5_gripper/Physics/{j}")
        p.AddAppliedSchema("PhysxMimicJointAPI:rotX")
        p.CreateRelationship("physxMimicJoint:rotX:referenceJoint").SetTargets([Sdf.Path("/xarm5_gripper/Physics/drive_joint")])
        set_attr(p, "physxMimicJoint:rotX:referenceJointAxis", Sdf.ValueTypeNames.Token, "rotX")
        set_attr(p, "physxMimicJoint:rotX:gearing", Sdf.ValueTypeNames.Float, -1.0)
        set_attr(p, "physxMimicJoint:rotX:offset", Sdf.ValueTypeNames.Float, 0.0)
    for j in ("drive_joint",) + FOLLOWERS:                       # sin esto la garra cede al apoyarla (ver GRIPPER_ARMATURE)
        p = stage.GetPrimAtPath(f"/xarm5_gripper/Physics/{j}")
        p.AddAppliedSchema("PhysxJointAPI")
        set_attr(p, "physxJoint:armature", Sdf.ValueTypeNames.Float, GRIPPER_ARMATURE)
    torque = 2 * float(m["gripper"]["fuerza_maxima_n"]) * KNUCKLE_ARM_M      # dos dedos movidos por un motor
    set_attr(stage.GetPrimAtPath("/xarm5_gripper/Physics/drive_joint"), "drive:angular:physics:maxForce", Sdf.ValueTypeNames.Float, torque)
    return torque


def add_self_collision(stage):
    """The arm also hits itself, as the real one would: the importer leaves it going through its own links. Only parts with at least one link in between can touch; neighbours share a joint, and the fingers are left as
    they were. link2 and link3 are bent, and as one convex shape they would fill the corner where the camera mount goes by: they collide in pieces. What keeps the distance is the inverse kinematics
    (self_collision.py); this only shows, as a crash, that it failed."""
    geometry = stage.GetPrimAtPath("/xarm5_gripper/Geometry")
    root = next(p for p in Usd.PrimRange(geometry) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    root.AddAppliedSchema("PhysxArticulationAPI")
    set_attr(root, "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, True)
    bodies = {p.GetName(): p for p in Usd.PrimRange(geometry) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    place = {name: int(name[4]) if name[:4] == "link" and name[4:5].isdigit() else 0 if name == "link_base" else 5 for name in bodies}
    for name in ("link2", "link3"):
        shape = bodies[name].GetChild(name + "_1")
        assert shape, f"{name}: the importer no longer calls its collision shape {name}_1"
        shape.SetInstanceable(False)
        mesh = next(p for p in Usd.PrimRange(shape) if p.HasAPI(UsdPhysics.CollisionAPI))
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("convexDecomposition")
    off = 0
    for a, pa in bodies.items():
        targets = [pb.GetPath() for b, pb in bodies.items() if b > a and abs(place[a] - place[b]) < 2]
        if targets:
            UsdPhysics.FilteredPairsAPI.Apply(pa).CreateFilteredPairsRel().SetTargets(targets)
            off += len(targets)
    return len(bodies) * (len(bodies) - 1) // 2 - off


def mesh_parts(points, faces):
    """Piezas sueltas de una malla de triángulos: etiqueta por cara (los vértices repetidos se unen por posición)."""
    _, w = np.unique(np.round(points / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    f = w.reshape(-1)[faces]
    label = np.arange(w.max() + 1)
    while True:                                                   # propaga la etiqueta menor hasta que no cambia
        low = label[f].min(1)
        new = label.copy()
        np.minimum.at(new, f.ravel(), np.repeat(low, 3))
        new = new[new]
        if (new == label).all():
            return label[f[:, 0]]
        label = new


def paint_gripper(stage, eef, colors):
    """Colores del gripper real (foto del usuario): cuerpo blanco brillante, dedos y brazos negros, almohadillas gris claro y
    rodamientos metálicos. La malla del URDF es una sola por eslabón, así que se separa por piezas."""
    root = "/xarm5_gripper/Materiales"
    mats = {k: matte(stage, f"{root}/gripper_{k}", c["rgb_lineal"], c["rugosidad"], c.get("brillo", 0.5)) for k, c in colors.items()}
    count = dict.fromkeys(mats, 0)
    links = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(eef)) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    for link, visual in [("xarm_gripper_base_link", "base_link")] + [(n, n) for n in links if n.endswith(("finger", "knuckle"))]:
        v = links[link].GetChild(visual)
        v.SetInstanceable(False)
        mesh = next(UsdGeom.Mesh(q) for q in Usd.PrimRange(v) if q.IsA(UsdGeom.Mesh))
        scale = UsdGeom.XformCache(0).GetLocalToWorldTransform(mesh.GetPrim()).GetRow3(0).GetLength()
        pts = np.array(mesh.GetPointsAttr().Get(), float) * scale          # metros
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        lab = mesh_parts(pts, faces)
        ids, sizes = np.unique(lab, return_counts=True)
        groups = {}
        for i in ids:
            size = np.sort(np.ptp(pts[faces[lab == i]].reshape(-1, 3), axis=0)) * 1000
            if visual == "base_link":
                kind = "cuerpo" if i == ids[sizes.argmax()] else "negro"
            elif abs(size[-1] - 9.2) < 0.3 or (abs(size[0] - 9.2) < 0.3 and abs(size[1] - 9.2) < 0.3):
                kind = "metal"                                    # rodamientos de 9,2 mm
            elif visual.endswith("finger") and size[0] < 3.2 and size[1] > 25:
                kind = "almohadilla"
            else:
                kind = "negro"
            groups.setdefault(kind, []).append(np.flatnonzero(lab == i))
            count[kind] += 1
        api = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        api.Bind(mats["cuerpo" if visual == "base_link" else "negro"], UsdShade.Tokens.strongerThanDescendants if len(groups) == 1 else UsdShade.Tokens.weakerThanDescendants)
        if len(groups) > 1:
            for kind, parts in groups.items():
                sub = api.CreateMaterialBindSubset(kind, Vt.IntArray.FromNumpy(np.sort(np.concatenate(parts)).astype(np.int32)))
                UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(mats[kind])
            api.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
    return count


def set_initial_pose(stage, q):
    """El brazo aparece y arranca en ``q``: gira los eslabones y fija la posición y el objetivo de cada junta."""
    links = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath("/xarm5_gripper/Geometry")) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    for i, qi in enumerate(q, 1):
        j = stage.GetPrimAtPath(f"/xarm5_gripper/Physics/joint{i}")
        base = Gf.Quatd(j.GetAttribute("physics:localRot0").Get())
        rot = base * Gf.Quatd(math.cos(qi / 2), 0, 0, math.sin(qi / 2))
        a = links[f"link{i}"].GetAttribute("xformOp:orient")
        a.Set(Gf.Quatf(rot) if a.GetTypeName() == Sdf.ValueTypeNames.Quatf else rot)
        j.AddAppliedSchema("PhysicsJointStateAPI:angular")
        set_attr(j, "state:angular:physics:position", Sdf.ValueTypeNames.Float, math.degrees(qi))
        set_attr(j, "state:angular:physics:velocity", Sdf.ValueTypeNames.Float, 0.0)
        set_attr(j, "drive:angular:physics:targetPosition", Sdf.ValueTypeNames.Float, math.degrees(qi))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--isaac-dir", required=True)
    ap.add_argument("--params", default=str(HERE / "cell_params.yaml"))
    ap.add_argument("--out", default="celda_xarm5/robot/xarm5_gripper.usd")
    a = ap.parse_args()
    p = yaml.safe_load(Path(a.params).read_text())
    m, r = p["muneca"], p["robot"]
    out = Path(a.isaac_dir) / a.out
    cad = Path(a.isaac_dir) / m["cad_usd"]
    for f in (out.parent / IMPORTED, cad):
        if not f.is_file():
            sys.exit(f"falta {f}")
    tmp = out.with_name(out.stem + "_nuevo.usda")
    tmp.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(tmp))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/xarm5_gripper").GetPrim()
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference("./" + IMPORTED)
    root.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
    eef = next(str(q.GetPath()) for q in Usd.PrimRange(root) if q.GetName() == "link_eef")
    add_wrist(stage, eef, m, "../" + str(cad.relative_to(out.parent.parent)), cad)
    add_camera(stage, eef, m)
    torque = add_gripper_physics(stage, m)
    touch = add_self_collision(stage)
    painted = paint_gripper(stage, eef, m["gripper"]["colores"])
    set_initial_pose(stage, r["pose_inicial_rad"])
    stage.GetRootLayer().Save()
    del stage
    tmp.replace(out)

    s = Usd.Stage.Open(str(out))
    xc = UsdGeom.XformCache(0)
    e = np.array(xc.GetLocalToWorldTransform(s.GetPrimAtPath(eef)))
    c = np.array(xc.GetLocalToWorldTransform(s.GetPrimAtPath(eef + "/d435i_color/camera_color")))
    rel = c @ np.linalg.inv(e)
    tilt = math.degrees(math.atan2(rel[2, 0], -rel[2, 2]))
    print(f"brida en link_base: {e[3, :3].round(4).tolist()}  | cámara en la brida: {rel[3, :3].round(4).tolist()} inclinación {tilt:.2f}°")
    print(f"gripper: {m['gripper']['fuerza_maxima_n']} N -> par máximo {torque:.2f} N·m  | muñeca: {m['masa_acople_y_camara_kg']} kg")
    print("piezas pintadas del gripper:", painted)
    print("pares de piezas del brazo que pueden chocar entre sí:", touch)
    print("escrito", out)


if __name__ == "__main__":
    main()
