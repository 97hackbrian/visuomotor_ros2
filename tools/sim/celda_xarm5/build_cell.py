#!/usr/bin/env python3
"""Arma el mundo de la celda real del xArm5 (suelo, base tipo Husky, mesa blanca, ArUco y luz) con las medidas de
``cell_params.yaml``. Escribe archivos NUEVOS; no modifica ningún USD existente.

Solo usa la biblioteca de USD (no abre Isaac): tarda segundos. En el contenedor de Isaac:
    bash usd_python.sh build_cell.py --isaac-dir /workspace/isaac_worlds --markers table_markers.yaml

Marco del mundo: origen en el suelo, bajo el eje del brazo; x hacia la mesa, y a la izquierda, z arriba. La base del brazo
(link_base) queda en (0, 0, alto del suelo a la base). Las medidas del YAML están en link_base.

Qué se reutiliza del mundo anterior (``new_world_3.usda``): la textura y el material del suelo, sobre un plano sin relieve; y
las mallas de la Husky, redimensionadas por piezas. Las ruedas llevan una sola escala, así que no se deforman.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

try:
    import yaml
except ImportError:                                  # el Python de Isaac trae yaml dentro de una de sus extensiones
    sys.path += [str(Path(p).parent) for p in glob.glob("/isaac-sim/extscache/omni.cip.pip*/pip_prebundle/yaml")]
    import yaml

from build_graph import add_camera_topics, add_control, find_camera  # noqa: E402
from leaves import save_roof  # noqa: E402

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------------------------------- utilidades
def preview_material(stage, path, color, roughness=0.6, metallic=0.0):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def omnipbr(stage, path, inputs):
    """Material OmniPBR (MDL) con las entradas dadas: {nombre: (tipo Sdf, valor)}."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    for name, (typ, val) in inputs.items():
        i = sh.CreateInput(name, typ)
        i.Set(val)
        if name == "normalmap_texture":               # sin esto el relieve se lee como color (sRGB) e inclina toda la superficie
            i.GetAttr().SetColorSpace("raw")
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for terminal in (mat.CreateSurfaceOutput("mdl"), mat.CreateDisplacementOutput("mdl"), mat.CreateVolumeOutput("mdl")):
        terminal.ConnectToSource(out)
    return mat


def matte(stage, path, color, roughness, specular=0.1):
    """Material opaco con poco brillo (el PreviewSurface refleja 4 % siempre y aclara los negros)."""
    return omnipbr(stage, path, {"diffuse_color_constant": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*color)),
                                 "reflection_roughness_constant": (Sdf.ValueTypeNames.Float, roughness),
                                 "specular_level": (Sdf.ValueTypeNames.Float, specular)})


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)


def add_mesh(stage, path, points, counts, indices, mat=None, uvs=None):
    m = UsdGeom.Mesh.Define(stage, path)
    pts = np.asarray(points, np.float32)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.asarray(counts, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(indices, np.int32)))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateExtentAttr([Gf.Vec3f(*map(float, pts.min(0))), Gf.Vec3f(*map(float, pts.max(0)))])
    if uvs is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        pv.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uvs, np.float32)))
    if mat is not None:
        bind(m, mat)
    return m


def add_box(stage, path, center, size, mat, collide=False, yaw=0.0):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if yaw:
        c.AddRotateZOp().Set(float(yaw))
    c.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    bind(c, mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    return c


def prism(outline, z0, z1):
    """Prisma recto con base poligonal convexa (contorno antihorario): puntos, cuentas, índices."""
    n = len(outline)
    pts = [(x, y, z0) for x, y in outline] + [(x, y, z1) for x, y in outline]
    counts, idx = [n, n], list(range(n - 1, -1, -1)) + list(range(n, 2 * n))
    for i in range(n):
        j = (i + 1) % n
        counts.append(4)
        idx += [i, j, n + j, n + i]
    return pts, counts, idx


def rounded_rect(x0, x1, y0, y1, r, k=8):
    out = []
    for cx, cy, a0 in ((x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270)):
        out += [(cx + r * math.cos(math.radians(a0 + 90 * i / k)), cy + r * math.sin(math.radians(a0 + 90 * i / k))) for i in range(k + 1)]
    return out


# ---------------------------------------------------------------------------------------------------- piezas
def build_floor(stage, old, z, isaac_dir):
    """Mismo material y textura que ``World/surface`` del mundo anterior, sobre un cuadrado plano de 25 x 25 m."""
    src = old.GetPrimAtPath("/World/surface/Looks/OmniPBR/Shader")
    inputs = {}
    for i in UsdShade.Shader(src).GetInputs():
        val = i.Get()
        if isinstance(val, Sdf.AssetPath):
            f = Path(isaac_dir) / "celda_xarm5/texturas" / f"suelo{Path(val.resolvedPath).suffix}"               # una copia junto al mundo: no depende de otra carpeta
            f.write_bytes(Path(val.resolvedPath).read_bytes())
            val = Sdf.AssetPath("./" + str(f.relative_to(isaac_dir)))
        inputs[i.GetBaseName()] = (i.GetTypeName(), val)
    mat = omnipbr(stage, "/World/Materiales/suelo", inputs)
    h = 80.0                                          # hasta el horizonte: la textura se proyecta y no cambia de escala
    add_mesh(stage, "/World/Suelo/plano", [(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)], [4], [0, 1, 2, 3], mat,
             uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])
    p = UsdGeom.Plane.Define(stage, "/World/Suelo/colision")
    p.CreateAxisAttr("Z")
    p.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
    p.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(p.GetPrim())
    return inputs


def husky_meshes(old):
    """Mallas de la Husky anterior en su marco (x adelante, origen en el centro del chasis)."""
    xc = UsdGeom.XformCache(0)
    root = old.GetPrimAtPath("/World/husky_A200_robot/Geometry/base_link")
    inv = xc.GetLocalToWorldTransform(root).GetInverse()
    out = {}
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        path = str(p.GetPath())
        if p.IsA(UsdGeom.Mesh) and "lite6" not in path and "top_plate" not in path:
            m = UsdGeom.Mesh(p)
            pts = np.array(m.GetPointsAttr().Get())
            t = np.array(xc.GetLocalToWorldTransform(p) * inv)
            pts = (np.c_[pts, np.ones(len(pts))] @ t)[:, :3]
            out.setdefault(p.GetName(), []).append((pts, np.array(m.GetFaceVertexCountsAttr().Get()), np.array(m.GetFaceVertexIndicesAttr().Get())))
    return out


def build_base(stage, old, c, z0):
    """Base tipo Husky con las medidas de la réplica. ``z0`` = altura de link_base sobre el suelo."""
    b = c["base_husky"]
    root = "/World/BaseHusky"
    UsdGeom.Xform.Define(stage, root)
    yellow = matte(stage, "/World/Materiales/amarillo", (0.60, 0.36, 0.02), 0.6, 0.3)
    black = matte(stage, "/World/Materiales/placa", b["placa_superior"]["color_rgb_lineal"], b["placa_superior"]["rugosidad"], 0.5)
    rubber = matte(stage, "/World/Materiales/goma", (0.010, 0.010, 0.010), 0.95)
    dark = matte(stage, "/World/Materiales/plastico_negro", (0.006, 0.006, 0.006), 0.55)
    metal = preview_material(stage, "/World/Materiales/aluminio", (0.62, 0.63, 0.65), 0.35, 0.9)
    parts = husky_meshes(old)
    cx, cy = b["frente_chasis_x_m"] - b["chasis_largo_m"] / 2, b["centro_y_m"]
    pl = b["placa_superior"]
    # Chasis: x e y a la medida de la réplica; z por tramos, para que el panel delantero siga la pendiente medida
    xs = [0.0, 0.275, 0.406]                                    # plano superior, y borde delantero, de la malla original
    xt = [0.0, b["frente"]["inicio_pendiente_x_m"] - cx, b["chasis_largo_m"] / 2]
    zs = [-0.003, 0.046, 0.113, 0.224]
    zt = [b["alto_libre_m"] - z0, b["frente"]["borde_inferior_z_m"], b["frente"]["borde_superior_z_m"], pl["z_superior_m"] - pl["espesor_m"]]
    sy = b["chasis_ancho_m"] / 0.414
    for name, mat in (("top_chassis", yellow), ("base_link", yellow)):
        for k, (pts, counts, idx) in enumerate(parts[name]):
            q = np.empty_like(pts)
            q[:, 0] = np.sign(pts[:, 0]) * np.interp(np.abs(pts[:, 0]), xs, xt) + cx
            q[:, 1] = np.clip(pts[:, 1], -0.207, 0.207) * sy + cy     # los ejes de la malla original quedan dentro del chasis
            q[:, 2] = np.interp(pts[:, 2], zs, zt) + z0
            add_mesh(stage, f"{root}/{name}_{k}", q, counts, idx, mat)
    # Ruedas: UNA escala para los tres ejes (no se deforman)
    s = b["radio_rueda_m"] / 0.178
    half_w = 0.114 * s / 2
    px, py = b["total_largo_m"] / 2 - b["radio_rueda_m"], b["total_ancho_m"] / 2 - half_w
    for k, (pts, counts, idx) in enumerate(parts["wheel"]):
        ctr = (pts.min(0) + pts.max(0)) / 2
        q = (pts - ctr) * s
        q[:, 2] -= q[:, 2].min()
        q += [math.copysign(px, ctr[0]) + cx, math.copysign(py, ctr[1]) + cy, 0.0]
        add_mesh(stage, f"{root}/rueda_{k}", q, counts, idx, rubber)
        cyl = UsdGeom.Cylinder.Define(stage, f"{root}/rueda_{k}_colision")
        cyl.CreateAxisAttr("Y")
        cyl.CreateRadiusAttr(b["radio_rueda_m"])
        cyl.CreateHeightAttr(2 * half_w)
        cyl.AddTranslateOp().Set(Gf.Vec3d(math.copysign(px, ctr[0]) + cx, math.copysign(py, ctr[1]) + cy, b["radio_rueda_m"]))
        cyl.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    # Placa superior negra, con esquinas redondeadas, y soporte del brazo
    zt_plate = z0 + pl["z_superior_m"]
    plate = add_mesh(stage, f"{root}/placa_superior",
                     *prism(rounded_rect(pl["x_m"][0], pl["x_m"][1], cy - pl["ancho_m"] / 2, cy + pl["ancho_m"] / 2, pl["radio_esquina_m"]),
                            zt_plate - pl["espesor_m"], zt_plate), black)
    UsdPhysics.CollisionAPI.Apply(plate.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(plate.GetPrim()).CreateApproximationAttr("convexHull")
    add_box(stage, f"{root}/soporte_brazo", (0, 0, z0 + pl["z_superior_m"] / 2), (0.16, 0.20, -pl["z_superior_m"]), metal, True)
    for i, (sx, sgn) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        x = (pl["x_m"][1] - 0.045) if sx > 0 else (pl["x_m"][0] + 0.045)
        add_box(stage, f"{root}/herraje_{i}", (x, cy + sgn * (pl["ancho_m"] / 2 - 0.045), zt_plate + 0.008), (0.018, 0.075, 0.016), metal,
                yaw=45 * sx * sgn)
    # Caja negra (Kinect) del frente: trapecio visto desde arriba
    f = b["caja_frontal"]
    x0, x1, yc, zt_box = f["x_m"][0], f["x_m"][1], f["centro_y_m"], z0 + f["z_superior_m"]
    out = [(x0, yc - f["ancho_cerca_m"] / 2), (x1, yc - f["ancho_lejos_m"] / 2), (x1, yc + f["ancho_lejos_m"] / 2), (x0, yc + f["ancho_cerca_m"] / 2)]
    add_mesh(stage, f"{root}/caja_frontal", *prism(out, zt_box - f["alto_m"], zt_box), dark)
    zb = zt_box - f["alto_m"]                         # pie de la caja: baja hasta entrar en la pendiente del chasis
    zs = z0 + float(np.interp((x0 + x1) / 2, [b["frente"]["inicio_pendiente_x_m"], b["frente_chasis_x_m"]], [pl["z_superior_m"], b["frente"]["borde_superior_z_m"]])) - 0.02
    add_box(stage, f"{root}/pie_caja_frontal", ((x0 + x1) / 2, yc, (zb + zs) / 2), (0.045, 0.09, zb - zs), dark)
    # Colisión del cuerpo: una caja
    zc0, zc1 = b["alto_libre_m"], zt_plate - pl["espesor_m"]
    body = add_box(stage, f"{root}/cuerpo_colision", (cx, cy, (zc0 + zc1) / 2), (b["chasis_largo_m"], b["chasis_ancho_m"], zc1 - zc0), yellow, True)
    body.CreateVisibilityAttr("invisible")


def cloth_textures(folder, seed=0, n=2048, name="mantel_normal.png"):
    """Relieve del mantel: ondas suaves y pliegues de planchado, como en la foto real. Devuelve el mapa de normales."""
    import cv2
    path = folder / name
    rng = np.random.default_rng(seed)
    h = np.zeros((n, n), np.float32)
    for sigma, amp in ((160, 1.0), (60, 0.45), (18, 0.10)):
        k = max(1, sigma // 8)                                    # las ondas anchas se calculan en chico y se agrandan
        g = cv2.GaussianBlur(rng.standard_normal((n // k, n // k)).astype(np.float32), (0, 0), sigma / k, borderType=cv2.BORDER_REFLECT)
        g = cv2.resize(g, (n, n), interpolation=cv2.INTER_CUBIC)
        h += amp * g / g.std()
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    # Pliegues: posición, eje, ancho y pendiente máxima en grados (negativa = hacia abajo). Una arruga de planchado inclina la tela 4 a 12 grados;
    # más que eso, con sol bajo parece una cuerda.
    folds = ((0.30, 0, 0.005, 7), (0.64, 0, 0.005, 10), (0.93, 0, 0.005, -5), (0.36, 1, 0.006, 6), (0.78, 1, 0.006, -5))
    if seed:                                          # otras formas de doblar el mantel, para variar entre demostraciones
        folds = [(rng.uniform(0.08, 0.95), int(rng.integers(0, 2)), rng.uniform(0.004, 0.009), rng.uniform(4, 12) * rng.choice((-1, 1))) for _ in range(int(rng.integers(3, 9)))]
    for pos, axis, width, deg in folds:
        along = yy if axis == 0 else xx
        d = (xx if axis == 0 else yy) - pos + 0.004 * np.sin(12 * along + pos * 9)
        fade = 0.55 + 0.45 * np.sin(2 * np.pi * (rng.uniform(0.7, 1.8) * along + rng.uniform()))      # a lo largo se marca más o menos
        h += math.tan(math.radians(deg)) * width * n / (0.858 * 6.0) * fade * np.exp(-(d / width) ** 2)
    gx, gy = np.gradient(h, axis=1), np.gradient(h, axis=0)
    nrm = np.dstack([-gx * 6.0, gy * 6.0, np.ones_like(h)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    cv2.imwrite(str(path), ((nrm * 0.5 + 0.5) * 255).astype(np.uint8)[:, :, ::-1])
    return path


def build_table(stage, c, z0, tex_dir, isaac_dir):
    t = c["mesa"]
    root = "/World/Mesa"
    UsdGeom.Xform.Define(stage, root)
    x0, lx, ly, top = t["borde_cercano_x_m"], t["largo_x_m"], t["ancho_y_m"], z0 + t["z_superior_m"]
    cx, cy = x0 + lx / 2, t["centro_y_m"]
    yaw = math.radians(t["giro_deg"])
    turn = lambda x, y: (cx + math.cos(yaw) * (x - cx) - math.sin(yaw) * (y - cy), cy + math.sin(yaw) * (x - cx) + math.cos(yaw) * (y - cy))      # la mesa no está a escuadra con el robot
    normal = cloth_textures(tex_dir)
    rel = "./" + str(normal.resolve().relative_to(Path(isaac_dir).resolve()))
    cloth = omnipbr(stage, "/World/Materiales/mantel", {
        "diffuse_color_constant": (Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*t["color_rgb_lineal"])),
        "reflection_roughness_constant": (Sdf.ValueTypeNames.Float, 0.95),
        "specular_level": (Sdf.ValueTypeNames.Float, 0.15),
        "normalmap_texture": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel)),
        "bump_factor": (Sdf.ValueTypeNames.Float, float(t["relieve_mantel"]))})
    wood = preview_material(stage, "/World/Materiales/madera", (0.28, 0.17, 0.09), 0.8)
    r, over = 0.012, t["caida_mantel_m"]
    outline = rounded_rect(x0, x0 + lx, cy - ly / 2, cy + ly / 2, r, 5)
    n = len(outline)
    pts, counts, idx = prism(outline, top - over, top)
    uvs = []
    for v in idx:
        px, py, _ = pts[v]
        uvs.append(((py - (cy - ly / 2)) / ly, (px - x0) / lx))
    cover = add_mesh(stage, f"{root}/mantel", [(*turn(p[0], p[1]), p[2]) for p in pts], counts, idx, cloth, uvs)
    UsdPhysics.CollisionAPI.Apply(cover.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(cover.GetPrim()).CreateApproximationAttr("convexHull")
    # Patas metidas hacia adentro, unidas por un marco bajo el tablero: el borde vuela sobre ellas y las ruedas de la base caben debajo
    card = matte(stage, "/World/Materiales/carton", t["carton"]["color_rgb_lineal"], 0.9)                     # cartón que asoma bajo las esquinas
    cw, ch = t["carton"]["ancho_m"], t["carton"]["alto_m"]
    for i, sgn in enumerate((-1, 1)):
        add_box(stage, f"{root}/carton_{i}", (*turn(x0 + 0.012, cy + sgn * (ly / 2 - cw / 2 - 0.004)), top - over - ch / 2), (0.006, cw, ch), card, yaw=t["giro_deg"])
    leg, (inx, iny) = t["pata_m"], t["patas_adentro_m"]
    buried = t["elevacion_opcional_m"] + 0.02                                             # siguen bajo el suelo: así no flotan al elevar la mesa
    xa, xb, ya, yb = x0 + inx + leg / 2, x0 + lx - inx - leg / 2, cy - ly / 2 + iny + leg / 2, cy + ly / 2 - iny - leg / 2
    for i, (a, b_) in enumerate(((xa, ya), (xa, yb), (xb, ya), (xb, yb))):
        add_box(stage, f"{root}/pata_{i}", (*turn(a, b_), (top - over - buried) / 2), (leg, leg, top - over + buried), wood, True, yaw=t["giro_deg"])
    zr = top - over - 0.03
    for i, (center, size) in enumerate((((xa, cy, zr), (0.02, yb - ya, 0.06)), ((xb, cy, zr), (0.02, yb - ya, 0.06)),
                                        (((xa + xb) / 2, ya, zr), (xb - xa, 0.02, 0.06)), (((xa + xb) / 2, yb, zr), (xb - xa, 0.02, 0.06)))):
        add_box(stage, f"{root}/marco_{i}", (*turn(center[0], center[1]), center[2]), size, wood, yaw=t["giro_deg"])
    return top


def build_markers(stage, markers_yaml, top, tex_dir, isaac_dir, margin, tones):
    """ArUco con las esquinas trianguladas con el robot, apoyados en la mesa, con el borde blanco del papel."""
    import cv2
    m = yaml.safe_load(Path(markers_yaml).read_text())["table_markers"]
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, m["dictionary"]))
    for mid, corners in m["corners_base_m"].items():
        side = float(m["side_length_m"][mid])
        px = 40                                                   # píxeles por módulo (6 módulos + papel)
        gen = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
        img = gen(dic, int(mid), 6 * px)
        pad = int(round(margin / side * 6 * px))
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        img = np.where(img > 127, *tones).astype(np.uint8)        # papel y tóner, no blanco y negro puros
        file = tex_dir / f"aruco_{mid}.png"
        cv2.imwrite(str(file), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        c = np.array(corners, float)[:, :2]                       # orden: sup-izq, sup-der, inf-der, inf-izq de la imagen
        ctr = c.mean(0)
        ex = (c[1] + c[2] - c[0] - c[3]) / 2
        ang = math.atan2(ex[1], ex[0])
        ux, uy = np.array([math.cos(ang), math.sin(ang)]), np.array([math.sin(ang), -math.cos(ang)])   # derecha y abajo de la imagen
        h = side / 2 + margin
        quad = [ctr - ux * h - uy * h, ctr + ux * h - uy * h, ctr + ux * h + uy * h, ctr - ux * h + uy * h]
        z = top + 0.0006
        rel = "./" + str(file.resolve().relative_to(Path(isaac_dir).resolve()))
        mat = omnipbr(stage, f"/World/Materiales/aruco_{mid}", {
            "diffuse_texture": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(rel)),
            "reflection_roughness_constant": (Sdf.ValueTypeNames.Float, 0.85),
            "specular_level": (Sdf.ValueTypeNames.Float, 0.2)})
        pts = [(q[0], q[1], z) for q in quad]
        add_mesh(stage, f"/World/Marcadores/aruco_{mid}", pts, [4], [3, 2, 1, 0], mat, uvs=[(0, 0), (1, 0), (1, 1), (0, 1)])


def roof(stage, path, pose=None, parte=""):
    """La herramienta (o una ``parte``) vista desde arriba como descansa en la mesa: su altura en una grilla de 3 mm (leaves.py). Las hojas del ambiente se apoyan en ella en vez de atravesarla."""
    P, F, n, R, d = [], [], 0, np.eye(3), np.zeros(3)
    if pose:
        w, x, y, z = pose["rest_quat"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        d = np.array(pose["shift"], float)
    oculta = "correa_abajo" if R[2, 2] > 0 else "correa_arriba"                 # de la correa, solo la forma que se ve en esta cara
    for p in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if p.IsA(UsdGeom.Mesh) and p.GetName() != oculta and UsdGeom.Imageable(p).ComputePurpose() != UsdGeom.Tokens.guide and str(p.GetPath()).startswith(path + parte):
            m = np.array(UsdGeom.XformCache().ComputeRelativeTransform(p, stage.GetPrimAtPath(path))[0])
            V, f, k = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float) @ m[:3, :3] + m[3, :3], np.array(UsdGeom.Mesh(p).GetFaceVertexIndicesAttr().Get()), UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()
            assert set(k) == {3}, f"{p.GetPath()}: se esperaban triángulos"
            P.append(V)
            F.append(f.reshape(-1, 3) + n)
            n += len(V)
    P = np.concatenate(P) @ R.T + d
    if not pose:
        P[:, 2] -= P[:, 2].min()
    return save_roof(P, np.concatenate(F))


def footprint(stage, path, pose=None):
    """Hasta dónde llega la herramienta sobre la mesa desde su origen, cada 5 grados (función de soporte de su sombra). ``pose``: posición de descanso, si rueda."""
    P = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputePurpose() != UsdGeom.Tokens.guide:      # lo que se ve, no la forma de choque
            m = np.array(UsdGeom.XformCache().ComputeRelativeTransform(p, stage.GetPrimAtPath(path))[0])
            P.append(np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float) @ m[:3, :3] + m[3, :3])
    P = np.concatenate(P)
    if pose:
        w, x, y, z = pose["rest_quat"]
        P = P @ np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]).T + pose["shift"]
    a = np.radians(np.arange(0, 360, 5))
    return (P[:, :2] @ np.stack([np.cos(a), np.sin(a)])).max(0).round(4).tolist()


def add_tool(stage, isaac_dir, t, top):
    """Herramienta apoyada en la mesa. Devuelve (ruta, datos para el ambiente): pose, punto de sujeción, eje de cierre, ancho y radio.

    Dos orígenes: un modelo suelto (se le pone aquí cuerpo rígido, colisión y punto de sujeción, con los datos del YAML) o una escaneada
    (``herramienta.usda`` de tools/scan/refine, que ya trae todo: masa pesada, colisión propia y ``punto_de_sujecion``)."""
    path = f"/World/Herramientas/{t['nombre']}"
    scanned = Path(t["usd"]).name == "herramienta.usda"
    assert (Path(isaac_dir) / t["usd"]).exists(), f"falta {t['usd']}"
    rest = 0.0 if scanned else t["apoyo_z_m"]                                                # la escaneada tiene la base en z = 0
    g = UsdGeom.Xform.Define(stage, path)
    if scanned:
        g.GetPrim().GetReferences().AddReference("./" + t["usd"])
    g.AddTranslateOp().Set(Gf.Vec3d(*t["posicion_xy_m"], top + rest))
    g.AddRotateZOp().Set(float(t["giro_deg"]))
    grip = UsdShade.Material.Define(stage, "/World/Materiales/agarre")
    phys = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
    phys.CreateStaticFrictionAttr(float(t["friccion"]))
    phys.CreateDynamicFrictionAttr(float(t["friccion"]) * 0.9)
    phys.CreateRestitutionAttr(0.0)
    if not scanned:
        UsdPhysics.RigidBodyAPI.Apply(g.GetPrim())
        UsdPhysics.MassAPI.Apply(g.GetPrim()).CreateMassAttr(float(t["masa_kg"]))
        m = UsdGeom.Xform.Define(stage, path + "/modelo")
        m.AddRotateXOp().Set(float(t["volteo_x_deg"]))
        m.AddScaleOp().Set(Gf.Vec3f(float(t["escala"])))
        m.GetPrim().GetReferences().AddReference("./" + t["usd"])
        for p in Usd.PrimRange(m.GetPrim()):
            if p.IsInstance():
                p.SetInstanceable(False)
        for p in Usd.PrimRange(m.GetPrim()):
            if p.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(p)
                UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
        k = UsdGeom.Xform.Define(stage, path + "/punto_de_sujecion")
        k.AddTranslateOp().Set(Gf.Vec3d(*t["punto_de_sujecion_m"]))
        k.AddRotateZOp().Set(float(t["cierre_deg"]))
        k.GetPrim().SetCustomDataByKey("ancho_m", float(t["ancho_m"]))
    hinge = g.GetPrim().GetCustomDataByKey("bisagra")                                        # una tijera con bisagra son dos cuerpos (tools/scan/refine/articular_tijera.py)
    parts = [stage.GetPrimAtPath(f"{path}/{k}") for k in ("cuerpo", "brazo")] if hinge else [g.GetPrim()]
    body, mass = all(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in parts), sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0 for p in parts)
    grasp = stage.GetPrimAtPath(path + "/punto_de_sujecion")
    solid = [p for p in Usd.PrimRange(g.GetPrim()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert body and mass and solid and grasp, f"{t['usd']}: falta cuerpo rígido, masa ({mass}), colisión ({len(solid)}) o punto_de_sujecion"
    for p in solid:
        UsdShade.MaterialBindingAPI.Apply(p).Bind(grip, UsdShade.Tokens.weakerThanDescendants, "physics")
    local = UsdGeom.Xformable(grasp).GetLocalTransformation()
    c, x, y = local.ExtractTranslation(), local.TransformDir(Gf.Vec3d(1, 0, 0)), local.TransformDir(Gf.Vec3d(0, 1, 0))    # x = hacia donde cierran los dedos; y = eje de la parte
    q = local.ExtractRotationQuat()
    box = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeRelativeBound(g.GetPrim(), g.GetPrim()).ComputeAlignedRange()
    reach = max(math.hypot(a - c[0], b - c[1]) for a in (box.GetMin()[0], box.GetMax()[0]) for b in (box.GetMin()[1], box.GetMax()[1]))
    rolls = (Path(isaac_dir) / t["usd"]).with_name("rest_poses.json")                         # solo las que ruedan o tienen dos caras (asentar_herramienta.py)
    rolls = json.loads(rolls.read_text())["rest_poses"] if rolls.exists() else None
    mira = local.TransformDir(Gf.Vec3d(0, 0, -1)) if grasp.GetCustomDataByKey("alinear") else None      # hacia dónde tiene que mirar la cámara: la garra llega en esa dirección
    assert bool(mira) == ("mira_max_deg" in t), f"{t['nombre']}: mira_max_deg y la marca 'alinear' del punto de sujeción van juntas (sin ella saldría también boca abajo)"
    if mira and rolls:                                                                       # solo las posiciones en que el robot puede alinearse con ella
        down = lambda r: math.degrees(math.acos(min(max(-Gf.Rotation(Gf.Quatd(*r["rest_quat"])).TransformDir(mira)[2], -1.0), 1.0)))
        rolls = [r for r in rolls if down(r) <= float(t["mira_max_deg"])]
        assert rolls, f"{t['nombre']}: ninguna posición de descanso mira a menos de {t['mira_max_deg']} grados de la vertical"
    for r in rolls or []:
        r["footprint"], r["roof"], r["roof_arm"] = footprint(stage, path, r), roof(stage, path, r), roof(stage, path, r, "/brazo") if hinge else None
        if mira:
            r["facing"] = [float(v) for v in Gf.Rotation(Gf.Quatd(*r["rest_quat"])).TransformDir(mira)]
    hinge = hinge and {k: list(v) if hasattr(v, "__len__") else float(v) for k, v in hinge.items()}
    straps = [f"{path}/cuerpo/{k}" for k in ("correa_arriba", "correa_abajo")]                 # una correa blanda: una forma para cada cara (environment_node.py muestra la que toca)
    straps = straps if all(stage.GetPrimAtPath(k) for k in straps) else None
    return path, {"rest_poses": rolls, "hinge": hinge or None, "straps": straps, "footprint": footprint(stage, path), "roof": None if rolls else roof(stage, path), "facing": mira and [float(v) for v in mira], "pos": [*map(float, t["posicion_xy_m"]), top + rest], "yaw": float(t["giro_deg"]), "grasp": [float(v) for v in c],
                  "close_deg": math.degrees(math.atan2(x[1], x[0])), "axis": [float(v) for v in y], "quat": [float(q.GetReal()), *map(float, q.GetImaginary())],
                  "robot_yaw_deg": t.get("giro_robot_deg"), "flange_m": t.get("brida_m"), "clearance_m": t.get("despeje_m"), "x_min_m": t.get("x_min_m"), "width_m": float(grasp.GetCustomDataByKey("ancho_m") or 0), "radius_m": reach}


def build_lights(stage, c):
    lz = c["luz"]
    dome = UsdLux.DomeLight.Define(stage, "/World/Luces/ambiente")
    dome.CreateIntensityAttr(float(lz["ambiente_intensidad"]))
    dome.CreateEnableColorTemperatureAttr(True)
    dome.CreateColorTemperatureAttr(float(lz["temperatura_k"]))
    for i, (x, y) in enumerate(lz["tubos_xy_m"]):
        r = UsdLux.RectLight.Define(stage, f"/World/Luces/techo_{i}")
        r.CreateWidthAttr(1.2)
        r.CreateHeightAttr(0.3)
        r.CreateIntensityAttr(float(lz["techo_intensidad"]))
        r.CreateEnableColorTemperatureAttr(True)
        r.CreateColorTemperatureAttr(float(lz["temperatura_k"]))
        r.AddTranslateOp().Set(Gf.Vec3d(x, y, float(lz["techo_z_m"])))


def add_robot(stage, isaac_dir, rel, z0):
    x = UsdGeom.Xform.Define(stage, "/World/xarm5")
    x.AddTranslateOp().Set(Gf.Vec3d(0, 0, z0))
    if (Path(isaac_dir) / rel).is_file():
        x.GetPrim().GetReferences().AddReference("./" + rel)
        return True
    return False


def physics_scene(stage, hz):
    s = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    s.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    s.CreateGravityMagnitudeAttr(9.81)
    p = s.GetPrim()
    p.AddAppliedSchema("PhysxSceneAPI")
    p.CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(int(hz))
    p.CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(True)
    p.CreateAttribute("physxScene:enableGPUDynamics", Sdf.ValueTypeNames.Bool).Set(False)
    p.CreateAttribute("physxScene:broadphaseType", Sdf.ValueTypeNames.Token).Set("MBP")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--isaac-dir", required=True, help="carpeta del mundo, raíz de las rutas relativas: /workspace/isaac_worlds (visuomotor_ros2/isaac_worlds)")
    ap.add_argument("--params", default=str(HERE / "cell_params.yaml"))
    ap.add_argument("--markers", required=True, help="table_markers.yaml")
    ap.add_argument("--environment", default=str(HERE / "environment_params.yaml"))
    ap.add_argument("--old-world", default="/workspace/robo_imitate/xarm_bringup/isaac/new_world_3.usda", help="el mundo del Lite 6: de ahí salen la base Husky y el suelo")
    ap.add_argument("--robot", default="celda_xarm5/robot/xarm5_gripper.usd")
    ap.add_argument("--out", default="celda_xarm5.usda")
    a = ap.parse_args()
    isaac = Path(a.isaac_dir)
    params = yaml.safe_load(Path(a.params).read_text())
    c = params["celda"]
    if a.out == a.old_world:
        sys.exit("--out no puede ser el mundo anterior")
    tex = isaac / "celda_xarm5" / "texturas"
    tex.mkdir(parents=True, exist_ok=True)
    old = Usd.Stage.Open(str(isaac / a.old_world))
    out = isaac / a.out
    layer = Sdf.Layer.FindOrOpen(str(out)) if out.exists() else None
    if layer:
        layer.Clear()
    stage = Usd.Stage.Open(layer) if layer else Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(float(c["tiempo"]["imagenes_hz"]))
    stage.SetStartTimeCode(0)                         # sin un final lejano, la línea de tiempo se queda en 0
    stage.SetEndTimeCode(1e8)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Scope.Define(stage, "/World/Materiales")
    z0 = -float(c["suelo"]["z_m"])
    physics_scene(stage, c["tiempo"]["fisica_hz"])
    build_floor(stage, old, 0.0, isaac)
    build_base(stage, old, c, z0)
    top = build_table(stage, c, z0, tex, isaac)
    build_markers(stage, a.markers, top, tex, isaac, float(c["mesa"]["margen_papel_aruco_m"]), c["mesa"]["aruco_papel_toner"])
    tools = dict(add_tool(stage, isaac, t, top) for t in c["herramientas"])
    for i, (path, info) in enumerate(tools.items()):                      # en la mesa solo la primera; las demás esperan escondidas detrás del robot
        info["waiting"] = [-2.0, -2.0 - 0.5 * i, 0.02]
        if i:
            UsdGeom.Xform(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0].Set(Gf.Vec3d(*info["waiting"]))
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
    build_lights(stage, c)
    robot = add_robot(stage, isaac, a.robot, z0)
    if robot:                                         # el control va dentro del USD: caja virtual y tópicos de la cámara
        add_control(stage, "/World/xarm5", params["control"])
        env = yaml.safe_load(Path(a.environment).read_text())
        camera = find_camera(stage, "/World/xarm5")
        for i in range(1, int(env["tablecloth"]["textures"])):
            if not (tex / f"mantel_normal_{i}.png").exists():
                cloth_textures(tex, seed=i, name=f"mantel_normal_{i}.png")
        corners = yaml.safe_load(Path(a.markers).read_text())["table_markers"]["corners_base_m"]
        from build_environment import add_environment
        add_environment(stage, isaac, params, c, tools, [np.array(v, float)[:, :2] for v in corners.values()], top, camera, env)
        add_camera_topics(stage, camera, params["camara_ros"], env)
    stage.GetRootLayer().Save()
    bb = UsdGeom.BBoxCache(0, ["default", "render"])
    boxes = {q.GetName(): bb.ComputeWorldBound(q).ComputeAlignedRange() for r in ("/World/BaseHusky", "/World/Mesa")
             for q in stage.GetPrimAtPath(r).GetChildren()}
    legs = {k: v for k, v in boxes.items() if k.startswith("pata_")}
    hits = [(k, w) for k, v in legs.items() for w, u in boxes.items() if w.startswith("rueda_") and not Gf.Range3d.GetIntersection(v, u).IsEmpty()]
    if hits:
        sys.exit(f"las patas de la mesa chocan con las ruedas: {hits}")
    for p in ("/World/BaseHusky", "/World/Mesa/mantel", "/World/Marcadores"):
        r = bb.ComputeWorldBound(stage.GetPrimAtPath(p)).ComputeAlignedRange()
        print(f"{p}: min {[round(v, 3) for v in r.GetMin()]} max {[round(v, 3) for v in r.GetMax()]} tam {[round(v, 3) for v in r.GetSize()]}")
    print("escrito", out, "| robot:", "sí" if robot else "todavía no está " + a.robot)


if __name__ == "__main__":
    main()
