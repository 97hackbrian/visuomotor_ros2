#!/usr/bin/env python3
"""La tijera de fruta con su bisagra: dos cuerpos rígidos unidos en el eje, con el resorte que los abre (pedido del usuario, 2026-12-31).

    docker run --rm -u 1000:1000 -e HOME=/tmp -v "$PWD":/ros -w /ros --entrypoint python3 visuomotor_scan_refine:v1 -B tools/scan/refine/articular_tijera.py REFINADO PIEZAS

``REFINADO``: salida de refine.py con las dos mitades y el resorte sueltos en la misma malla (rehacer_tijera_fruta.sh). Reescribe ``modelo.usda`` y ``herramienta.usda``:

    /tijera_fruta/cuerpo      mitad B: mango izquierdo con la correa y hoja derecha (cuerpo rígido). La correa es blanda y se apoya en la mesa en cualquiera de las dos caras: van las dos formas,
                              correa_arriba (como se escaneó, apoyada) y correa_abajo (la misma, reflejada), y environment_node.py muestra la que toca
    /tijera_fruta/brazo       mitad A: mango derecho y hoja izquierda (cuerpo rígido)
    /tijera_fruta/resorte     solo se ve; environment_node.py lo estira entre las dos mitades en cada cuadro
    /tijera_fruta/bisagra     eje vertical: 0 grados abierta, como se escaneó, y -CIERRE_DEG cerrada

El ángulo de cierre es el que cruza las hojas, y también el que deja las puntas de los mangos dentro de la correa, que en la tijera real los abraza cerrados. **La fuerza del resorte es una
estimación** (alambre de 0,9 mm, 8 mm de diámetro y 24 vueltas; no hay cómo medirla aún): unos 2 N en el punto de sujeción para empezar a cerrarla y 13 al terminar; la garra da 30.
El punto de sujeción es el que marcó el usuario entre los dos mangos (``sujecion_dos_mangos.json``), 5 mm más hacia los mangos (``BAJA_M``): lo eligió sobre una imagen a escala con
cuatro opciones (2026-12-31).
"""
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "capture")]
from chapas_tijera import EJE  # noqa: E402
from colision import partir  # noqa: E402
from resorte_tijera import A as RESORTE_CUERPO  # noqa: E402
from resorte_tijera import B as RESORTE_BRAZO  # noqa: E402

CIERRE_DEG = 40.0
RIGIDEZ, PRECARGA_DEG, FRENO = 0.0095, 8.0, 0.0004                             # N·m por grado; grados que el resorte empuja más allá del tope abierto; N·m por grado/s
BAJA_M = 0.005                                                                 # más abajo que la marca: opción B del usuario. A 8 mm quedan 2,5 mm por lado; de lleno en la curva no entra
REPARTO_MASA = {"cuerpo": 0.52, "brazo": 0.48}                                 # la correa va en el cuerpo
MITADES = {"cuerpo": "forma_b.ply", "brazo": "forma_a.ply", "resorte": "resorte.ply"}
CHOQUE = {"cuerpo": "choque_b.ply", "brazo": "choque_a.ply"}


def obj(ruta):
    V, T, N, F = [], [], [], []
    for r in open(ruta):
        k, *x = r.split() or [""]
        if k == "f":
            F.append([int(q.split("/")[0]) - 1 for q in x])
        elif k in ("v", "vt", "vn"):
            {"v": V, "vt": T, "vn": N}[k].append([float(q) for q in x])
    return tuple(np.array(q, float) for q in (V, T, N)) + (np.array(F, int),)


def giro(a):
    w, x, y, z = a["rest_quat"]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def alturas(P, a):
    """Altura sobre la mesa de los puntos ``P`` (marco de la herramienta) en la posición de descanso ``a``."""
    return P @ giro(a)[2] + a["shift"][2]


def a_la_altura(P, h, a):
    """Los puntos ``P`` con la altura ``h`` sobre la mesa en la posición de descanso ``a``: solo cambia su z."""
    Q, r = P.copy(), giro(a)[2]
    Q[:, 2] = (h - a["shift"][2] - P[:, :2] @ r[:2]) / r[2]
    return Q


def apoyar_correa(P, h, a, mangos, piso=0.0002, desde=0.006):
    """La correa sobre la mesa en la posición de descanso ``a``, si fuera blanda. ``h``: la altura de cada punto como se escaneó. En la tijera real pasa por debajo del mango y lo sostiene un
    poco; aquí no choca, el mango baja hasta la mesa y la cinta quedaba 2,9 mm adentro (lo vio el usuario, 2026-12-31). Lo que está a menos de ``desde`` se aplasta hasta apoyarse en ``piso``, y lo que
    pasa por debajo de un mango no lo atraviesa. ``mangos``: las mallas (V, F) que se ven, sin la correa."""
    bajo = np.where(h < desde, piso + (h - h.min()) * (desde - piso) / (desde - h.min()), h)
    R, s = giro(a), o3d.t.geometry.RaycastingScene()
    for V, F in mangos:
        s.add_triangles(o3d.core.Tensor((V @ R.T + a["shift"]).astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    X = a_la_altura(P, h, a) @ R.T + a["shift"]
    techo = s.cast_rays(o3d.core.Tensor(np.c_[X[:, :2], np.full(len(X), -0.05), np.zeros((len(X), 2)), np.ones(len(X))].astype(np.float32)))["t_hit"].numpy() - 0.05
    return a_la_altura(P, np.where(h < techo + 0.001, np.minimum(bajo, np.maximum(techo - 0.0001, 0.00005)), bajo), a)


def main():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    d, pz = Path(sys.argv[1]), Path(sys.argv[2])
    rep, marcos = json.loads((d / "refinado.json").read_text()), json.loads((d / "marcos.json").read_text())
    baja, T = rep.get("bajado_z_mm", 0.0) / 1000, np.array(marcos["T_herramienta_tableroA"])                # T ya trae la bajada
    V, UV, N, F = obj(d / "visual.obj")
    c = V[F].mean(1).astype(np.float32)
    dist, sabe = [], d / "mitades.npy"                                         # assemble_parts.py ya sabe de qué mitad es cada cara
    for n in MITADES.values():                                                 # cada cara, de la pieza que tiene más cerca
        m = o3d.io.read_triangle_mesh(str(pz / n))
        s = o3d.t.geometry.RaycastingScene()
        s.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m.translate((0, 0, -baja))))
        dist.append(s.compute_distance(o3d.core.Tensor(c)).numpy())
    dist = np.array(dist)
    de = np.load(sabe).astype(int) if sabe.exists() else dist.argmin(0)
    por_esquina = len(N) != len(V)                                             # una normal por vértice, o tres por cara
    correa = de == 3                                                           # la que se reemplaza por sus dos formas
    print("caras por pieza:", dict(zip([*MITADES, "correa"], np.bincount(de, minlength=4).tolist())), "| distancia a la suya, máx %.2f mm" % (1000 * dist.min(0).max()))

    # el material queda como lo escribió refine.py; lo demás se rehace
    st = Usd.Stage.Open(str(d / "modelo.usda"))
    nombre = st.GetDefaultPrim().GetName()
    raiz, mat = f"/{nombre}", UsdShade.Material(st.GetPrimAtPath(f"/{nombre}/materiales/escaneo"))
    for k in ("visual", "colision", "punto_de_sujecion", "cuerpo", "brazo", "resorte", "bisagra"):
        st.RemovePrim(f"{raiz}/{k}")
    for i, k in enumerate(MITADES):
        UsdGeom.Xform.Define(st, f"{raiz}/{k}")
        f = F[de == i]
        usa, g = np.unique(f, return_inverse=True)
        m = UsdGeom.Mesh.Define(st, f"{raiz}/{k}/visual")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V[usa].astype(np.float32)))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(g.astype(np.int32).ravel()))
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((N.reshape(-1, 3, 3)[de == i].reshape(-1, 3) if por_esquina else N[usa]).astype(np.float32)))
        m.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying if por_esquina else UsdGeom.Tokens.vertex)
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(UV[usa].astype(np.float32)))
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    UsdGeom.Xformable(st.GetPrimAtPath(f"{raiz}/resorte")).AddTransformOp().Set(Gf.Matrix4d(1.0))
    if correa.any():
        assert por_esquina, "la correa suelta necesita una normal por esquina"
        caras = sorted(json.loads((d.parent / "refinado_v6" / "rest_poses.json").read_text())["rest_poses"], key=lambda a: abs(a["roll_deg"]))
        usa, g = np.unique(F[correa], return_inverse=True)
        g, n, h, mangos = g.reshape(-1, 3), N.reshape(-1, 3, 3)[correa], alturas(V[usa], caras[0]), [(V, F[(de == 0) | (de == 1)])]
        for k, P, G, M, ve in (("correa_arriba", apoyar_correa(V[usa], h, caras[0], mangos), g, n, True), ("correa_abajo", apoyar_correa(V[usa], h, caras[1], mangos), g[:, ::-1], n[:, ::-1] * [1, 1, -1], False)):
            m = UsdGeom.Mesh.Define(st, f"{raiz}/cuerpo/{k}")
            m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))
            m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(G), 3, np.int32)))
            m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(G, np.int32).ravel()))
            m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(M.reshape(-1, 3), np.float32)))
            m.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
            m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(UV[usa].astype(np.float32)))
            m.CreateVisibilityAttr(UsdGeom.Tokens.inherited if ve else UsdGeom.Tokens.invisible)
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

    marca = json.loads((d.parent / "sujecion_dos_mangos.json").read_text())    # la marca del usuario, en el tablero A
    p, x = T[:3, :3] @ np.array(marca["centro_m"]) + T[:3, 3], T[:3, :3] @ np.array(marca["eje_cierre"])
    x = np.array([x[0], x[1], 0.0]) / np.hypot(*x[:2])
    y = np.array([-x[1], x[0], 0.0])
    if y[0] < 0:                                                               # hacia las hojas (+x del modelo)
        x, y = -x, -y
    p[:2] -= y[:2] * BAJA_M
    todo = np.vstack([np.asarray(o3d.io.read_triangle_mesh(str(pz / q)).vertices) for q in CHOQUE.values()]) - p
    cerca = np.abs(todo[:, :2] @ y[:2]) < 0.0148                               # lo que cubren los dedos: 29,5 mm
    lado = todo[cerca][:, :2] @ x[:2]
    p[:2] += x[:2] * (lado.max() + lado.min()) / 2                             # al centro exacto entre los dos bordes (menos de 1 mm)
    ancho, giro = float(np.ptp(lado)), float(np.arctan2(x[1], x[0]))
    q = [float(np.cos(giro / 2)), 0.0, 0.0, float(np.sin(giro / 2))]
    rep["punto_de_sujecion"] = {"centro": p.round(5).tolist(), "quat_wxyz": q, "ancho_m": ancho, "pasada": f"marcado por el usuario entre los dos mangos, y {1000 * BAJA_M:.0f} mm hacia ellos (su elección)", "supera_apertura": ancho > 0.084}

    choque, masa = {}, float(rep["fisica"]["masa_kg"])
    for k, n in CHOQUE.items():
        m = trimesh.load(pz / n)
        m.apply_translation((0, 0, -baja))
        H, peor = partir(m, p, 0.0006, 0.003, maximo=70)
        grupo = UsdGeom.Xform.Define(st, f"{raiz}/{k}/colision")
        grupo.CreatePurposeAttr(UsdGeom.Tokens.guide)
        for i, h in enumerate(H):
            e = UsdGeom.Mesh.Define(st, f"{raiz}/{k}/colision/p{i:03d}")
            e.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(h.vertices.astype(np.float32)))
            e.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(h.faces), 3, np.int32)))
            e.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(h.faces.astype(np.int32).ravel()))
            UsdPhysics.CollisionAPI.Apply(e.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(e.GetPrim()).CreateApproximationAttr("convexHull")
        b = st.GetPrimAtPath(f"{raiz}/{k}")
        UsdPhysics.RigidBodyAPI.Apply(b)
        ma = UsdPhysics.MassAPI.Apply(b)
        ma.CreateMassAttr(masa * REPARTO_MASA[k])
        ma.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, m.center_mass)))
        choque[k] = {"envolventes": len(H), "peor_en_tolerancias": round(peor, 1), "masa_kg": round(masa * REPARTO_MASA[k], 4)}

    eje = [*EJE, float(p[2])]
    j = UsdPhysics.RevoluteJoint.Define(st, f"{raiz}/bisagra")
    j.CreateBody0Rel().SetTargets([f"{raiz}/cuerpo"])
    j.CreateBody1Rel().SetTargets([f"{raiz}/brazo"])
    j.CreateAxisAttr("Z")
    for attr in (j.CreateLocalPos0Attr, j.CreateLocalPos1Attr):
        attr(Gf.Vec3f(*eje))
    for attr in (j.CreateLocalRot0Attr, j.CreateLocalRot1Attr):
        attr(Gf.Quatf(1.0))
    j.CreateLowerLimitAttr(-CIERRE_DEG)
    j.CreateUpperLimitAttr(0.0)
    r = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    r.CreateTypeAttr("force")
    r.CreateStiffnessAttr(RIGIDEZ)
    r.CreateDampingAttr(FRENO)
    r.CreateTargetPositionAttr(PRECARGA_DEG)
    g = UsdGeom.Xform.Define(st, f"{raiz}/punto_de_sujecion")
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
    g.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
    g.GetPrim().SetCustomDataByKey("ancho_m", ancho)
    g.GetPrim().SetCustomDataByKey("ejes", "x = cierre de los dedos, y = hacia las hojas, z = hacia donde se retira la garra")
    st.GetPrimAtPath(raiz).SetCustomDataByKey("bisagra", {"eje_m": Gf.Vec3d(*eje), "cierre_deg": CIERRE_DEG, "resorte_cuerpo_m": Gf.Vec3d(*map(float, RESORTE_CUERPO), eje[2]),
                                                          "resorte_brazo_m": Gf.Vec3d(*map(float, RESORTE_BRAZO), eje[2])})
    st.GetRootLayer().Save()
    s2 = Usd.Stage.CreateNew(str(d / "herramienta.usda")) if not (d / "herramienta.usda").exists() else Usd.Stage.Open(str(d / "herramienta.usda"))
    s2.GetRootLayer().Clear()
    UsdGeom.SetStageMetersPerUnit(s2, 1.0)
    UsdGeom.SetStageUpAxis(s2, UsdGeom.Tokens.z)
    r2 = UsdGeom.Xform.Define(s2, raiz)
    s2.SetDefaultPrim(r2.GetPrim())
    r2.GetPrim().GetReferences().AddReference("./modelo.usda")
    s2.GetRootLayer().Save()
    brazo = abs(float((np.array(EJE) - p[:2]) @ y[:2]))                        # palanca de los dedos respecto del eje
    rep["fisica"]["bisagra"] = {"eje_m": [round(v, 5) for v in eje], "cierre_deg": CIERRE_DEG, "rigidez_nm_por_grado": RIGIDEZ, "precarga_deg": PRECARGA_DEG,
                                "fuerza_por_dedo_n": [round(RIGIDEZ * (PRECARGA_DEG + a) / brazo, 1) for a in (0.0, CIERRE_DEG)], "origen": "estimada, sin medir"}
    rep["fisica"]["colision"] = choque
    (d / "refinado.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({"punto_de_sujecion": rep["punto_de_sujecion"], "bisagra": rep["fisica"]["bisagra"], "choque": choque}, ensure_ascii=False))


if __name__ == "__main__":
    main()
