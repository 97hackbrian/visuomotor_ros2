"""Video de cómo escanear una herramienta con la D435i (Isaac Sim 6.0, sin ventana) y la captura simulada que lo acompaña.

El tablero y la pieza de unión llevan como textura las hojas REALES que se imprimen (``texturas_video.py`` las saca de los PDF), así que la
captura comprueba la impresión además de mostrar el movimiento. La cámara se mueve como una persona: avanza, se detiene, avanza.

    ./python.sh video_escaneo.py captura <texturas> <salida> [--caras 1 2]      # lo que ve la D435i (color, profundidad, poses exactas)
    ./python.sh video_escaneo.py externa <texturas> <salida> [--desde s --hasta s]   # la escena vista desde afuera (cuadros del video)
    ./python.sh video_escaneo.py prueba  <texturas> <salida> --tiempos 3 8 ...      # cuadros sueltos de la vista externa

El guion (textos y tiempos) queda en ``guion.json``; ``componer_video.py`` junta la vista externa con la ventana del programa.
"""
import argparse, json, math, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("modo", choices=("captura", "externa", "prueba")); ap.add_argument("tex"); ap.add_argument("out")
ap.add_argument("--caras", type=int, nargs="*", default=(1, 2)); ap.add_argument("--tiempos", type=float, nargs="*", default=())
ap.add_argument("--desde", type=float, default=0.0); ap.add_argument("--hasta", type=float, default=1e9); ap.add_argument("--limite", type=int, default=0)
ap.add_argument("--quietas", action="store_true", help="captura: solo un cuadro en movimiento y dos quietos por parada (el programa usa solo las quietas)")
ap.add_argument("--recorte", action="store_true", help="externa: solo los 1064 px centrales, lo que se usa junto a la ventana del programa")
A = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "width": 1920, "height": 1080})
sys.path += ["/isaac-sim/exts/omni.pip.compute/pip_prebundle"]
from concurrent.futures import ThreadPoolExecutor
import carb, cv2, numpy as np, omni.usd
import omni.replicator.core as rep
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt
S = carb.settings.get_settings()
S.set("/rtx/dlss/frameGeneration", False); S.set("/rtx/post/tonemap/op", 1); S.set("/omni/replicator/captureOnPlay", False)
D = "/workspace/robo_imitate/xarm_bringup/isaac/"
os.makedirs(A.out, exist_ok=True)


def reset_dlss(n=3):
    S.set("/rtx-transient/post/dlss/forceParamReset", True)
    for _ in range(n): app.update()
    S.set("/rtx-transient/post/dlss/forceParamReset", False)


# ------------------------------------------------------------------------------------------------------------------ escena
ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, "/World"); UsdGeom.Scope.Define(st, "/World/Mat")
v3 = lambda p: Gf.Vec3f(*map(float, p))


def mat(name, rgb=None, tex=None, rough=0.85, metal=0.0, emit=None, opacity=None):
    p = f"/World/Mat/{name}"; m = UsdShade.Material.Define(st, p); s = UsdShade.Shader.Define(st, p + "/S"); s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough); s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    c = s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if tex:
        t = UsdShade.Shader.Define(st, p + "/T"); t.CreateIdAttr("UsdUVTexture"); t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex)
        r = UsdShade.Shader.Define(st, p + "/R"); r.CreateIdAttr("UsdPrimvarReader_float2"); r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(r.ConnectableAPI(), "result"); t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        for w in ("wrapS", "wrapT"): t.CreateInput(w, Sdf.ValueTypeNames.Token).Set("clamp")
        c.ConnectToSource(t.ConnectableAPI(), "rgb")
    else: c.Set(v3(rgb))
    if emit: s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(v3(emit))
    if opacity is not None: s.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface"); return m


def bind(prim, m): UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(m)


def quad(path, pts, uv, m):
    """Cuadrilátero con textura; puntos en orden: abajo-izquierda, abajo-derecha, arriba-derecha, arriba-izquierda."""
    q = UsdGeom.Mesh.Define(st, path); q.CreatePointsAttr([v3(p) for p in pts]); q.CreateFaceVertexCountsAttr([4]); q.CreateFaceVertexIndicesAttr([0, 1, 2, 3]); q.CreateSubdivisionSchemeAttr("none")
    u0, v0, u1, v1 = uv; pv = UsdGeom.PrimvarsAPI(q).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set([Gf.Vec2f(u0, v0), Gf.Vec2f(u1, v0), Gf.Vec2f(u1, v1), Gf.Vec2f(u0, v1)]); q.CreateDoubleSidedAttr(True); bind(q, m); return q


def box(path, center, size, m):
    c = UsdGeom.Cube.Define(st, path); c.CreateSizeAttr(1.0); x = UsdGeom.Xformable(c); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, center))); x.AddScaleOp().Set(v3(size)); bind(c, m); return c


def show(path, on):
    im = UsdGeom.Imageable(st.GetPrimAtPath(path)); (im.MakeVisible if on else im.MakeInvisible)()


def usd_T(T): return Gf.Matrix4d(*np.asarray(T, float).T.flatten().tolist())


CX, CY, TACO = 0.162, -0.126, 0.04                       # centro del patrón; mundo: x = X_tablero, y = -Y, z = -Z
box("/World/mesa", (0.0, 0.6, -0.0245), (5.0, 3.4, 0.04), mat("mesa", (0.42, 0.31, 0.21), rough=0.7))
box("/World/base", (0.162, -0.134, -0.0025), (0.420, 0.297, 0.004), mat("base", (0.55, 0.45, 0.33)))
quad("/World/tablero", ((-0.048, -0.2825, 0), (0.372, -0.2825, 0), (0.372, 0.0145, 0), (-0.048, 0.0145, 0)), (0, 0, 1, 1), mat("tablero", tex=f"{A.tex}/tablero_a3.png", rough=0.9))
box("/World/taco", (CX, CY, TACO / 2), (0.035, 0.035, TACO), mat("taco", (0.30, 0.25, 0.20)))
# herramienta: misma tijera y escala que la celda; marco del conjunto centrado en ella, eje largo en x, z arriba
cj = UsdGeom.Xform.Define(st, "/World/conjunto"); cj_op = UsdGeom.Xformable(cj).AddTransformOp()
t = UsdGeom.Xform.Define(st, "/World/conjunto/tijera"); xt = UsdGeom.Xformable(t); op_tt = xt.AddTranslateOp(); xt.AddRotateXOp().Set(180.0); xt.AddScaleOp().Set(Gf.Vec3f(0.0003, 0.0003, 0.0003))
st.DefinePrim("/World/conjunto/tijera/modelo").GetReferences().AddReference(D + "others/Pruning_shears/scene.usdc")
for _ in range(10): app.update()


def tool_points():
    xc = UsdGeom.XformCache(); Wi = np.linalg.inv(np.array(xc.GetLocalToWorldTransform(cj.GetPrim())).T); V, F, names, off = [], [], [], 0
    for p in Usd.PrimRange(t.GetPrim()):
        if p.IsA(UsdGeom.Mesh):
            g = UsdGeom.Mesh(p); P = np.array(g.GetPointsAttr().Get(), float); M = Wi @ np.array(xc.GetLocalToWorldTransform(p)).T; cnt, idx = np.array(g.GetFaceVertexCountsAttr().Get()), np.array(g.GetFaceVertexIndicesAttr().Get()); k = 0
            for c in cnt:
                F += [[idx[k] + off, idx[k + j] + off, idx[k + j + 1] + off] for j in range(1, c - 1)]; k += c
            V.append(P @ M[:3, :3].T + M[:3, 3]); names += [p.GetPath().pathString] * len(P); off += len(P)
    return np.concatenate(V), np.array(F), np.array(names)


V, F, N = tool_points(); c0 = (V.min(0) + V.max(0)) / 2; op_tt.Set(Gf.Vec3d(*map(float, -c0))); app.update(); V, F, N = tool_points(); lo, hi = V.min(0), V.max(0)
print("TIJERA (mm)", np.round(1000 * (hi - lo), 1).tolist(), flush=True)
# pieza de unión: tira de la placa de 3 mm. Marco = marcador A (x derecha, y arriba, z hacia afuera)
L, G3 = 0.040, 0.003
hand = V[np.char.find(N, "HandTop") >= 0]; hand = hand if hand[:, 1].mean() > V[np.char.find(N, "HandBot") >= 0][:, 1].mean() else V[np.char.find(N, "HandBot") >= 0]
xp = 0.35 * hand[np.argmin(np.abs(hand[:, 0])), 0] + 0.65 * hand[np.argmax(np.abs(hand[:, 0])), 0]; near = hand[np.abs(hand[:, 0] - xp) < 0.015]
PC = np.array([xp, near[:, 1].max() - 0.004 + L / 2, near[near[:, 1] > near[:, 1].max() - 0.006][:, 2].mean() + G3 / 2])        # A arriba, a media altura del mango
T_CJ_A = np.eye(4); T_CJ_A[:3, 3] = PC
piece = UsdGeom.Xform.Define(st, "/World/pieza"); piece_op = UsdGeom.Xformable(piece).AddTransformOp()
mt, mw = mat("tira", tex=f"{A.tex}/tira_3mm.png", rough=0.9), mat("papel", (0.86, 0.86, 0.85), rough=0.95); H = 2 * L + G3
STRIP = {"A": quad("/World/pieza/A", [(0, 0, 0)] * 4, (0, 0, 1, L / H), mt), "lomo": quad("/World/pieza/lomo", [(0, 0, 0)] * 4, (0, L / H, 1, (L + G3) / H), mt), "B": quad("/World/pieza/B", [(0, 0, 0)] * 4, (0, (L + G3) / H, 1, 1), mt)}
BACK = {k: quad(f"/World/pieza/{k}_reverso", [(0, 0, 0)] * 4, (0, 0, 1, 1), mw) for k in STRIP}
plate = UsdGeom.Xform.Define(st, "/World/pieza/placa"); plate_op = UsdGeom.Xformable(plate).AddTranslateOp(); box("/World/pieza/placa/c", (0, 0, 0), (L, L, G3 - 0.0003), mat("placa", (0.10, 0.35, 0.62), rough=0.35))


def fold(a1, a2):
    """Ángulos de los dos dobleces (0 = tira plana, 90 y 90 = abraza la placa)."""
    y, z, a = -L / 2, 0.0, 0.0
    for name, n, turn in (("A", L, 0.0), ("lomo", G3, a1), ("B", L, a2)):
        a += math.radians(turn); dy, dz = math.cos(a), -math.sin(a); p0, p1 = (y, z), (y + n * dy, z + n * dz); nrm = np.array([0, -dz, dy])      # normal hacia afuera
        P = np.array([(-L / 2, *p0), (L / 2, *p0), (L / 2, *p1), (-L / 2, *p1)]); STRIP[name].GetPointsAttr().Set([v3(q) for q in P]); BACK[name].GetPointsAttr().Set([v3(q - 0.00010 * nrm) for q in P]); y, z = p1


fold(90, 90); plate_op.Set(Gf.Vec3d(0, 0, -G3 / 2))
# D435i: malla del ensamble de la muñeca, en los ejes USD de su cámara de color (x derecha, y arriba, -z adelante)
rob = Usd.Stage.Open(D + "celda_xarm5/robot/xarm5_gripper.usd"); E = "/xarm5_gripper/Geometry/link_base/link1/link2/link3/link4/link5/link_eef"; xc = UsdGeom.XformCache()
Ci = np.linalg.inv(np.array(xc.GetLocalToWorldTransform(rob.GetPrimAtPath(E + "/d435i_color/camera_color"))).T); cam = UsdGeom.Xform.Define(st, "/World/d435i"); cam_op = UsdGeom.Xformable(cam).AddTransformOp()
mb, mg = mat("d435i", (0.55, 0.56, 0.58), rough=0.35, metal=0.4), mat("vidrio", (0.01, 0.01, 0.012), rough=0.12); meshes = [p for p in Usd.PrimRange(rob.GetPrimAtPath(E + "/cad_muneca/d435i")) if p.IsA(UsdGeom.Mesh)]
big = max(meshes, key=lambda p: len(p.GetAttribute("points").Get()))
for i, p in enumerate(meshes):
    g = UsdGeom.Mesh(p); M = Ci @ np.array(xc.GetLocalToWorldTransform(p)).T; P = np.array(g.GetPointsAttr().Get(), float) @ M[:3, :3].T + M[:3, 3]; q = UsdGeom.Mesh.Define(st, f"/World/d435i/cuerpo/m{i}")
    q.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P.astype(np.float32))); q.CreateFaceVertexCountsAttr(g.GetFaceVertexCountsAttr().Get()); q.CreateFaceVertexIndicesAttr(g.GetFaceVertexIndicesAttr().Get()); q.CreateSubdivisionSchemeAttr("none"); q.CreateDoubleSidedAttr(True); bind(q, mb if p == big else mg)
R = 0.30; hx, hy = R * 960 / 1365, R * 540 / 1365; beam = mat("haz", (0.0, 0.0, 0.0), emit=(0.10, 0.55, 1.6)); c4 = [(-hx, -hy, -R), (hx, -hy, -R), (hx, hy, -R), (-hx, hy, -R)]
b = UsdGeom.BasisCurves.Define(st, "/World/d435i/haz"); b.CreateTypeAttr("linear"); pts = [q for c in c4 for q in ((0, 0, -0.01), c)] + c4 + [c4[0]]; b.CreatePointsAttr([v3(q) for q in pts]); b.CreateCurveVertexCountsAttr([2] * 4 + [5]); b.CreateWidthsAttr([0.0012]); b.SetWidthsInterpolation("constant"); bind(b, beam)
dot = mat("foto", (0.0, 0.05, 0.0), emit=(0.05, 1.3, 0.12))
# hoja 1 sobre la mesa, para mostrar cómo se arma la pieza
HX, HY = -0.46, -0.12; W_, H_ = 0.2159, 0.2794
quad("/World/hoja", ((HX - W_ / 2, HY - H_ / 2, -0.0035), (HX + W_ / 2, HY - H_ / 2, -0.0035), (HX + W_ / 2, HY + H_ / 2, -0.0035), (HX - W_ / 2, HY + H_ / 2, -0.0035)), (0, 0, 1, 1), mat("hoja", tex=f"{A.tex}/hoja1.png", rough=0.9))
sx, sy = HX - W_ / 2 + 0.110, HY + H_ / 2 - (0.042 + H / 2); fr = mat("marco", (0.0, 0.0, 0.0), emit=(2.2, 0.55, 0.0))      # centro de la tira de 3 mm en la hoja
UsdGeom.Xform.Define(st, "/World/marco")
for i, (dx, dy, wx, wy) in enumerate(((0, H / 2 + .003, L + .010, .002), (0, -H / 2 - .003, L + .010, .002), (L / 2 + .004, 0, .002, H + .008), (-L / 2 - .004, 0, .002, H + .008))): box(f"/World/marco/l{i}", (sx + dx, sy + dy, -0.0028), (wx, wy, .0008), fr)
UsdLux.DomeLight.Define(st, "/World/cielo").CreateIntensityAttr(520)
for i, (x, y) in enumerate(((0.7, 0.5), (-0.6, -0.8))):
    l = UsdLux.RectLight.Define(st, f"/World/lampara{i}"); l.CreateIntensityAttr(5200); l.CreateWidthAttr(0.6); l.CreateHeightAttr(0.6); UsdGeom.Xformable(l).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(CX + x, CY + y, 1.1), Gf.Vec3d(CX - 0.1, CY, 0), Gf.Vec3d(0, 0, 1)).GetInverse())

# -------------------------------------------------------------------------------------------------------------- movimientos
ease = lambda u: (lambda u: u ** 3 * (10 + u * (-15 + 6 * u)))(min(1.0, max(0.0, u)))
rotx, rotz = (lambda a: np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])), (lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]))
roty = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def T_of(R3, p): T = np.eye(4); T[:3, :3] = R3; T[:3, 3] = p; return T


Z1, Z2 = -lo[2] + TACO + 0.0005, hi[2] + TACO + 0.0005; YAW = (math.radians(12), math.radians(-14)); SHIFT = (np.zeros(3), np.array([0.008, -0.006, 0]))


def tool_pose(u):
    """u = 0: cara 1 sobre el taco; u = 1: dada vuelta. En el medio se levanta y gira sobre su eje largo."""
    e = ease(u); return T_of(rotz(YAW[0] + e * (YAW[1] - YAW[0])) @ rotx(math.pi * e), np.array([CX, CY, Z1 + e * (Z2 - Z1) + 0.16 * math.sin(math.pi * e)]) + e * SHIFT[1])


TGT = np.array([CX, CY, 0.05]); RINGS = ((22, 24, 0.35, 1), (42, 24, 0.35, -1), (62, 18, 0.35, 1), (80, 12, 0.35, -1)); MOVE, STOP, FPS = 0.75, 0.55, 10      # elevación, paradas, distancia, sentido
STOPS, az = [], -60.0
for r, (el, n, d, s) in enumerate(RINGS):
    for k in range(n): STOPS.append((az + s * 360.0 * k / n, float(el), d, r))
    az = STOPS[-1][0]
T_SCAN = len(STOPS) * (MOVE + STOP)
UP4 = STOPS[-RINGS[-1][1]][0]


def cam_pose(t, tremor=True):
    k = min(int(t // (MOVE + STOP)), len(STOPS) - 1); u = ease((t - k * (MOVE + STOP) - STOP) / MOVE); a, b_ = STOPS[k], STOPS[min(k + 1, len(STOPS) - 1)]
    az, el, d = (math.radians(a[0] + u * (b_[0] - a[0])), math.radians(a[1] + u * (b_[1] - a[1])), a[2] + u * (b_[2] - a[2]))
    eye = TGT + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]); aim = TGT.copy()
    if tremor: eye = eye + 0.0006 * np.array([math.sin(5.1 * t), math.sin(4.3 * t + 1), math.sin(3.7 * t + 2)]); aim = aim + 0.0008 * np.array([math.sin(4.7 * t + .5), math.sin(3.9 * t + 1.7), 0])
    last = a[3] == 3 or b_[3] == 3; up = -np.array([math.cos(math.radians(UP4)), math.sin(math.radians(UP4)), 0.0]) if last else np.array([0, 0, 1.0])
    return np.array(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, aim)), Gf.Vec3d(*map(float, up))).GetInverse()).T, k


def put_cam(T): cam_op.Set(usd_T(T))


# ---------------------------------------------------------------------------------------------------- lo que ve la D435i
if A.modo == "captura":
    K1 = dict(w=1920, h=1080, fx=1365.21, fy=1364.58, cx=964.48, cy=573.12); s = 1280 / 1920; K2 = dict(w=1280, h=720, fx=K1["fx"] * s, fy=K1["fy"] * s, cx=(K1["cx"] + .5) * s - .5, cy=(K1["cy"] + .5) * s - .5)
    ops = []
    for name, K in (("color", K1), ("prof", K2)):
        c = UsdGeom.Camera.Define(st, f"/World/cam_{name}"); fl = 10.0; c.CreateFocalLengthAttr(fl); c.CreateHorizontalApertureAttr(K["w"] / K["fx"] * fl); c.CreateVerticalApertureAttr(K["h"] / K["fy"] * fl)
        c.CreateHorizontalApertureOffsetAttr((K["w"] / 2 - K["cx"]) / K["fx"] * fl); c.CreateVerticalApertureOffsetAttr((K["cy"] - K["h"] / 2) / K["fy"] * fl); c.CreateClippingRangeAttr(Gf.Vec2f(0.02, 10)); ops.append(UsdGeom.Xformable(c).AddTransformOp())
    a1, a2 = rep.AnnotatorRegistry.get_annotator("rgb"), rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); a1.attach(rep.create.render_product("/World/cam_color", (1920, 1080))); a2.attach(rep.create.render_product("/World/cam_prof", (1280, 720)))
    for p in ("/World/d435i", "/World/hoja", "/World/marco"): show(p, False)

    def save(out, i, rgb, z, seed):
        rng = np.random.default_rng(seed); im = np.clip(rgb.astype(np.float32) + rng.normal(0, 2, rgb.shape).astype(np.float32), 0, 255).astype(np.uint8); cv2.imwrite(f"{out}/color_d435i/{i:04d}.jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
        z = z.astype(np.float64); z[~np.isfinite(z)] = 0; ok = (z > 0.26) & (z < 3); gy, gx = np.gradient(z); edge = cv2.dilate((np.hypot(gx, gy) > 0.004).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0            # como simulate_d435i.py, con la distancia mínima real
        spk = cv2.dilate((rng.random(z.shape) < 0.01 / 9).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; zn = z + rng.normal(0, 1, z.shape) * 0.0003 * (z / 0.28) ** 2
        cv2.imwrite(f"{out}/depth_d435i/{i:04d}.png", np.where(ok & ~spk & ~(edge & (rng.random(z.shape) < 0.7)), np.round(zn * 1e4), 0).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])

    pool = ThreadPoolExecutor(8); W2B = np.diag([1.0, -1.0, -1.0, 1.0])
    for cara in A.caras:
        out = f"{A.out}/cara_{'ab'[cara - 1]}"
        for d in ("color_d435i", "depth_d435i"): os.makedirs(f"{out}/{d}", exist_ok=True)
        Tc = tool_pose(cara - 1.0); cj_op.Set(usd_T(Tc)); piece_op.Set(usd_T(Tc @ T_CJ_A)); Tb = W2B @ Tc; TB = np.eye(4); TB[:3, :3] = np.diag([1., -1., -1.]); TB[2, 3] = -G3
        json.dump({"T_board_conjunto": Tb.tolist(), "T_conjunto_marcador": {"0": T_CJ_A.tolist(), "1": (T_CJ_A @ TB).tolist()}, "volteada": cara == 2}, open(f"{out}/conjunto_gt.json", "w"), indent=1)
        json.dump({"color": K1, "depth": K2}, open(f"{out}/intrinsics.json", "w"), indent=1); P = V @ Tb[:3, :3].T + Tb[:3, 3]
        with open(f"{out}/gt_mesh.ply", "w") as f:
            f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
            f.writelines(f"{a:.7f} {b:.7f} {c:.7f}\n" for a, b, c in P); f.writelines(f"3 {a} {b} {c}\n" for a, b, c in F)
        n = int(T_SCAN * FPS); n = min(n, A.limite) if A.limite else n; poses, jobs, rest0 = [], [], False
        for _ in range(12): app.update()
        ts = [i / FPS for i in range(n)] if not A.quietas else [k * (MOVE + STOP) + d for k in range(len(STOPS)) for d in (0.20, 0.30, 0.80)]
        for i, tt in enumerate(ts):
            T, k = cam_pose(tt); [o.Set(usd_T(T)) for o in ops]; rest = (tt % (MOVE + STOP)) <= STOP
            if rest and not rest0: reset_dlss()
            rest0 = rest; rep.orchestrator.step(rt_subframes=6 if rest else 2, delta_time=0.0)
            jobs.append(pool.submit(save, out, i, np.asarray(a1.get_data())[..., :3].copy(), np.asarray(a2.get_data()).copy(), 1000 * cara + i)); poses.append({"i": i, "t": tt, "T_board_cam": (W2B @ T @ np.diag([1., -1., -1., 1.])).tolist()})
            if len(jobs) > 40: jobs.pop(0).result()
            if i % 100 == 0: print("CUADRO", cara, i, n, flush=True)
        [j.result() for j in jobs]; json.dump(poses, open(f"{out}/poses_gt.json", "w"))
    print("LISTO", flush=True); app.close(); sys.exit()

# ------------------------------------------------------------------------------------------------------ vista desde afuera
VFPS = 20; SEG = []                                      # (nombre, duración s, velocidad del recorrido, desde, texto)
stop = MOVE + STOP; r1, r2, r3 = 24 * stop, 48 * stop, 66 * stop
for s in (("hoja", 5.0, 0, 0, "Hoja 1: trae tres tiras. Se usa SOLO UNA: la que dice el espesor de tu placa (aquí, 3 mm)."),
          ("recortar", 3.0, 0, 0, "Recorta esa tira entera por la línea continua. No separes A de B."),
          ("placa", 3.5, 0, 0, "Pon la placa rígida detrás de A, con su borde de arriba en la primera línea de puntos."),
          ("doblar", 5.5, 0, 0, "Dobla hacia atrás por las dos líneas de puntos: B pasa por encima y queda detrás."),
          ("girar", 6.0, 0, 0, "Así queda: A en una cara, B en la otra y la placa adentro. Pega el papel a la placa."),
          ("pegar", 5.5, 0, 0, "Pega la pieza a un costado de la herramienta, como una banderita. No la muevas hasta terminar."),
          ("inicio", 4.0, 0, 0, "Tablero fijo en la mesa y herramienta sobre un taco, en el centro. Solo se mueve la cámara."),
          ("cara1", 10.4, 1, 0, "Vuelta 1, baja. Avanza unos 8 cm, detente hasta ver TOMADA y vuelve a avanzar."),
          ("cara1", (r1 - 10.4) / 4, 4, 10.4, "Sigue así hasta dar la vuelta completa (video a velocidad x4)."),
          ("cara1", (r2 - r1) / 4, 4, r1, "Vuelta 2: lo mismo, más alto, mirando en diagonal (x4)."),
          ("cara1", (r3 - r2) / 4, 4, r2, "Vuelta 3: más alto todavía (x4)."),
          ("cara1", (T_SCAN - r3) / 3, 3, r3, "Termina con tomas desde arriba (x3). El círculo debe quedar casi todo verde."),
          ("voltear", 6.0, 0, 0, "Aprieta N. Da vuelta la herramienta SIN despegar la pieza y aprieta P para seguir."),
          ("cara2", T_SCAN / 8, 8, 0, "Repite las mismas vueltas con la otra cara (x8). Al terminar, aprieta Q: guarda y sale.")): SEG.append(s)
json.dump({"fps": VFPS, "segmentos": SEG, "paradas": len(STOPS), "duracion_escaneo_s": T_SCAN}, open(f"{A.out}/guion.json", "w"), indent=1, ensure_ascii=False)
c = UsdGeom.Camera.Define(st, "/World/cam_ext"); c.CreateFocalLengthAttr(24.0); c.CreateHorizontalApertureAttr(24.0); c.CreateVerticalApertureAttr(24.0 * 1080 / 1920); c.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20)); ext = UsdGeom.Xformable(c).AddTransformOp()
WX = 1064 if A.recorte else 1920; c.GetHorizontalApertureAttr().Set(24.0 * WX / 1920)
an = rep.AnnotatorRegistry.get_annotator("rgb"); an.attach(rep.create.render_product("/World/cam_ext", (WX, 1080)))
for k in range(len(STOPS)):
    for f_ in (1, 2):
        q = UsdGeom.Sphere.Define(st, f"/World/fotos{f_}/p{k}"); q.CreateRadiusAttr(0.0042); q.AddTranslateOp().Set(Gf.Vec3d(*map(float, cam_pose(k * stop + 0.2, False)[0][:3, 3]))); bind(q, dot); q.MakeInvisible()
SHOWN = {1: 0, 2: 0}


VIEW = {}


def look(eye, tgt, up=(0, 0, 1)):
    VIEW["T"] = np.linalg.inv(np.array(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, tgt)), Gf.Vec3d(*up)).GetInverse()).T); ext.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, tgt)), Gf.Vec3d(*up)).GetInverse())


def dots(face, n):
    while SHOWN[face] < n: show(f"/World/fotos{face}/p{SHOWN[face]}", True); SHOWN[face] += 1
    while SHOWN[face] > n: SHOWN[face] -= 1; show(f"/World/fotos{face}/p{SHOWN[face]}", False)


FLAT = T_of(np.eye(3), (sx, sy - (L + G3) / 2, -0.0030)); PH = math.radians(62); STAND = T_of(np.array([[1, 0, 0], [0, math.cos(PH), -math.sin(PH)], [0, math.sin(PH), math.cos(PH)]]), (HX, HY - 0.10, 0.060))
E_FAR, E_NEAR, E_SCAN = ((HX, HY - 0.30, 0.42), (HX, HY - 0.03, 0.0)), ((HX + 0.05, HY - 0.335, 0.165), (HX, HY - 0.09, 0.072)), ((CX + 0.62, CY - 0.98, 0.74), (CX, CY, 0.13))
E_FOLD = ((HX + 0.045, HY - 0.285, 0.135), (HX, HY - 0.100, 0.060))
E_TOOL = ((CX + 0.10, CY - 0.36, 0.34), (CX, CY + 0.01, 0.045)); mix = lambda a, b, u: tuple(np.array(a[i]) * (1 - u) + np.array(b[i]) * u for i in (0, 1))


def blend(Ta, Tb, u):
    """Entre dos poses: traslación lineal y giro por el eje de la rotación relativa."""
    r = cv2.Rodrigues(Ta[:3, :3].T @ Tb[:3, :3])[0]; return T_of(Ta[:3, :3] @ cv2.Rodrigues(r * u)[0], Ta[:3, 3] * (1 - u) + Tb[:3, 3] * u)


def frame(seg, u, t0):
    """Coloca todo para la fracción u del segmento."""
    name, dur, vel, start, _ = seg; paper = name in ("hoja", "recortar", "placa", "doblar", "girar")
    show("/World/hoja", name in ("hoja", "recortar")); show("/World/marco", name == "hoja" and u > 0.35); show("/World/d435i", name in ("inicio", "cara1", "voltear", "cara2")); show("/World/pieza", name != "hoja" or u > 0.99)
    show("/World/d435i/haz", name in ("inicio", "cara1", "voltear", "cara2")); show("/World/pieza/placa", name not in ("hoja", "recortar")); T1 = tool_pose(0.0); cj_op.Set(usd_T(T1)); fold(90, 90); plate_op.Set(Gf.Vec3d(0, 0, -G3 / 2)); a1 = T1 @ T_CJ_A
    if paper: look(*(E_FAR if name == "hoja" else mix(E_FAR, E_NEAR, ease(u)) if name == "recortar" else mix(E_NEAR, E_FOLD, ease((u - .75) * 4)) if name == "doblar" else E_FOLD if name == "girar" else E_NEAR)); dots(1, 0); dots(2, 0)
    if name in ("hoja", "recortar", "placa"): fold(0, 0)
    if name == "hoja": piece_op.Set(usd_T(FLAT))
    elif name == "recortar": piece_op.Set(usd_T(blend(FLAT, STAND, ease(u * 1.1))))
    elif name == "placa": piece_op.Set(usd_T(STAND)); e = 1 - ease(u * 1.25); plate_op.Set(Gf.Vec3d(0.085 * e, 0.0, -G3 / 2 - 0.0003 - 0.020 * min(1.0, 3 * e)))
    elif name == "doblar": piece_op.Set(usd_T(STAND @ T_of(roty(math.radians(-38) * ease(u * 4)), (0, 0, 0)))); fold(90 * ease((u - .22) / .33), 90 * ease((u - .55) / .33))
    elif name == "girar": piece_op.Set(usd_T(STAND @ T_of(np.eye(3), (0, 0, -G3 / 2)) @ T_of(roty(math.radians(-38) + 2 * math.pi * ease(u)), (0, 0, 0)) @ T_of(np.eye(3), (0, 0, G3 / 2))))
    elif name == "pegar": up = a1.copy(); up[:3, 3] += np.array([-0.05, 0.12, 0.14]); piece_op.Set(usd_T(blend(up @ T_of(rotx(0.6), (0, 0, 0)), a1, ease((u - .15) / .5)))); look(*E_TOOL)
    else:
        look(*(mix(E_TOOL, E_SCAN, ease(u * 1.3)) if name == "inicio" else E_SCAN)); Tt = tool_pose(1.0 if name == "cara2" else ease((u - .25) / .6) if name == "voltear" else 0.0); cj_op.Set(usd_T(Tt)); piece_op.Set(usd_T(Tt @ T_CJ_A))
        if name == "inicio": t = 0.0
        elif name == "voltear": t = T_SCAN - 0.01
        else: t = min(start + u * dur * vel, T_SCAN - 0.01)
        T, k = cam_pose(t, vel == 1)
        if name == "voltear": back = T.copy(); back[:3, 3] += np.array([-0.16, 0.10, 0.10]); T = blend(T, back, ease(u * 4)) if u < .5 else blend(back, cam_pose(0.0, False)[0], ease((u - .5) * 2))
        put_cam(T); n = 0 if name == "inicio" else k + (1 if t - k * stop >= 0.2 else 0); dots(1, 0 if name == "cara2" else len(STOPS) if name == "voltear" and u < .5 else 0 if name == "voltear" else n); dots(2, n if name == "cara2" else 0)


def letters():
    """{letra: [x, y]} en píxeles, junto al borde izquierdo de cada lado de la pieza que mira a la cámara."""
    Tp, out = np.array(piece_op.Get()).T, {}
    for k in ("A", "B"):
        P = np.array(STRIP[k].GetPointsAttr().Get(), float) @ Tp[:3, :3].T + Tp[:3, 3]; q = P @ VIEW["T"][:3, :3].T + VIEW["T"][:3, 3]; uv = np.array([960, 540]) + 1920 * q[:, :2] / -q[:, 2:] * [1, -1]
        a = uv[1] - uv[0]; b_ = uv[3] - uv[0]; area = a[0] * b_[1] - a[1] * b_[0]                      # con y hacia abajo, negativa = de frente
        if area < -1500: out[k] = (uv.mean(0) + np.array([-(np.ptp(uv[:, 0]) / 2 + 60), 0])).round(1).tolist()
    return out


ends = np.cumsum([s[1] for s in SEG]); TOTAL = float(ends[-1]); print("DURACION", round(TOTAL, 1), flush=True)
times = list(A.tiempos) if A.modo == "prueba" else [j / VFPS for j in range(int(A.desde * VFPS), int(min(A.hasta, TOTAL) * VFPS))]
pool = ThreadPoolExecutor(4); jobs, prev, LET = [], None, {}
for _ in range(15): app.update()
for j, tv in enumerate(times):
    i = min(int(np.searchsorted(ends, tv, side="right")), len(SEG) - 1); u = (tv - (ends[i] - SEG[i][1])) / SEG[i][1]; frame(SEG[i], float(u), tv); cut = prev is None or A.modo == "prueba" or (SEG[prev][0], SEG[i][0]) in (("girar", "pegar"),)
    if cut: reset_dlss(6)
    prev = i; rep.orchestrator.step(rt_subframes=12 if cut else 2, delta_time=0.0); im = np.asarray(an.get_data())[..., :3].copy()
    jobs.append(pool.submit(cv2.imwrite, f"{A.out}/ext_{int(round(tv * VFPS)):05d}.jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]))
    if SEG[i][0] in ("recortar", "placa", "doblar", "girar") or (SEG[i][0] == "hoja" and u > 0.99): LET[int(round(tv * VFPS))] = letters()
    if j % 200 == 0: print("VIDEO", j, len(times), flush=True)
[j.result() for j in jobs]; json.dump(LET, open(f"{A.out}/letras_{int(A.desde):03d}.json", "w")); print("LISTO", flush=True); app.close()
