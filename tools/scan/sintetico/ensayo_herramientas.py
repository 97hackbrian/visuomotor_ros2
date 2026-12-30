"""Captura simulada del escaneo de herramientas que no son planas (Isaac Sim 6.0, sin ventana): rociador y recolector.

Las herramientas se arman con formas simples (cilindros, conos y cajas), sin fotos ni modelos bajados. El tablero y la pieza de unión
llevan las texturas de las hojas que se imprimen (las de ``texturas_video.py``), y el recorrido de la cámara es el de
``video_escaneo.py``: 78 paradas en vueltas a 22°, 42°, 62° y 80°, con tres cuadros por parada.

    ./python.sh ensayo_herramientas.py <rociador|recolector> <texturas> <salida> [--caras 1 2]

Cada cara deja ``<salida>/cara_<a|b>/`` con color, profundidad de la D435i simulada, ``poses_gt.json``, ``intrinsics.json``,
``conjunto_gt.json`` y ``gt_mesh.ply`` (la malla exacta en el marco del tablero), como ``video_escaneo.py``.

* Rociador: botella de 13 cm de diámetro y 19 de alto, cabeza negra, pico hacia -x y mango hacia +x. Cara 1 parado y sin taco, con la
  pieza como aleta en el costado de la botella, bajo el pico. Cara 2 acostado y sin taco (solo agrega la base).
* Recolector: canasta calada de 18 x 12 x 12 cm con un tubo de 8 cm en la base (26 cm en total). Acostado sobre el taco, dos caras,
  con la pieza como aleta en el costado de la canasta.
"""
import argparse, json, math, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("herramienta", choices=("rociador", "recolector")); ap.add_argument("tex"); ap.add_argument("out")
ap.add_argument("--caras", type=int, nargs="*", default=(1, 2)); ap.add_argument("--limite", type=int, default=0)
A = ap.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "width": 1920, "height": 1080})
sys.path += ["/isaac-sim/exts/omni.pip.compute/pip_prebundle"]
from concurrent.futures import ThreadPoolExecutor
import carb, cv2, numpy as np, omni.usd
import omni.replicator.core as rep
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt
S = carb.settings.get_settings()
S.set("/rtx/dlss/frameGeneration", False); S.set("/rtx/post/tonemap/op", 1); S.set("/omni/replicator/captureOnPlay", False)
os.makedirs(A.out, exist_ok=True)


def reset_dlss(n=3):
    S.set("/rtx-transient/post/dlss/forceParamReset", True)
    for _ in range(n): app.update()
    S.set("/rtx-transient/post/dlss/forceParamReset", False)


ctx = omni.usd.get_context(); ctx.new_stage(); st = ctx.get_stage(); UsdGeom.SetStageUpAxis(st, "Z"); UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdGeom.Xform.Define(st, "/World"); UsdGeom.Scope.Define(st, "/World/Mat")
v3 = lambda p: Gf.Vec3f(*map(float, p))


def mat(name, rgb=None, tex=None, rough=0.85, metal=0.0):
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
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface"); return m


def bind(prim, m): UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(m)


def quad(path, pts, uv, m):
    q = UsdGeom.Mesh.Define(st, path); q.CreatePointsAttr([v3(p) for p in pts]); q.CreateFaceVertexCountsAttr([4]); q.CreateFaceVertexIndicesAttr([0, 1, 2, 3]); q.CreateSubdivisionSchemeAttr("none")
    u0, v0, u1, v1 = uv; pv = UsdGeom.PrimvarsAPI(q).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set([Gf.Vec2f(u0, v0), Gf.Vec2f(u1, v0), Gf.Vec2f(u1, v1), Gf.Vec2f(u0, v1)]); q.CreateDoubleSidedAttr(True); bind(q, m); return q


def cube(path, center, size, m):
    c = UsdGeom.Cube.Define(st, path); c.CreateSizeAttr(1.0); x = UsdGeom.Xformable(c); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, center))); x.AddScaleOp().Set(v3(size)); bind(c, m); return c


def usd_T(T): return Gf.Matrix4d(*np.asarray(T, float).T.flatten().tolist())


def T_of(R3, p): T = np.eye(4); T[:3, :3] = R3; T[:3, 3] = p; return T


rotx = lambda a: np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
rotz = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])

# ------------------------------------------------------------------------------------------------------------------ escena
CX, CY, TACO = 0.162, -0.126, 0.04                       # centro del patrón; mundo: x = X_tablero, y = -Y, z = -Z
cube("/World/mesa", (0.0, 0.6, -0.0245), (5.0, 3.4, 0.04), mat("mesa", (0.42, 0.31, 0.21), rough=0.7))
cube("/World/base", (0.162, -0.134, -0.0025), (0.420, 0.297, 0.004), mat("base", (0.55, 0.45, 0.33)))
quad("/World/tablero", ((-0.048, -0.2825, 0), (0.372, -0.2825, 0), (0.372, 0.0145, 0), (-0.048, 0.0145, 0)), (0, 0, 1, 1), mat("tablero", tex=f"{A.tex}/tablero_a3.png", rough=0.9))
taco = cube("/World/taco", (CX, CY, TACO / 2), (0.035, 0.035, TACO), mat("taco", (0.30, 0.25, 0.20)))


# ------------------------------------------------------------------------------------------------------------ herramienta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from herramientas_simples import G3, L_PIEZA as L_, escribir_ply, herramienta, malla_exacta  # noqa: E402
H_ = herramienta(A.herramienta); PARTS0 = H_["partes"]; T_CJ_A = H_["T_CJ_A"]; POSES = H_["poses"]; AIM = H_["mira"]; DIST = H_["dist"]; USE_TACO = H_["taco"]
MATS = {"verde": mat("verde", (0.10, 0.42, 0.16), rough=0.45), "negro": mat("negro", (0.03, 0.03, 0.035), rough=0.5),
        "gris": mat("gris", (0.62, 0.63, 0.60), rough=0.4, metal=0.3), "naranja": mat("naranja", (0.85, 0.42, 0.08), rough=0.55)}
PARTS = [(pa.nombre, (pa.V, pa.F), MATS[pa.color]) for pa in PARTS0]
VG, FG = malla_exacta(PARTS0)                            # lo que se puede ver (sin las tapas internas)
cj = UsdGeom.Xform.Define(st, "/World/conjunto"); cj_op = UsdGeom.Xformable(cj).AddTransformOp(); Vs, Fs, off = [], [], 0
for name, (V, F), m in PARTS:
    q = UsdGeom.Mesh.Define(st, f"/World/conjunto/{name}"); q.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V.astype(np.float32))); q.CreateFaceVertexCountsAttr([3] * len(F))
    q.CreateFaceVertexIndicesAttr(F.flatten().tolist()); q.CreateSubdivisionSchemeAttr("none"); bind(q, m); Vs.append(V); Fs.append(F + off); off += len(V)
V, F = np.vstack(Vs), np.vstack(Fs)
print("HERRAMIENTA (mm)", np.round(1000 * np.ptp(V, 0), 1).tolist(), flush=True)
# pieza de unión: la tira de 3 mm doblada sobre la placa (como video_escaneo.py). Marco = marcador A (x derecha, y arriba, z afuera)
piece = UsdGeom.Xform.Define(st, "/World/pieza"); piece_op = UsdGeom.Xformable(piece).AddTransformOp()
mt = mat("tira", tex=f"{A.tex}/tira_3mm.png", rough=0.9); H = 2 * L_ + G3
y, z, a = -L_ / 2, 0.0, 0.0
for k, (n, turn, v0, v1) in enumerate((("A", 0.0, 0, L_ / H), ("lomo", 90.0, L_ / H, (L_ + G3) / H), ("B", 90.0, (L_ + G3) / H, 1))):
    ln = G3 if n == "lomo" else L_; a += math.radians(turn); dy, dz = math.cos(a), -math.sin(a); p0, p1 = (y, z), (y + ln * dy, z + ln * dz)
    quad(f"/World/pieza/{n}", [(-L_ / 2, *p0), (L_ / 2, *p0), (L_ / 2, *p1), (-L_ / 2, *p1)], (0, v0, 1, v1), mt); y, z = p1
cube("/World/pieza/placa", (0, 0, -G3 / 2), (L_, L_, G3 - 0.0003), mat("placa", (0.10, 0.35, 0.62), rough=0.35))
UsdLux.DomeLight.Define(st, "/World/cielo").CreateIntensityAttr(520)
for i, (x, y_) in enumerate(((0.7, 0.5), (-0.6, -0.8))):
    l = UsdLux.RectLight.Define(st, f"/World/lampara{i}"); l.CreateIntensityAttr(5200); l.CreateWidthAttr(0.6); l.CreateHeightAttr(0.6)
    UsdGeom.Xformable(l).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(CX + x, CY + y_, 1.1), Gf.Vec3d(CX - 0.1, CY, 0), Gf.Vec3d(0, 0, 1)).GetInverse())

# ---------------------------------------------------------------------------------------------------------- recorrido
ease = lambda u: (lambda u: u ** 3 * (10 + u * (-15 + 6 * u)))(min(1.0, max(0.0, u)))
RINGS = ((22, 24, 1), (42, 24, -1), (62, 18, 1), (80, 12, -1)); MOVE, STOP = 0.75, 0.55
STOPS, az = [], -60.0
for r, (el, n, s) in enumerate(RINGS):
    for k in range(n): STOPS.append((az + s * 360.0 * k / n, float(el), r))
    az = STOPS[-1][0]
UP4 = STOPS[-RINGS[-1][1]][0]


def cam_pose(t, tgt):
    k = min(int(t // (MOVE + STOP)), len(STOPS) - 1); u = ease((t - k * (MOVE + STOP) - STOP) / MOVE); a, b_ = STOPS[k], STOPS[min(k + 1, len(STOPS) - 1)]
    az, el = math.radians(a[0] + u * (b_[0] - a[0])), math.radians(a[1] + u * (b_[1] - a[1]))
    eye = tgt + DIST * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    eye = eye + 0.0006 * np.array([math.sin(5.1 * t), math.sin(4.3 * t + 1), math.sin(3.7 * t + 2)]); aim = tgt + 0.0008 * np.array([math.sin(4.7 * t + .5), math.sin(3.9 * t + 1.7), 0])
    last = a[2] == 3 or b_[2] == 3; up = -np.array([math.cos(math.radians(UP4)), math.sin(math.radians(UP4)), 0.0]) if last else np.array([0, 0, 1.0])
    return np.array(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, aim)), Gf.Vec3d(*map(float, up))).GetInverse()).T


K1 = dict(w=1920, h=1080, fx=1365.21, fy=1364.58, cx=964.48, cy=573.12); s = 1280 / 1920; K2 = dict(w=1280, h=720, fx=K1["fx"] * s, fy=K1["fy"] * s, cx=(K1["cx"] + .5) * s - .5, cy=(K1["cy"] + .5) * s - .5)
ops = []
for name, K in (("color", K1), ("prof", K2)):
    c = UsdGeom.Camera.Define(st, f"/World/cam_{name}"); fl = 10.0; c.CreateFocalLengthAttr(fl); c.CreateHorizontalApertureAttr(K["w"] / K["fx"] * fl); c.CreateVerticalApertureAttr(K["h"] / K["fy"] * fl)
    c.CreateHorizontalApertureOffsetAttr((K["w"] / 2 - K["cx"]) / K["fx"] * fl); c.CreateVerticalApertureOffsetAttr((K["cy"] - K["h"] / 2) / K["fy"] * fl); c.CreateClippingRangeAttr(Gf.Vec2f(0.02, 10)); ops.append(UsdGeom.Xformable(c).AddTransformOp())
a1, a2 = rep.AnnotatorRegistry.get_annotator("rgb"), rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"); a1.attach(rep.create.render_product("/World/cam_color", (1920, 1080))); a2.attach(rep.create.render_product("/World/cam_prof", (1280, 720)))


def save(out, i, rgb, z, seed):
    """Como video_escaneo.py: ruido de color, profundidad desde 0,26 m, bordes perdidos, motas y ruido que crece con z²."""
    rng = np.random.default_rng(seed); im = np.clip(rgb.astype(np.float32) + rng.normal(0, 2, rgb.shape).astype(np.float32), 0, 255).astype(np.uint8); cv2.imwrite(f"{out}/color_d435i/{i:04d}.jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
    z = z.astype(np.float64); z[~np.isfinite(z)] = 0; ok = (z > 0.26) & (z < 3); gy, gx = np.gradient(z); edge = cv2.dilate((np.hypot(gx, gy) > 0.004).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    spk = cv2.dilate((rng.random(z.shape) < 0.01 / 9).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; zn = z + rng.normal(0, 1, z.shape) * 0.0003 * (z / 0.28) ** 2
    cv2.imwrite(f"{out}/depth_d435i/{i:04d}.png", np.where(ok & ~spk & ~(edge & (rng.random(z.shape) < 0.7)), np.round(zn * 1e4), 0).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])


pool = ThreadPoolExecutor(8); W2B = np.diag([1.0, -1.0, -1.0, 1.0])
for cara in A.caras:
    out = f"{A.out}/cara_{'ab'[cara - 1]}"
    for d in ("color_d435i", "depth_d435i"): os.makedirs(f"{out}/{d}", exist_ok=True)
    Tc = POSES[cara]; cj_op.Set(usd_T(Tc)); piece_op.Set(usd_T(Tc @ T_CJ_A)); UsdGeom.Imageable(taco.GetPrim()).MakeVisible() if USE_TACO[cara] else UsdGeom.Imageable(taco.GetPrim()).MakeInvisible()
    Tb = W2B @ Tc; TB = np.eye(4); TB[:3, :3] = np.diag([1., -1., -1.]); TB[2, 3] = -G3
    json.dump({"T_board_conjunto": Tb.tolist(), "T_conjunto_marcador": {"0": T_CJ_A.tolist(), "1": (T_CJ_A @ TB).tolist()}, "volteada": cara == 2, "herramienta": A.herramienta}, open(f"{out}/conjunto_gt.json", "w"), indent=1)
    json.dump({"color": K1, "depth": K2}, open(f"{out}/intrinsics.json", "w"), indent=1)
    escribir_ply(f"{out}/gt_mesh.ply", VG @ Tb[:3, :3].T + Tb[:3, 3], FG)
    tgt = np.array([CX, CY, AIM[cara]]); poses, jobs, rest0 = [], [], False
    for _ in range(12): app.update()
    ts = [k * (MOVE + STOP) + d for k in range(len(STOPS)) for d in (0.20, 0.30, 0.80)]
    ts = ts[:A.limite] if A.limite else ts
    for i, tt in enumerate(ts):
        T = cam_pose(tt, tgt); [o.Set(usd_T(T)) for o in ops]; rest = (tt % (MOVE + STOP)) <= STOP
        if rest and not rest0: reset_dlss()
        rest0 = rest; rep.orchestrator.step(rt_subframes=6 if rest else 2, delta_time=0.0)
        jobs.append(pool.submit(save, out, i, np.asarray(a1.get_data())[..., :3].copy(), np.asarray(a2.get_data()).copy(), 1000 * cara + i)); poses.append({"i": i, "t": tt, "T_board_cam": (W2B @ T @ np.diag([1., -1., -1., 1.])).tolist()})
        if len(jobs) > 40: jobs.pop(0).result()
        if i % 60 == 0: print("CUADRO", cara, i, len(ts), flush=True)
    [j.result() for j in jobs]; json.dump(poses, open(f"{out}/poses_gt.json", "w"))
print("LISTO", flush=True); app.close()
