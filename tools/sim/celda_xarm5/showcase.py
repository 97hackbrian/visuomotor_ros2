#!/usr/bin/env python3
"""Pictures and videos of the simulated cell for people to look at: every scene, every tool and the expert at work. It records no demonstrations.

    ./python.sh showcase.py WORLD.usda positions.json OUT --part cases|demos|scenes|tools|clearance [--only name,name] [--instance 0]          # inside Isaac, without ROS (showcase.sh does it all)
Writes ``images/*.jpg`` and ``frames/<video>/NNNN.jpg`` (20 per second of simulation). The views from outside show the user's own mount: they never go to git.
"""
import argparse
import json
import math
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("positions", help="of an evaluation: places where each tool can be reached")
ap.add_argument("out", type=Path)
ap.add_argument("--part", required=True, choices=["cases", "demos", "scenes", "tools", "clearance"])
ap.add_argument("--only", default="")
ap.add_argument("--instance", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, str(HERE))
from celda_sesion import abrir  # noqa: E402

c = abrir(a.world, str(HERE / "grabacion_params.yaml"), [str(HERE / "xarm5_real_params.yaml"), str(HERE / "xarm5_wrist_v2_params.yaml")], instancia=a.instance)
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402

E, P, G = c.E, c.P, c.G
stage = omni.usd.get_context().get_stage()
session = lambda: Usd.EditContext(stage, stage.GetSessionLayer())  # noqa: E731
BASE = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/xarm5")).ExtractTranslation())
CLEAR = {"aruco": ["uncovered", "uncovered"]}
CALM = {**CLEAR, "leaves_on_tool": "none", "wind": "light", "dust": "absent", "branch": "absent", "passerby": "absent"}
OVERCAST = {k: v for k, v in CALM.items() if k != "passerby"}                  # without sun there is no shadow of whoever walks by
TITLES = {"pruning_shears": "pruning shears", "fruit_shears": "fruit shears", "fruit_picker": "fruit picker", "sprayer": "sprayer", "sickle": "sickle"}
# The expert with each tool, and between them all the lights
DEMOS = {
    "expert_demo_pruning_shears_real_table": ("pruning_shears", "real_table", 0.0, {"lighting": "normal", **CLEAR}, "real table"),
    "expert_demo_fruit_shears_outdoor_full_sun": ("fruit_shears", "outdoor", 0.0, {**CALM, "lighting": "full_sun"}, "outdoor, full sun"),
    "expert_demo_fruit_picker_outdoor_leaf_shadow": ("fruit_picker", "outdoor", 0.0, {**CALM, "lighting": "leaf_shadow"}, "outdoor, shadow of leaves"),
    "expert_demo_sprayer_outdoor_sun_and_clouds": ("sprayer", "outdoor", 0.0, {**CALM, "lighting": "sun_and_clouds"}, "outdoor, sun and passing clouds"),
    "expert_demo_sickle_outdoor_low_sun": ("sickle", "outdoor", 0.104, {**CALM, "lighting": "low_sun"}, "outdoor, low sun, raised table"),
    "expert_demo_pruning_shears_outdoor_overcast": ("pruning_shears", "outdoor", 0.104, {**OVERCAST, "lighting": "overcast", "wind": "strong", "branch": "present"}, "outdoor, overcast, strong wind, raised table"),
}
COVER = lambda state, kind, **k: {**CALM, "lighting": "full_sun", "aruco": ["uncovered", state], "aruco_cover": [None, kind], **k}  # noqa: E731
SCENES = {
    "scene_real_table": ("pruning_shears", "real_table", 0.0, {"lighting": "normal", **CLEAR}, "Real table"),
    "scene_real_table_raised": ("fruit_picker", "real_table", 0.104, {"lighting": "normal", **CLEAR}, "Real table, raised 10.4 cm"),
    "scene_outdoor_full_sun": ("fruit_shears", "outdoor", 0.0, {**CALM, "lighting": "full_sun"}, "Outdoor: full sun"),
    "scene_outdoor_sun_and_clouds": ("sprayer", "outdoor", 0.0, {**CALM, "lighting": "sun_and_clouds"}, "Outdoor: sun and passing clouds"),
    "scene_outdoor_leaf_shadow": ("fruit_picker", "outdoor", 0.0, {**CALM, "lighting": "leaf_shadow"}, "Outdoor: shadow of leaves"),
    "scene_outdoor_low_sun": ("sickle", "outdoor", 0.0, {**CALM, "lighting": "low_sun"}, "Outdoor: low sun"),
    "scene_outdoor_overcast": ("pruning_shears", "outdoor", 0.0, {**OVERCAST, "lighting": "overcast"}, "Outdoor: overcast"),
    "variation_raised_table": ("sickle", "real_table", 0.104, {"lighting": "normal", **CLEAR}, "Variation: table raised 10.4 cm"),
    "variation_marker_partly_covered_by_cloth": ("fruit_shears", "outdoor", 0.0, COVER("partial", "cloth"), "Variation: marker partly covered by a cloth"),
    "variation_marker_fully_covered_by_cloth": ("fruit_shears", "outdoor", 0.0, COVER("covered", "cloth"), "Variation: marker fully covered by a cloth"),
    "variation_marker_partly_covered_by_paper": ("sprayer", "outdoor", 0.0, COVER("partial", "paper"), "Variation: marker partly covered by paper"),
    "variation_marker_covered_by_leaves": ("fruit_shears", "outdoor", 0.0, COVER("covered", "leaves"), "Variation: marker covered by leaves"),
    "variation_leaves_on_the_tool": ("sickle", "outdoor", 0.0, {**CALM, "lighting": "full_sun", "leaves_on_tool": "several"}, "Variation: leaves on the tool"),
    "variation_branch_and_strong_wind": ("fruit_picker", "outdoor", 0.0, {**CALM, "lighting": "full_sun", "wind": "strong", "branch": "present"}, "Variation: branch in view and strong wind"),
    "variation_dust_in_the_air": ("sprayer", "outdoor", 0.0, {**CALM, "lighting": "low_sun", "dust": "present"}, "Variation: dust in the air"),
    "variation_shadow_of_a_passerby": ("pruning_shears", "outdoor", 0.0, {**CALM, "lighting": "full_sun", "passerby": "present"}, "Variation: shadow of somebody walking by"),
}


PARTS = {"link_base": "base", "link1": "shoulder", "link2": "upper arm", "link3": "forearm", "link4": "wrist", "link5": "flange", "camera_mount": "camera mount"}
MINIMUM = 1000 * c.bridge.ik.min_distance
# The worst of the old evaluation with the sickle (v9_b, trial 106): the blades point back toward the robot, and the mount went by the forearm at 8 mm
TIGHT = {"seed": 800106, "scene": "real_table", "conditions": {"lighting": "normal", **CLEAR}, "tool": "sickle"}
TIGHT_PLACE = {"xy": [0.5574, 0.047], "yaw": -118.82, "raise_m": 0.104, "rest_pose": 0}


def linear(x):
    s = x[..., :3].astype(np.float32) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


class View:
    """A camera outside, exposed like the one on the wrist: its exposure and white balance settle before the picture, and stay there."""

    def __init__(self, name, size, fov):
        self.size, self.gain, self.half, self.seen = size, np.ones(3), math.radians(fov) / 2, np.eye(4)
        with session():
            cam = UsdGeom.Camera.Define(stage, f"/World/CamarasFotos/{name}")
            wide = 20.0 * math.tan(math.radians(fov) / 2)
            cam.CreateFocalLengthAttr(10.0)
            cam.CreateHorizontalApertureAttr(wide)
            cam.CreateVerticalApertureAttr(wide * size[1] / size[0])
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 200.0))
            for at in stage.GetPrimAtPath(c.ENV.c["camera"]).GetAttributes():
                if at.GetName().startswith("exposure") and at.Get() is not None:
                    cam.GetPrim().CreateAttribute(at.GetName(), at.GetTypeName()).Set(at.Get())
            self.pose = UsdGeom.Xformable(cam).AddTransformOp()
        self.time, self.rgb = cam.GetPrim().GetAttribute("exposure:time"), rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach(rep.create.render_product(str(cam.GetPath()), size))

    def look(self, eye, target):
        """From ``eye`` to ``target``, in the frame of the robot's base (m)."""
        M = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, np.asarray(eye) + BASE)), Gf.Vec3d(*map(float, np.asarray(target) + BASE)), Gf.Vec3d(0, 0, 1))
        self.seen = np.array(M)                                               # world to camera: what the last picture was taken with comes one or two frames later
        with session():
            self.pose.Set(M.GetInverse())

    def project(self, p):
        """Pixel of a point of the robot's base frame."""
        x, y, z, _ = np.r_[np.asarray(p, float) + BASE, 1.0] @ self.seen
        f = self.size[0] / (2 * math.tan(self.half))
        return int(self.size[0] / 2 - f * x / z), int(self.size[1] / 2 + f * y / z)

    def settle(self, light):
        """One step of the automatic exposure, and the white balance of what it sees now."""
        x = linear(np.asarray(self.rgb.get_data())[4::16, 4::16]).reshape(-1, 3)
        y = x @ [0.2126, 0.7152, 0.0722]
        with session():
            self.time.Set(float(np.clip(self.time.Get() * (light / max(float(y.mean()), 1e-4)) ** 0.75, 1e-6, 5.0)))
        pale = (y > 0.12) & (y < 0.92) & (x.max(1) - x.min(1) < 0.45 * x.max(1))
        if pale.sum() > 100:
            m = x[pale].mean(0)
            self.gain = np.clip(m[1] / np.maximum(m, 1e-4), 0.6, 1.7)

    def read(self):
        """The picture with its white balance, as a table of 256 values per colour: 50 times faster than pixel by pixel."""
        x = linear(np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, 1)) * self.gain
        table = (255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.clip(x, 1e-6, None) ** (1 / 2.4) - 0.055)).clip(0, 255).astype(np.uint8)
        return cv2.LUT(np.ascontiguousarray(np.asarray(self.rgb.get_data())[..., :3]), table[None])


def text(im, s, at, size=0.9, color=(255, 255, 255), back=None):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, size, 1)
    if back is not None:
        cv2.rectangle(im, (at[0] - 10, at[1] - h - 10), (at[0] + w + 10, at[1] + 12), back, -1)
    cv2.putText(im, s, at, cv2.FONT_HERSHEY_DUPLEX, size, color, 1, cv2.LINE_AA)


REACHES = {"camera mount": c.bridge.ik.model.parts["camera_mount"][c.bridge.ik.model.parts["camera_mount"][:, 0] > 0.055], "camera": c.bridge.ik.model.parts["camera"]}


def near_itself(q=None):
    """How far the end of the mount that holds the camera is from the arm: distance (mm, up to 100), between what, and the two points in the frame of the base. The plate that goes around the flange is left out: it is always
    29 mm from the wrist, whatever the arm does."""
    M, q, best = c.bridge.ik.model, c.S["q"][c.arm].tolist() if q is None else list(q), None
    T = M.arm.between(q)
    for link in ("link3", "link4"):
        i = M.link[link]
        for name, P in REACHES.items():
            X = P @ T[i, 5][:3, :3].T + T[i, 5][:3, 3]
            d = M._value(M.fields[link], X)
            k = int(d.argmin())
            if best is None or d[k] < best[0]:
                best = float(d[k]), name, link, X[k], i
    d, name, link, x, i = best
    n = M._value(M.fields[link], x[None], True)[1][0]
    other, B = x - n / max(np.linalg.norm(n), 1e-9) * d, T[0, i]
    part = "camera_mount" if name == "camera mount" else "camera"
    return 1000 * (d - M.error.get((link, part), 0.0005)), f"{name} - {PARTS[link]}", B[:3, :3] @ x + B[:3, 3], B[:3, :3] @ other + B[:3, 3]


def tone(mm):
    return (235, 70, 60) if mm < MINIMUM else (250, 190, 60) if mm < MINIMUM + 3 else (90, 200, 110)


def gauge(im, at, width, mm, who, size=0.7):
    """The distance as a bar from 0 to 100 mm, with the minimum marked, and next to it in words."""
    x, y = at
    cv2.rectangle(im, (x, y), (x + width, y + 18), (70, 70, 70), -1)
    cv2.rectangle(im, (x, y), (x + int(width * min(mm, 100) / 100), y + 18), tone(mm), -1)
    m = x + int(width * MINIMUM / 100)
    cv2.line(im, (m, y - 6), (m, y + 24), (255, 255, 255), 2)
    text(im, f"{'over 95' if mm > 95 else f'{mm:.0f}'} mm  {who}   (minimum allowed: {MINIMUM:.0f})", (x + width + 24, y + 18), size, tone(mm))


def board(title, main, top=None, bottom=None, phase="", itself=None, names=("The whole robot", "Wrist camera (what the model sees)")):
    """One picture: ``main`` large on the left; two small ones on the right. ``itself``: how close the arm is to itself (near_itself), as a bar in the heading."""
    h, head = main.shape[0], 72 if itself is None else 124
    im = np.full((h + head, main.shape[1] + 8 + 640, 3), 24, np.uint8)
    im[head:, :main.shape[1]] = main
    for k, (v, name) in enumerate(((top, names[0]), (bottom, names[1]))):
        y = head + k * (h // 2 + 4)
        im[y:y + h // 2 - 4, main.shape[1] + 8:] = cv2.resize(v, (640, h // 2 - 4), interpolation=cv2.INTER_AREA)
        text(im, name, (main.shape[1] + 22, y + 30), 0.62, back=(24, 24, 24))
    text(im, title, (20, 47), 1.05)
    if itself is not None:
        gauge(im, (20, 88), 620, itself[0], "between " + itself[1], 0.66)
    if phase:
        text(im, phase, (24, im.shape[0] - 26), 0.95, back=(24, 24, 24))
    return im


def save(path, im):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])


TRIALS = json.load(open(a.positions))["trials"]


def request(tool, scene, raise_m, conditions, seed):
    """That scene with the tool in one of the evaluation's places: the closest to the centre where everything that is asked for fits."""
    L = sorted((x["request"] for x in TRIALS if x["request"]["tool"] == tool), key=lambda q: math.dist(q["xy"], (0.53, 0.0)))
    for q in L:
        r = {**q, "scene": scene, "raise_m": raise_m, "conditions": conditions, "seed": seed}
        if c.bridge.reachable(E.meta(c.prever(r))) and not c.no_cabe(r):
            return r
    raise RuntimeError(f"no place for {tool} with {conditions}")


def set_up(q, views, frames=54):
    c.CAM.grabar = None
    c.colocar_brazo(c.bridge.home)
    c.pedir_ambiente(q)
    light = c.CAM.objetivo0 * c.ENV.ep.target
    p = c.sujecion()[0]
    tall = 1.35 if q["tool"] == "sprayer" else 1.0
    views[0].look([1.98, -1.52, 1.02], [0.43, -0.02, 0.27])
    views[1].look(p + tall * np.array([0.30, -0.42, 0.27]), p + [0.0, 0, 0.02])
    for k in range(frames):
        c.cuadro()
        if 6 < k < frames - 8 and k % 3 == 0:
            views[0].settle(0.62 * light)                                      # there is more dark ground in this one: the table would burn out
            views[1].settle(light)


class Wrist:
    """A view close to the wrist, where the gap between the camera mount and the arm is seen from its side all the way: it goes with the wrist and turns with the first joint. ``goal``: pose of the gripper at the end."""

    def __init__(self, view, goal, far=0.72):
        arm, self.view, self.far = c.bridge.ik.arm, view, far
        az = math.atan2(goal[1], goal[0])
        j = [az, *c.bridge.home[1:4], min(max(az - goal[4], c.bridge.ik.lower[4]), c.bridge.ik.upper[4])]
        q = arm.inverse([*goal[:3], -goal[3], az - j[4]], j) or j
        self.side, self.j1 = best_side(q, [[a + u * (b - a) for a, b in zip(c.bridge.home, q)] for u in (0.0, 0.35, 0.7)]), q[0]

    def follow(self, side=None):
        """``side``: where the view goes to, little by little (best_side)."""
        q = c.S["q"][c.arm].tolist()
        if side is not None:
            v = 0.94 * self.side + 0.06 * np.asarray(side)
            self.side = v / max(np.linalg.norm(v), 1e-6)
        T, a = c.bridge.ik.model.arm.between(q), q[0] - self.j1
        at = 0.5 * (T[0, 4][:3, 3] + T[0, 5][:3, 3]) + 0.045 * T[0, 5][:3, 2]
        v = np.array([math.cos(a) * self.side[0] - math.sin(a) * self.side[1], math.sin(a) * self.side[0] + math.cos(a) * self.side[1], self.side[2]])
        self.view.look(at + self.far * v, at)

    def read(self):
        """The picture, with a line between the two closest points of the arm; and the distance and between what."""
        im, (mm, who, p, o) = self.view.read(), near_itself()
        a, b = self.view.project(p), self.view.project(o)
        cv2.line(im, a, b, tone(mm), 5, cv2.LINE_AA)
        for w in (a, b):
            cv2.circle(im, w, 7, tone(mm), -1, cv2.LINE_AA)
        return im, (mm, who)


def perform(name, title, views, goal=None, close=True, seconds=20.0):
    """The expert from HOME3 to the tool that is on the table, seen close to the wrist. Returns the least distance, and keeps the pictures of the closest moment and of the end."""
    frames, n, least, last = [], 0, (1e9, "", None), None
    c.CAM.grabar = frames
    c.armar()
    expert, cmd = E.EXPERTS["campo"](), c.brida()
    wrist = Wrist(views[0], c.meta(cmd[4]) if goal is None else goal)

    def step(cmd, shut, phase):
        nonlocal n, least, last
        c.orden(cmd, shut)
        wrist.follow()
        if frames:
            im, d = wrist.read()
            last = board(title, im, views[1].read(), frames[-1][1], phase, d)
            save(a.out / "frames" / name / f"{n:04d}.jpg", last)
            least = min(least, (d[0], d[1], last), key=lambda v: v[0])
            n += 1
        del frames[:-2]
    for k in range(14):
        step(cmd, False, "Gripper fully open")
        if k in (2, 4, 6, 8, 10):                                              # the wrist is much closer than the table: it has an exposure of its own
            views[0].settle(0.75 * c.CAM.objetivo0 * c.ENV.ep.target)
    ready = False
    while not ready and n < seconds * c.FPS and not c.BOX.err:
        cmd, ready = expert.step(cmd, c.meta(cmd[4]), c.sujecion()[0])
        step(cmd, False, "Approach")
    if close and ready:
        for _ in range(int(P["antes_de_cerrar_s"] * c.FPS) + 4):
            step(cmd, False, "The arm is still")
        for _ in range(int((P["cierre_s"] + 0.3) * c.FPS)):
            step(cmd, True, "The gripper closes")
        for _ in range(16):
            step(cmd, True, "Done")
    save(a.out / "images" / f"{name}_closest.jpg", least[2])
    save(a.out / "images" / f"{name}_end.jpg", last)
    print("SHOT", name, "frames", n, "arrived", bool(ready), "closest", round(least[0], 1), "mm", least[1], "error", int(c.BOX.err), "last joint", round(math.degrees(c.S["q"][c.arm][4])), flush=True)
    return least[0], least[1], ready, math.degrees(float(c.S["q"][c.arm][4]))


def demo(name, tool, scene, raise_m, conditions, words, views):
    q = request(tool, scene, raise_m, conditions, 700100 + 7 * list(DEMOS).index(name))
    set_up(q, views[::-1])
    perform(name, f"Expert  |  {TITLES[tool]}  |  {words}", views)


def turned(tool, rest, want, xy=None, raise_m=0.0):
    """A place for the tool where the wrist ends as close as it can to ``want`` degrees of its last joint: 0 = the blades away from the robot; -180, straight at it. With the same checks as the demonstrations."""
    best = None
    for x, y in [xy] if xy else sorted(((x, y) for x in np.arange(0.49, 0.66, 0.03) for y in np.arange(-0.16, 0.17, 0.08)), key=lambda p: math.dist(p, (0.54, 0.0))):
        for yaw in np.arange(-180.0, 180.0, 4.0):
            q = {"seed": 700900, "scene": "real_table", "conditions": {"lighting": "normal", **CLEAR}, "tool": tool, "xy": [float(x), float(y)], "yaw": float(yaw), "raise_m": raise_m, "rest_pose": rest}
            s = c.prever(q)
            g = E.meta(s)
            j5 = (math.degrees(math.atan2(g[1], g[0]) - g[4]) + 180) % 360 - 180
            off = abs(j5 - want) + 15 * math.dist((x, y), (0.54, 0.0))
            if (best is None or off < best[0]) and c.sobra(q) >= P["margen_mesa_m"] and not (s["facing"] and E.desvio(g, s["facing"]) > P["mira_desvio_max_deg"]) and c.bridge.reachable(g):
                best = off, q, j5
        if best and best[0] < 5:
            break
    return best[1], best[2]


AWAY, LEFT, RIGHT = ("away from the robot", 0), ("back to the left", -136), ("to the right", 93)
HEAD = {"pruning_shears": "blades", "fruit_shears": "blades", "sickle": "blade", "fruit_picker": "mouth", "sprayer": "nozzle"}
SIDES = [(k, d) for k in (0, 1) for d in (AWAY, LEFT, RIGHT)]
CASES = {**{t: SIDES for t in ("pruning_shears", "fruit_shears", "sickle")}, "fruit_picker": [(0, AWAY), (1, LEFT), (2, RIGHT), (3, AWAY), (0, LEFT)]}


def cases(tool, views):
    """Every usual way of finding that tool on the table: which way its blades point, and on which of its faces it lies."""
    k, name = 0, f"case_{tool}"
    if tool == "sprayer":                                                     # it is only held from the front: what changes is where it stands
        for words, xy, up in (("in the middle of the table", (0.58, 0.0), 0.0), ("on the left of the table", (0.58, 0.17), 0.0), ("on the right, table raised 10.4 cm", (0.58, -0.17), 0.104)):
            k += 1
            q, _ = turned(tool, None, 0, xy, up)
            set_up(q, views[::-1])
            perform(f"{name}_{k}", f"Sprayer  |  {words}", views)
        return
    faces = len(c.info_herramienta(tool)["rest_poses"])
    for rest, (words, want) in CASES[tool]:
        k += 1
        q, j5 = turned(tool, rest, want)
        set_up(q, views[::-1])
        perform(f"{name}_{k}", f"{TITLES[tool].capitalize()}, {'rolled' if tool == 'fruit_picker' else 'side'} {rest + 1} of {faces}  |  {HEAD[tool]} {words}  (last joint at {j5:.0f} deg)", views)
    if tool != "fruit_picker":
        q = {"seed": 700900, "scene": "real_table", "conditions": {"lighting": "normal", **CLEAR}, "tool": tool, "xy": [0.53, 0.0], "raise_m": 0.0, "rest_pose": 0}
        q["yaw"] = min(np.arange(-180.0, 180.0, 2.0), key=lambda y: abs((math.degrees((lambda g: math.atan2(g[1], g[0]) - g[4])(E.meta(c.prever({**q, "yaw": float(y)})))) + 360) % 360 - 180))
        q["yaw"] = float(q["yaw"])
        set_up(q, views[::-1])
        perform(f"{name}_{k + 1}_not_used", f"{TITLES[tool].capitalize()}  |  {HEAD[tool]} straight at the robot: the wrist cannot turn that far. NOT in the demonstrations", views, close=False, seconds=11.0)


def best_side(q, way=()):
    """From where the gap between the camera mount and the arm is seen best in the posture ``q`` and all along the ``way`` to it: across it, with nothing of the robot in front, and from outside the arm.
    Unit vector, in the frame of the base, with the first joint as in ``q``."""
    M, s, seen = c.bridge.ik.model, np.linspace(0.05, 0.60, 12), []
    V = np.random.default_rng(0).normal(size=(3000, 3))
    V /= np.linalg.norm(V, axis=1)[:, None]
    V = V[(V[:, 2] > -0.10) & (V[:, 2] < 0.60)]
    for w in (q, *way):
        _, _, p, o = near_itself(w)
        T, a = {0: np.eye(4), **{j: M.arm.between(w)[0, j] for j in range(1, 6)}}, w[0] - q[0]
        n, p = (p - o) / max(np.linalg.norm(p - o), 1e-9), 0.5 * (p + o)
        body = np.concatenate([M.parts[k][::12] @ T[M.link[k]][:3, :3].T + T[M.link[k]][:3, 3] for k in M.parts])
        U = V @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1.0]])      # the view goes round with the first joint
        d2 = np.stack([((p + r * U) ** 2).sum(1)[:, None] + (body ** 2).sum(1) - 2 * np.matmul(p + r * U, body.T) for r in s]).min(axis=(0, 2))
        seen.append(np.clip(np.sqrt(np.maximum(d2, 0)) / 0.10, 0, 1) * np.sqrt(1 - np.clip(np.matmul(U, n), -1, 1) ** 2))      # how free it is, and how long the gap looks
    score = seen[0] + np.min(seen, axis=0) + np.mean(seen, axis=0)
    good = V[score > 0.95 * score.max()]
    out = np.cross([0, 0, 1.0], [math.cos(q[0]), math.sin(q[0]), 0])
    return good[int(np.argmax(np.abs(good @ out)))]


def clearance(views):
    """The mount going by the forearm: before, with nothing watching over it; now, with the same orders; and now with random ones."""
    q, keep = {**TIGHT, **TIGHT_PLACE}, c.bridge.ik

    def shot(name, n, title, phase, side=None):
        wrist.follow(side)
        im, d = wrist.read()
        mm.append(d[0])
        save(a.out / "frames" / name / f"{n:04d}.jpg", board(title, im, views[1].read(), c.CAM.color, f"{phase}Closest so far: {min(mm):.0f} mm", d))

    for name, title, safe in (("clearance_before", "BEFORE: nothing watched how close the arm got to itself", False), ("clearance_after", "NOW: the same orders, and the wrist turns only as far as it can", True)):
        set_up(q, views[::-1])
        c.armar()
        expert, cmd, mm = E.EXPERTS["campo"](), c.brida(), []
        expert.plan = None                                                    # the orders of the old expert in both: what changes is the kinematics that receives them
        wrist = Wrist(views[0], c.meta(cmd[4]))
        for n in range(230):
            c.bridge.ik = keep if safe else None
            cmd, _ = expert.step(cmd, c.meta(cmd[4]), c.sujecion()[0])
            c.orden(cmd, False)
            c.bridge.ik = keep
            if n in (2, 4, 6, 8, 10):
                views[0].settle(0.75 * c.CAM.objetivo0 * c.ENV.ep.target)
            shot(name, n, title, "")
        print("SHOT", name, "frames", n + 1, "closest", round(min(mm), 1), "mm, error", int(c.BOX.err), flush=True)
    set_up(q, views[::-1])
    c.armar()
    rng, mm, wrist = np.random.default_rng(11), [], Wrist(views[0], c.meta(c.brida()[4]), far=0.80)
    for n in range(560):
        here, j = c.brida(), c.S["q"][c.arm].tolist()
        if n % 35 == 0:                                                        # an order that nobody could follow as it is: with the arm like that, the mount would touch it or almost
            for _ in range(5000):
                to = np.r_[np.clip(here[:3] + rng.uniform(-0.2, 0.2, 3), [0.24, -0.26, 0.40], [0.56, 0.26, 0.66]), rng.uniform(-0.3, 1.0), here[4] + rng.uniform(-math.pi, math.pi)]
                asked = c.bridge.ik.arm.inverse([*to[:3], -to[3], to[4]], j)
                if asked is not None and near_itself(asked)[0] < 8 and abs(asked[4] - j[4]) < 2.6:
                    break
            left = near_itself(asked)[0]
            side = best_side([*asked[:4], min(max(asked[4], c.bridge.ik.lower[4]), c.bridge.ik.upper[4])])
        c.orden(np.r_[here[:3] + (to[:3] - here[:3]) * min(1.0, 0.15 / max(float(np.linalg.norm(to[:3] - here[:3])), 1e-9)), to[3:]], False)
        if n in (2, 4, 6, 8, 10):
            views[0].settle(0.75 * c.CAM.objetivo0 * c.ENV.ep.target)
        shot("clearance_random_orders", n, "NOW: random orders that would take the mount against the arm", f"Order {n // 35 + 1} would leave {left:.0f} mm.  " if left >= 1 else f"Order {n // 35 + 1} would make them hit.  ", side)
    print("SHOT clearance_random_orders frames", len(mm), "closest", round(min(mm), 1), "mm, error", int(c.BOX.err), flush=True)


def scene(name, tool, kind, raise_m, conditions, words, views):
    q = request(tool, kind, raise_m, conditions, 700300 + 11 * list(SCENES).index(name))
    set_up(q, views)
    walks = c.ENV.ep.passerby
    while walks and c.ENV.t < walks[3] + 1.6 / walks[2]:                       # halfway through: the shadow is over the table
        c.cuadro()
    save(a.out / "images" / f"{name}.jpg", board(f"{words}  |  tool: {TITLES[tool]}", views[0].read(), views[1].read(), c.CAM.color, names=("Close view", "Wrist camera (what the model sees)")))
    print("SHOT", name, "misses", c.ENV.ep.misses, "hidden", c.ENV.ep.hidden, flush=True)


def tools(view):
    """Each tool alone, as it was rebuilt: a turn around it on every side it can lie on."""
    for tool in [t for t in TITLES if not a.only or t in a.only.split(",")]:
        path = next(p for p in c.ENV.c["tools"] if p.split("/")[-1] == tool)
        poses, V = c.info_herramienta(tool).get("rest_poses") or [None], []
        for p in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if p.IsA(UsdGeom.Mesh) and p.GetName() == "visual":
                V.append(np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float))
        V, tiles, n = np.concatenate(V), [], 0
        middle, size = (V.min(0) + V.max(0)) / 2, float(np.linalg.norm(np.ptp(V, axis=0)))
        sides = [0] if poses[0] is None else list(range(len(poses)))[:: max(1, len(poses) // 2)][:2]
        for k in sides:
            c.colocar_brazo(c.bridge.home)
            c.pedir_ambiente({"seed": 700003, "scene": "real_table", "conditions": {"lighting": "normal", **CLEAR}, "tool": tool, "xy": [0.56, 0.0], "yaw": 0.0, "raise_m": 0.0, **({} if poses[0] is None else {"rest_pose": k})})
            hidden, keep = [], (path, "/World/Luces/ambiente", "/World/CamarasFotos")
            with session():                                                   # nothing but the tool, in an even light: whole branches, because the robot is made of instances
                branches = list(stage.GetPseudoRoot().GetChildren())
                while branches:
                    p = branches.pop()
                    s = str(p.GetPath())
                    if s in keep:
                        continue
                    if any(k.startswith(s + "/") for k in keep) or not p.IsA(UsdGeom.Imageable):
                        branches += p.GetChildren()
                    else:
                        v = UsdGeom.Imageable(p).GetVisibilityAttr()
                        hidden.append((v, v.Get()))
                        v.Set(UsdGeom.Tokens.invisible)
                G["_set"]("/World/Luces/ambiente", "inputs:texture:file", Sdf.AssetPath(""))
            p, o = G["_pose"](c.ENV.bodies[path])
            centre = np.array(p + Gf.Rotation(o).TransformDir(Gf.Vec3d(*middle.tolist()))) - BASE
            turn = 120
            for j in range(-50, turn):
                az, el = 2 * math.pi * max(j, 0) / turn - 1.2, math.radians(36)
                view.look(centre + 1.9 * size * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]), centre)
                c.cuadro()
                if -44 < j < -6 and j % 3 == 0:
                    view.settle(0.60)
                if j >= 0:
                    im = view.read()
                    if j % 40 == 0:
                        tiles.append(im.copy())
                    text(im, TITLES[tool].capitalize() + (f"  ({'pose' if tool == 'fruit_picker' else 'side'} {sides.index(k) + 1} of {len(sides)})" if len(sides) > 1 else ""), (26, 52), 1.1, (20, 20, 20))
                    save(a.out / "frames" / f"tool_turntable_{tool}" / f"{n:04d}.jpg", im)
                    n += 1
            with session():
                for v, x in hidden:
                    v.Set(x or UsdGeom.Tokens.inherited)
        kind = "" if len(sides) < 2 else ", two of its natural poses" if tool == "fruit_picker" else ", both sides"
        rows = [np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)]
        sheet = np.concatenate([np.full((84, rows[0].shape[1], 3), 24, np.uint8), *rows], 0)
        text(sheet, f"{TITLES[tool].capitalize()}: final reconstruction{kind}", (26, 56), 1.5)
        save(a.out / "images" / f"tool_{tool}.jpg", sheet)
        save(a.out / "parts" / f"{tool}.jpg", tiles[0])
        print("SHOT tool", tool, "frames", n, "sides", sides, flush=True)


try:
    if a.part == "tools":
        tools(View("turntable", (1280, 960), 38.0))
    elif a.part == "scenes":
        views = [View("outside", (1280, 960), 44.0), View("close", (640, 480), 36.0)]
        for name, spec in SCENES.items():
            if not a.only or name in a.only.split(","):
                scene(name, *spec, views)
    else:
        views = [View("wrist", (1280, 960), 34.0), View("outside", (640, 480), 44.0)]
        if a.part == "clearance":
            clearance(views)
        elif a.part == "cases":
            for tool in TITLES:
                if not a.only or tool in a.only.split(","):
                    cases(tool, views)
        else:
            for name, spec in DEMOS.items():
                if not a.only or name in a.only.split(","):
                    demo(name, *spec, views)
except BaseException:
    traceback.print_exc()                                                     # app.close() ends the process: without this the error is not seen
    sys.stderr.flush()
    raise
finally:
    c.app.close()
