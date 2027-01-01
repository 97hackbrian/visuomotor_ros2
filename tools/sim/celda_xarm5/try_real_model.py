#!/usr/bin/env python3
"""A model trained with the real robot, in the simulated cell: does it go to the tool as it did in the laboratory? It tells how much the simulation looks like reality to a network that has only seen reality.
It records no demonstrations.

    ./python.sh try_real_model.py WORLD.usda TRIALS.json OUT --wrist today|unseen|december [--film 0,3] [--free] [--look]          # inside Isaac, without ROS (try_real_model.sh does it all)
TRIALS: a list of {"id", "label", "request"}; the request is the one of environment_node.py, and the place can be given instead as "middle_xy_m" and "turn_deg": where the middle of the tool is, in the frame of
the robot. Three wrists:
  today      the world as it is: the new mount, the gripper, its HOME3 and the bridge that keeps the arm away from itself. The poses go through december_wrist.py, because the camera is somewhere else on the flange
  unseen     the same, but the gripper is not drawn: it tells whether what confuses the model is seeing it
  december   the robot of the real trials: bare flange, the camera on its first mount, its HOME3 and the bridge as it was. The mount and the gripper are neither seen nor touched
Same inputs, limits and automatic stop as in the real trials (``--free``, or "free" in a trial: the stop is only noted). Writes trials.jsonl, traces/<id>.npz, images/<id>_{start,end}.png and frames/<id>/NNNN.jpg.
"""
import argparse
import json
import math
import socket
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("world")
ap.add_argument("trials")
ap.add_argument("out", type=Path)
ap.add_argument("--wrist", choices=["today", "unseen", "december"], default="today")
ap.add_argument("--port", type=int, default=5791, help="of politica_servidor.py")
ap.add_argument("--instance", type=int, default=0)
ap.add_argument("--share", default="0/1", help="k/n: this simulator takes one of every n trials, from the k-th on")
ap.add_argument("--only", default="", help="ids, separated by commas")
ap.add_argument("--film", default="", help="ids to film from outside too, or 'all'")
ap.add_argument("--look", action="store_true", help="only the first picture of each trial, without the model")
ap.add_argument("--free", action="store_true", help="the model goes on after saying that it is done, as in the free trials of the laboratory")
ap.add_argument("--speed", type=float, nargs=2, default=None, metavar=("M_S", "RAD_S"), help="limits of the bridge. Without it, those of the demonstrations of today (grabacion_params.yaml) or, in december, those of the "
                "real trials with T7 and the red shears: 0.05 and 0.5")
ap.add_argument("--max-s", type=float, default=45.0)
ap.add_argument("--floor", type=float, default=0.15, help="lowest flange (m): below it the real trials were stopped")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, str(HERE))
import yaml  # noqa: E402
from celda_sesion import abrir  # noqa: E402

december = a.wrist == "december"
params = yaml.safe_load((HERE / "grabacion_params.yaml").read_text())
a.speed = a.speed or ([0.05, 0.5] if december else [params["limites"]["lineal_m_s"], params["limites"]["angular_rad_s"]])
params["limites"].update(lineal_m_s=a.speed[0], angular_rad_s=a.speed[1], **({"brida_z_min_m": 0.10} if december else {}))          # 0.10: workspace_z_min of the real bridge
mine = Path(tempfile.mkdtemp()) / "params.yaml"
mine.write_text(yaml.safe_dump(params))


def without_gripper(stage):
    """The gripper is there, and it works, but the cameras do not see it."""
    from pxr import UsdGeom
    UsdGeom.Imageable(next(p for p in stage.Traverse() if p.GetName() == "xarm_gripper_base_link")).GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)


def wrist_of_december(stage):
    """Camera back on its first mount; the new one and the gripper disappear. Only in this session."""
    import december_wrist as D
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    eef = next(p for p in stage.Traverse() if p.GetName() == "link_eef")
    at = lambda name: stage.GetPrimAtPath(eef.GetPath().AppendPath(name))  # noqa: E731
    x, y, z = D.CAMERA[:3, 0], -D.CAMERA[:3, 1], -D.CAMERA[:3, 2]             # a camera of USD looks along its -z, with y up
    at("d435i_color").GetAttribute("xformOp:translate").Set(Gf.Vec3d(*D.CAMERA[:3, 3].tolist()))
    at("d435i_color/camera_color").GetAttribute("xformOp:transform").Set(Gf.Matrix4d(*x, 0, *y, 0, *z, 0, 0, 0, 0, 1))
    for part in (at("xarm_gripper_base_link"), at("cad_muneca")):
        for p in list(Usd.PrimRange(part)):
            if p.IsInstanceable():
                p.SetInstanceable(False)                                      # inside an instance nothing can be changed
        for p in Usd.PrimRange(part):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
        UsdGeom.Imageable(part).GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)


c = abrir(a.world, str(mine), [str(HERE / f) for f in ("xarm5_real_params.yaml", *([] if december else ["xarm5_wrist_v2_params.yaml"]))], instancia=a.instance, prepare={"today": None, "unseen": without_gripper, "december": wrist_of_december}[a.wrist])
import cv2  # noqa: E402
import december_wrist as D  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

E, I, B = c.E, c.I, c.B
JP = yaml.safe_load((HERE / "jetson_policy_params.yaml").read_text())["policy_node"]["ros__parameters"]
HOME = np.array([JP["home_x"], JP["home_y"], JP["home_z"]])                   # what the model takes as its origin
Q_REF = np.asarray(I.rpy_to_quat(JP["home_roll"], JP["home_pitch"], JP["home_yaw"]))
DONE, STEPS = float(JP["neural_auto_stop_threshold"]), int(JP["neural_auto_stop_patience_steps"])
s_, c_ = math.sin(E.A), math.cos(E.A)
CAMERA = D.CAMERA if december else np.array([[0, -c_, -s_, E.CAM[0]], [1, 0, 0, E.CAM[1]], [0, -s_, c_, E.CAM[2]], [0, 0, 0, 1]])
wrist = D.Wrist(None if december else CAMERA, c.bridge.pitch)
if december:
    c.bridge.home = list(B.inverse(D.HOME3_POSE, c.bridge.home))
stage, K = omni.usd.get_context().get_stage(), np.array([[E.FX, 0, E.CX], [0, E.FY, E.CY], [0, 0, 1]])
film = {t for t in a.film.split(",") if t}


class Model:
    """politica_servidor.py, which loads and runs the network exactly as the Jetson does: a line of JSON each way, and the bytes of the picture."""

    def __init__(self):
        self.s = socket.create_connection(("127.0.0.1", a.port), timeout=120)
        self.f = self.s.makefile("rb")
        self.info = self.ask({"tipo": "info"})

    def ask(self, m, data=b""):
        self.s.sendall((json.dumps(m) + "\n").encode() + data)
        r = json.loads(self.f.readline())
        assert "error" not in r, r["error"]
        return r

    def __call__(self, image, state):
        return np.array(self.ask({"tipo": "paso", "estado": [float(v) for v in state], "forma": list(image.shape)}, image.tobytes())["accion"], float)


def flange():
    m = B.forward(c.S["q"][c.arm].tolist())
    return np.array(m[:3]), np.asarray(I.rpy_to_quat(*m[3:]))


def middle(path):
    """Middle of the tool, in its own frame."""
    V = np.concatenate([np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float) for p in stage.Traverse() if str(p.GetPath()).startswith(path) and p.IsA(UsdGeom.Mesh) and p.GetName() == "visual"])
    return (V.min(0) + V.max(0)) / 2


def tool_now():
    """Where the middle of the tool is now, in the frame of the robot's base."""
    path = c.ENV.ep.tool
    if path not in MIDDLE:
        MIDDLE[path] = middle(path)
    p, o = c.G["_pose"](c.ENV.bodies[path])
    return np.array(p + Gf.Rotation(o).TransformDir(Gf.Vec3d(*MIDDLE[path].tolist()))) - [0, 0, c.ENV.c["base_z"]]


MIDDLE = {}


def put(item):
    """Applies the request of a trial. With ``middle_xy_m``, it is put twice: where it falls the first time tells how much to move it."""
    q = dict(item["request"])
    if "middle_xy_m" not in item:
        return q, c.pedir_ambiente(q)
    q.update(xy=list(map(float, item["middle_xy_m"])), yaw=float(item["turn_deg"]))
    for _ in range(2):
        off = c.pedir_ambiente(q)
        miss = np.array(item["middle_xy_m"]) - tool_now()[:2]
        if np.linalg.norm(miss) < 0.002:
            break
        q["xy"] = (np.array(q["xy"]) + miss).tolist()
    return q, off


def measure(xyz, quat, tool):
    """What the camera sees of the tool: pixel of its middle (640 x 480), distance, and how far from it the centre of the picture falls on the table (mm)."""
    C = D.matrix(xyz, quat) @ CAMERA
    p = C[:3, :3].T @ (tool - C[:3, 3])
    uv = (K @ p)[:2] / p[2] if p[2] > 0.02 else np.array([np.nan, np.nan])
    ray = C[:3, :3] @ np.linalg.inv(K) @ [320, 240, 1]
    hit = C[:3, 3] + ray * (tool[2] - C[2, 3]) / ray[2]
    return [*uv, float(np.linalg.norm(tool - C[:3, 3])), 1000 * float(np.linalg.norm(hit[:2] - tool[:2]))]


def board(view, color, lines):
    """Outside on the left; what the model sees on the right."""
    side = np.full((view.shape[0], 640, 3), 24, np.uint8)
    side[:480] = color
    cv2.drawMarker(side, (320, 240), (255, 255, 255), cv2.MARKER_CROSS, 26, 2)
    for k, (s, tone) in enumerate(lines):
        text(side, s, (18, 524 + 40 * k), 0.72, tone)
    text(side, "What the model sees", (14, 30), 0.62, back=(24, 24, 24))
    return np.concatenate([view, side], 1)


def trial(item, model, view):
    name = str(item["id"])
    c.colocar_brazo(c.bridge.home)
    q, off = put(item)
    frames = []
    c.CAM.grabar = frames
    c.armar()
    c.S["near"] = (1.0, "", "")
    still, tool = c.brida(), tool_now()
    filming = view is not None and (name in film or "all" in film)
    if filming:
        view.look([1.55, -1.30, 1.02], [0.44, -0.02, 0.24])
    for k in range(30 if filming else 12):
        c.orden(still, False)
        if filming and k > 6 and k % 3 == 0:
            view.settle(0.62 * c.CAM.objetivo0 * c.ENV.ep.target)
    c.esperar_imagen()
    (a.out / "images").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out / "images" / f"{name}_start.png"), frames[-1][1][:, :, ::-1])
    r = {"id": item["id"], "label": item.get("label", ""), "wrist": a.wrist, "request": q, "tool_off_mm": round(off, 1), "tool_xyz_m": [round(float(v), 4) for v in tool], "scene_sha": c.ENV.ep.scene_sha}
    if a.look:
        return {**r, "flange": [*map(float, flange()[0]), *map(float, flange()[1])]}
    model.ask({"tipo": "reinicio", "semilla": a.seed + int(item["id"])})
    close = I.GripperBinarizer(-0.005, 0.004)
    free = a.free or item.get("free", False)
    t0, rows, streak, crossed, n, why, shut = c.sim_time(), [], 0, None, 0, "time", False
    while c.sim_time() - t0 < a.max_s:
        c.esperar_imagen()
        color, (xyz, quat), tool = frames[-1][1], flange(), tool_now()
        del frames[:-3]
        p, o = wrist.seen(xyz, quat)
        state = np.r_[p - HOME, o if o @ Q_REF >= 0 else -o, 0.0 if december else c.apertura()].astype(np.float32)
        act = model(cv2.resize(color, (256, 256), interpolation=cv2.INTER_AREA), state)
        asked, turn, lost = wrist.asked(act[:3] + HOME, act[3:7] / np.linalg.norm(act[3:7]))
        shut = close.update(float(act[7]))
        streak = streak + 1 if act[8] >= DONE else 0
        t, seen = c.sim_time() - t0, measure(xyz, quat, tool)
        rows.append([t, *xyz, *quat, *act, *asked, *turn, lost, *seen, c.bridge.made_room, c.bridge.slowed])
        if crossed is None and streak >= STEPS:
            crossed = t
        if filming:
            tone = (110, 220, 130) if act[8] >= DONE else (255, 255, 255)
            im = board(view.read(), color, [(f"Time {t:4.1f} s", (255, 255, 255)), (f"Centre of the picture to the tool: {seen[3]:3.0f} mm", (255, 255, 255)), (f"Camera to the tool: {100 * seen[2]:3.0f} cm", (255, 255, 255)),
                                            (f"Model says done: {act[8]:.2f}" + ("  STOP" if crossed is not None and not free else ""), tone)])
            text(im, item.get("title", item.get("label", "")), (20, 44), 0.95, back=(24, 24, 24))
            (a.out / "frames" / name).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(a.out / "frames" / name / f"{n:04d}.jpg"), im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        n += 1
        calm = len(rows) > 80 and np.linalg.norm(np.array(rows[-80])[1:4] - xyz) < 0.004                    # four seconds without going anywhere
        if c.BOX.err or xyz[2] <= a.floor or (crossed is not None and not free) or calm:
            why = f"error C{int(c.BOX.err)}" if c.BOX.err else "floor" if xyz[2] <= a.floor else "still" if calm else "done"
            break
        c.orden_pose(asked, turn, shut)
    c.esperar_imagen()
    cv2.imwrite(str(a.out / "images" / f"{name}_end.png"), frames[-1][1][:, :, ::-1])
    c.CAM.grabar = None
    R = np.array(rows)
    (a.out / "traces").mkdir(exist_ok=True)
    np.savez_compressed(a.out / "traces" / f"{name}.npz", rows=R, columns=["t", "x", "y", "z", "qx", "qy", "qz", "qw", *(f"action_{k}" for k in range(9)), "ask_x", "ask_y", "ask_z", "ask_qx", "ask_qy", "ask_qz", "ask_qw",
                                                                            "camera_off_deg", "u", "v", "camera_to_tool_m", "centre_to_tool_mm", "made_room", "slowed"])
    best = int(np.argmin(R[:, 27]))
    return {**r, "ended": why, "seconds": round(float(R[-1, 0]), 2), "done_s": None if crossed is None else round(crossed, 2), "done_max": round(float(R[:, 16].max()), 3), "closed_gripper": bool(shut), "free": free, "speed_limits": a.speed,
            "flange_end_m": [round(float(v), 4) for v in R[-1, 1:4]], "flange_end_quat": [round(float(v), 5) for v in R[-1, 4:8]], "pixel_end": [round(float(v), 1) for v in R[-1, 25:27]], "camera_to_tool_end_m": round(float(R[-1, 27]), 3),
            "centre_to_tool_start_mm": round(float(R[0, 28]), 1), "centre_to_tool_end_mm": round(float(R[-1, 28]), 1), "closest_m": round(float(R[best, 27]), 3), "centre_to_tool_closest_mm": round(float(R[best, 28]), 1),
            "camera_off_deg_end": round(float(R[-1, 24]), 1), "orders": int(round(R[-1, 0] * c.bridge.hz)), "made_room": int(c.bridge.made_room), "slowed": int(c.bridge.slowed), "self_distance_mm": None if december else round(1000 * c.S["near"][0], 1),
            "path_m": round(float(np.linalg.norm(np.diff(R[:, 1:4], axis=0), axis=1).sum()), 3), "tool_moved_mm": round(1000 * float(np.linalg.norm(tool_now() - r["tool_xyz_m"])), 1)}


try:
    from outside_view import View, text  # noqa: E402
    L = json.loads(Path(a.trials).read_text())
    k, n = map(int, a.share.split("/"))
    L = [x for x in L if not a.only or str(x["id"]) in a.only.split(",")][k::n]
    model, view = None if a.look else Model(), View(c, "outside", (960, 720), 44.0) if film else None
    a.out.mkdir(parents=True, exist_ok=True)
    for x in L:
        w, s = time.monotonic(), c.sim_time()
        r = trial(x, model, view)
        r.update(wall_s=round(time.monotonic() - w, 1), rtf=round((c.sim_time() - s) / (time.monotonic() - w), 2), model=None if model is None else model.info.get("checkpoint"))
        with open(a.out / "trials.jsonl", "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("TRIAL", json.dumps({k: r.get(k) for k in ("id", "label", "ended", "seconds", "done_s", "done_max", "centre_to_tool_end_mm", "camera_to_tool_end_m", "pixel_end", "flange_end_m", "made_room", "slowed", "self_distance_mm", "wall_s", "rtf") if k in r}, ensure_ascii=False), flush=True)
except BaseException:
    traceback.print_exc()                                                     # app.close() ends the process: without this the error is not seen
    sys.stderr.flush()
    raise
finally:
    c.app.close()
