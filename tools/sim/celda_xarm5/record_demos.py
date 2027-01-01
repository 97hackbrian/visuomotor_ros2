#!/usr/bin/env python3
"""Records the expert's demonstrations in the simulated cell, as fast as the computer allows and on the simulation's clock.

    cd /isaac-sim && ./python.sh record_demos.py WORLD.usda OUT --plan plan.json --catalog sickle [--demos 0:100] [--rehearsal]
The plan (plan_catalogs.py) says everything about each demonstration: the tool it goes to, the others on the table, their places, table height, scene, lighting, covers over the ArUco… A place is drawn
here only for a second attempt with one tool on the table.
Same chain as the robot, with the same functions and rates, but inside the simulator and with no network in between:
    expert (20 Hz) -> limits of xarm5_bridge (30 Hz) -> virtual control box and physics (120 Hz) -> wrist camera (20 images/s)
so there are no ROS nodes to wait for. ``--compare`` repeats the poses of run_experts.py to check that the motion is the same.

Each demonstration: arm at HOME3 with a small variation, environment and tool, approach, close and 2 s still. Then, without recording, it lifts the tool: if it does not come up with the gripper, the
demonstration is not kept. It writes ``episode_NNNNN.npz`` + ``.json`` + ``.sha256`` (the format of the raw Free-Drive ones, plus the gripper, the order and the grasp point), ``batch.json`` (the recipe
and the plan) and ``attempts.jsonl``. It never overwrites: an episode that exists is skipped, and a folder that holds another batch is refused.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("world")
ap.add_argument("out")
ap.add_argument("--plan", default=str(HERE / "plan.json"), help="what plan_catalogs.py wrote")
ap.add_argument("--catalog", default="", help="which catalogue of the plan: the tool of its demonstrations")
ap.add_argument("--demos", default="", help="which ones of the catalogue, a:b; empty = all")
ap.add_argument("--only", default="", choices=["", "one", "all"], help="only those with that many tools on the table, for a rehearsal")
ap.add_argument("--expert", default="campo")
ap.add_argument("--compare", action="store_true", help="poses and seeds of run_experts.py on the real table, without variation at the start")
ap.add_argument("--rehearsal", action="store_true", help="goes through everything and keeps nothing: no images, episodes or summary. To try the recorder; it tells how much they would weigh")
ap.add_argument("--instance", type=int, default=0, help="to run several at once: each one with its own local address")
ap.add_argument("--app", default="isaacsim.exp.base.zero_delay.kit", help="Isaac's configuration; this one delivers each image in its own cycle")
ap.add_argument("--take-turns", action="store_true", help="several simulators with the same range: each one takes the next free demonstration (record_catalogs.sh)")
ap.add_argument("--share", default="0/1", help="k/n: in a rehearsal, where there are no turns to take, this simulator does one in every n")
ap.add_argument("--kit", default="", help="extra arguments for Kit, for experiments")
ap.add_argument("--profile", action="store_true", help="prints where the Python time goes")
ap.add_argument("--params", default=str(HERE / "grabacion_params.yaml"))
ap.add_argument("--bridge", nargs="+", default=[str(HERE / "xarm5_real_params.yaml"), str(HERE / "xarm5_wrist_v2_params.yaml")])
a = ap.parse_args()
sys.path.insert(0, str(HERE))
import demo_recipe  # noqa: E402

if a.compare:
    PLAN = {"catalog": "", "recipe": {"seed": 0}, "demonstrations": [{"demo": i} for i in range(40)]}
else:                                                                      # a wrong plan stops here, before opening Isaac
    whole = json.loads(Path(a.plan).read_text())
    if whole.get("format") != "demonstration_catalogs" or a.catalog not in whole["catalogs"]:
        sys.exit(f"{a.plan} has no catalogue {a.catalog!r}")
    PLAN = {"catalog": a.catalog, "plan_sha256": hashlib.sha256(Path(a.plan).read_bytes()).hexdigest(), **{k: whole[k] for k in ("recipe", "recipe_sha256", "rest_poses", "rules")}, "demonstrations": whole["catalogs"][a.catalog]}
RECIPE = PLAN["recipe"]
WHICH = 0 if a.compare else RECIPE["tools"].index(a.catalog)                # each catalogue with its own variation of where the arm starts
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RealTimePathTracing", "width": 640, "height": 480, "disable_viewport_updates": True,
                     "extra_args": ["--/app/omni.graph.scriptnode/enable_opt_in=false", "--/app/omni.graph.scriptnode/opt_in=true", "--/app/player/useFixedTimeStepping=true",
                                    "--/app/runLoops/main/rateLimitEnabled=false", "--/rtx/ecoMode/enabled=true", "--/rtx/post/dlss/execMode=0",
                                    "--/app/hydraEngine/waitIdle=true", "--/app/updateOrder/checkForHydraRenderComplete=1000", *a.kit.split()]},
                    experience=f"{os.environ['EXP_PATH']}/{a.app}" if a.app else "")
import carb  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import yaml  # noqa: E402
from pxr import Usd  # noqa: E402

import experts as E  # noqa: E402
import virtual_control_box as B  # noqa: E402
import xarm5_interface as I  # noqa: E402  (visuomotor_bringup: the very functions the bridge uses)
from simulated_bridge import Bridge, quat_of  # noqa: E402
from simulated_bridge import flange as flange_of  # noqa: E402
from world_fingerprint import world_fingerprint  # noqa: E402

P = yaml.safe_load(open(a.params))
E.V, E.W = P["limites"]["lineal_m_s"], P["limites"]["angular_rad_s"]
for ext in ("isaacsim.core.nodes", "omni.graph.scriptnode", "isaacsim.ros2.bridge"):
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(ext, True)
app.update()
omni.usd.get_context().open_stage(a.world)
while omni.usd.get_context().get_stage_loading_status()[2] > 0:
    app.update()
stage, tl = omni.usd.get_context().get_stage(), omni.timeline.get_timeline_interface()
FPS = float(P["imagenes_hz"])
carb.settings.get_settings().set("/persistent/simulation/minFrameRate", int(FPS // 2))        # otherwise the physics cuts its steps per frame
with Usd.EditContext(stage, stage.GetSessionLayer()):
    stage.SetTimeCodesPerSecond(FPS)
    box_node = next(p for p in stage.Traverse() if p.GetAttribute("inputs:ms_min_por_paso"))
    box_node.GetAttribute("inputs:ms_min_por_paso").Set(0.0)                                  # without ROS there is nobody to wait for
    box_node.GetAttribute("inputs:ip").Set(f"127.0.0.{5 + a.instance}")
tl.set_time_codes_per_second(FPS)
tl.play()
for _ in range(30):
    app.update()
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager  # noqa: E402
from omni.graph.scriptnode.ogn.python.nodes import OgnScriptNode  # noqa: E402

G = OgnScriptNode.__dict__                                                 # the nodes of the world: camera, environment and control box
CAM, ENV, BOX = G["_CAM"], G["_ENV"], G["_CAJA"].caja
CAM.publicar = False
npa = lambda x: x.numpy() if hasattr(x, "numpy") else np.asarray(x)
art = Articulation("/World/xarm5")
names = list(art.dof_names)
arm, grip = [names.index(f"joint{i}") for i in range(1, 6)], names.index("drive_joint")
sim_time = lambda: SimulationManager._simulation_manager_interface.get_simulation_time_monotonic()
PHYS_HZ = round(1.0 / SimulationManager.get_physics_dt())


bridge = Bridge(a.bridge, P["limites"], BOX)
S = {"k": 0, "rec": False, "q": npa(art.get_dof_positions())[0]}
robot, images, orders, grasps = [], [], [], []


def before_step(*_):
    if S["k"] % round(PHYS_HZ / bridge.hz) == 0:
        bridge.tick()


def after_step(*_):
    S["k"] += 1
    S["q"], S["t"] = npa(art.get_dof_positions())[0], sim_time()
    if bridge.on and S["k"] % 4 == 0:                                      # 30 times per second, with the joints that the physics gives: how close the arm gets to itself
        S["near"] = min(S.get("near", (1.0, "", "")), bridge.self_distance(S["q"][arm].tolist()))
    if S["rec"]:
        robot.append((S["t"], *S["q"][arm], S["q"][grip]))


SimulationManager.register_callback(before_step, SimulationEvent.PHYSICS_PRE_STEP)
SimulationManager.register_callback(after_step, SimulationEvent.PHYSICS_POST_STEP)


def frame():
    app.update()


def flange():
    return flange_of(S["q"][arm].tolist())


def grasp():
    """The grasp point now: position, where the fingers close, quaternion and axis of the part that is held."""
    p, o = G["_grasp_now"](ENV.ep)
    w, (x, y, z) = o.GetReal(), o.GetImaginary()
    return np.array(p), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)), (x, y, z, w), np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])


def goal_now(yaw):
    """The expert's closing pose with the tool where it is now."""
    p, close, o, axis = grasp()
    s = ENV.ep.grasp
    return E.meta({**s, "xyz_m": p, "close_deg": math.degrees(close), "axis": axis, "facing": s["facing"] and E.mira_de(o)}, yaw)


def order(q, close):
    """One order of the expert: 20 per second, like the policy."""
    bridge.target = (np.array(q[:3]), quat_of(q))
    bridge.grip(close)
    if S["rec"]:
        orders.append((sim_time(), *q[:3], *quat_of(q), -0.01 if close else 0.0))
        p, _, o, _ = grasp()
        grasps.append((sim_time(), *p, *o))
    frame()


def place_arm(joints):
    bridge.on = False
    q = np.zeros((1, len(names)), np.float32)
    q[0, arm] = joints
    art.set_dof_positions(q)
    art.set_dof_velocities(np.zeros_like(q))
    art.set_dof_position_targets(q)
    BOX.reset(list(joints), 0.0)


def halton(i, b):
    f, r = 1.0, 0.0
    while i:
        f /= b
        r += f * (i % b)
        i //= b
    return r


TOOLS = {k.split("/")[-1]: v for k, v in ENV.c["tools"].items()}
HOME = B.forward(bridge.home)
if not a.compare and PLAN["rest_poses"] != (now := {t: len(v.get("rest_poses") or []) for t, v in TOOLS.items()}):
    sys.exit(f"the plan is for a world with other tools or other rest poses: {PLAN['rest_poses']}, and this one has {now}")
if not a.compare and PLAN["rules"] != (now := json.loads(json.dumps({k: P[k] for k in PLAN["rules"]}))):
    sys.exit(f"the plan was made with other rules than grabacion_params.yaml: {PLAN['rules']}, now {now}")
if {k: v for k, v in ENV.p.items() if k != "recipe"} != json.loads(json.dumps(yaml.safe_load((HERE / "environment_params.yaml").read_text()))):
    sys.exit("environment_params.yaml is not the one this world was built with: rebuild the world first (README, «Rehacer el mundo»)")


def pick(d, attempt=0):
    """The request for demonstration ``d`` (a row of the catalogue): the one of the plan. In a second attempt with one tool on the table, another place for it, with everything else as it is. With all of them
    the scene is also recorded for another catalogue, so it does not change: only how the arm starts does."""
    if not a.compare and (attempt == 0 or d["tools_on_table"] == "all"):
        return d["request"], d["redraws"]
    z, rng = P["zona"], np.random.default_rng([RECIPE["seed"], WHICH, d["demo"], attempt])
    if a.compare:                                                          # the same poses as run_experts.py, with its default zone
        tool, u = list(TOOLS)[d["demo"] % len(TOOLS)], [halton(d["demo"] + 1, b) for b in (2, 3, 5)]
        return {"seed": 5000 + d["demo"], "scene": "real_table", "tool": tool, "xy": [0.48 + 0.18 * u[0], -0.22 + 0.44 * u[1]], "yaw": 60.0 * (2 * u[2] - 1)}, 0
    info, u = TOOLS[d["tool"]], rng.uniform(size=3)
    for k in range(200):
        x0 = max(z["x_m"][0], info.get("x_min_m") or 0.0)
        xy = [x0 + (z["x_m"][1] - x0) * u[0], z["y_m"][0] + (z["y_m"][1] - z["y_m"][0]) * u[1]]
        yaw, only = z["giro_deg"] * (2 * u[2] - 1), info.get("robot_yaw_deg")
        if only:                                                           # it can only be held from one side: yaw with respect to the line from the robot to the tool
            yaw = (math.degrees(math.atan2(xy[1], xy[0])) + only[0] + only[1] * (2 * u[2] - 1) + 180) % 360 - 180
        q = {"seed": d["seed"], "scene": d["scene"], "conditions": demo_recipe.conditions(d), "tool": d["tool"], "xy": [round(v, 4) for v in xy], "yaw": round(yaw, 2),
             "raise_m": ENV.c["raise_m"] if d["table"] == "raised" else 0.0, "rest_pose": d["rest_pose"]}
        ep = G["_episode"](**q)
        g, facing = E.meta(ep.grasp), ep.grasp["facing"]
        if G["_table_margin"](ep) >= P["margen_mesa_m"] and not (facing and E.desvio(g, facing) > P["mira_desvio_max_deg"]) and bridge.reachable(g):
            G["_plan_covers"](ep)
            if not ep.misses:
                return q, k
        u = rng.uniform(size=3)
    raise RuntimeError(f"demonstration {d['demo']}: 200 poses in a row that do not work")


def demo(d, attempt):
    i, (q, redrawn) = d["demo"], pick(d, attempt)
    rng, n = np.random.default_rng([RECIPE["seed"], WHICH, i, attempt, 1]), P["inicio"]
    start = np.array([*HOME[:3], *I.arm_plane_params(I.rpy_to_quat(*HOME[3:]), I.arm_azimuth(HOME[:3]))])
    if not a.compare:
        start = start + rng.normal(0, [n["ruido_m"]] * 3 + [n["ruido_rad"]] * 2)
    rpy = I.quat_to_rpy(I.arm_plane_quat(I.arm_azimuth(start[:3]), start[3], start[4]))
    joints = B.inverse((*start[:3], *rpy), bridge.home) or bridge.home
    place_arm(joints)
    ENV.request = json.dumps(q)
    frame()
    last, calm = None, 0
    for _ in range(90):                                                    # environment ready and tool still
        frame()
        p = grasp()[0]
        calm = calm + 1 if last is not None and np.linalg.norm(p - last) < 1e-4 else 0
        last = p
        if ENV.frame >= 24 and calm >= 5:
            break
    assert not ENV.refused and ENV.ep.seed == q["seed"], f"the environment node did not apply the request: {ENV.refused}"
    assert CAM.brillo is not None and 0.8 < CAM.brillo < 1.25, f"the automatic exposure does nothing: the image is {CAM.brillo} times as bright as asked for, with {CAM.expo} s (camera_node.py, _exponer)"
    off = 1000 * float(np.linalg.norm(grasp()[0] - ENV.ep.grasp["xyz_m"]))
    r = {"demo": i, "expert": a.expert, "plan": None if a.compare else d, "request": q, "redraws": redrawn, "settled_off_mm": round(off, 1)}
    if not a.compare and (attempt == 0 or q.get("others")) and ENV.ep.scene_sha != d["scene_sha"]:
        return {**r, "problem": f"the scene is not the one of the plan: {ENV.ep.scene_sha} instead of {d['scene_sha']}"}, [np.empty(0)] * 3 + [[]]
    others = [(o, o.tool.split("/")[-1], np.array(G["_grasp_now"](o)[0])) for o in ENV.ep.others]
    for o, name, p in others:
        if (far := 1000 * float(np.linalg.norm(p - o.grasp["xyz_m"]))) > P["herramienta_corrida_max_mm"] or G["_tipped_deg"](o) > P["herramienta_volcada_max_deg"]:
            return {**r, "problem": f"{name}, one of the other tools, ended up {far:.0f} mm from its place, tipped {G['_tipped_deg'](o):.0f} degrees"}, [np.empty(0)] * 3 + [[]]
    if off > P["herramienta_corrida_max_mm"]:                              # it fell, rolled or did not move: what would be recorded is not what was asked for
        return {**r, "problem": f"the tool ended up {off:.0f} mm from its place"}, [np.empty(0)] * 3 + [[]]
    if (tilt := G["_tipped_deg"](ENV.ep)) > P["herramienta_volcada_max_deg"]:
        return {**r, "problem": f"the tool tipped over {tilt:.0f} degrees"}, [np.empty(0)] * 3 + [[]]
    if not a.compare and (ENV.ep.misses or ENV.ep.conditions != q["conditions"]):
        return {**r, "problem": f"the environment is not the one of the recipe: {ENV.ep.misses or ENV.ep.conditions}"}, [np.empty(0)] * 3 + [[]]
    for b in (robot, images, orders, grasps):
        b.clear()
    bridge.arm()
    S["near"] = (1.0, "", "")
    cmd, expert, p0 = flange(), E.EXPERTS[a.expert](), grasp()[0]
    S["rec"], CAM.grabar = True, images                                    # the camera delivers each image with its time (camera_node.py)
    for _ in range(int(n["quieto_s"] * FPS)):
        order(cmd, False)
    t0, done = sim_time(), False
    while not done and sim_time() - t0 < P["aproximacion_max_s"] and not BOX.err:
        cmd, done = expert.step(cmd, goal_now(cmd[4]), grasp()[0])
        order(cmd, False)
    r.update(approach_s=round(sim_time() - t0, 2), pushed_mm=round(1000 * float(np.linalg.norm(grasp()[0] - p0)), 2), controller_error=BOX.err)
    if done:
        for _ in range(int(P["antes_de_cerrar_s"] * FPS)):
            order(cmd, False)
        f, goal = flange(), goal_now(cmd[4])
        r.update(xy_error_mm=round(1000 * float(np.linalg.norm(f[:2] - goal[:2])), 2), tilt_deg=round(math.degrees(goal[3]), 1), yaw_error_deg=round((math.degrees(f[4] - goal[4]) + 180) % 360 - 180, 2))
        t_close, moved = sim_time(), 0.0
        for k in range(int((P["cierre_s"] + P["quieto_final_s"] + 1.5) * FPS)):
            if k >= (P["cierre_s"] + P["quieto_final_s"]) * FPS and ending(t_close, robot)[0] >= P["quieto_final_s"]:
                break                                                      # the final seconds count from when everything stopped: a hinge with its spring takes a little longer
            order(cmd, True)                                               # always the same order: the arm does not move while the gripper closes
            moved = max(moved, 1000 * float(np.linalg.norm(flange()[:3] - f[:3])))
        r.update(t_close=t_close, gripper=round(-0.01 * float(S["q"][grip]) / bridge.closed, 5), arm_while_closing_mm=round(moved, 2))
    for _ in range(3):                                                     # the image arrives one or two frames later
        frame()
    S["rec"], CAM.grabar = False, None
    data = [np.array(b, float) for b in (robot, orders, grasps)] + [list(images)]
    r["environment"] = G["_state"](ENV.ep, True)
    r["others_moved_mm"] = round(max([1000 * float(np.linalg.norm(G["_grasp_now"](o)[0] - p)) for o, _, p in others], default=0.0), 2)
    if done:                                                               # is it held? not recorded
        t, z0 = P["prueba_de_agarre"], grasp()[0][2]
        steps = int(t["segundos"] * FPS)
        for k in range(steps):
            order(cmd + np.array([0, 0, t["sube_m"] * min(1.0, 1.25 * (k + 1) / steps), 0, 0]), True)
        r["lift_mm"] = round(1000 * float(grasp()[0][2] - z0), 1)
    r.update(self_distance_mm=round(1000 * S["near"][0], 1), self_pair=f"{S['near'][1]} - {S['near'][2]}", made_room=bridge.made_room, slowed=bridge.slowed)
    r["problem"] = "did not arrive" if not done else "not held" if r["lift_mm"] < 1000 * t["minimo_m"] else ""
    r["still_at_end_s"], r["done_images"] = ending(t_close, data[0], data[3]) if done else (0.0, 0)
    if not r["problem"] and r["done_images"] < P["quieto_final_s"] * FPS:
        r["problem"] = f"only {r['done_images']} images with everything still at the end"
    if not r["problem"] and r["arm_while_closing_mm"] > P["brazo_al_cerrar_max_mm"]:
        r["problem"] = f"the arm moved {r['arm_while_closing_mm']} mm while closing"
    if not r["problem"] and r["others_moved_mm"] > P["several_tools"]["others_moved_max_mm"]:
        r["problem"] = f"another tool was moved {r['others_moved_mm']} mm"
    if not r["problem"] and S["near"][0] < P["autochoque_min_m"]:
        r["problem"] = f"the arm got to {r['self_distance_mm']} mm from itself ({r['self_pair']})"
    return r, data


def ending(t_close, samples, pictures=()):
    """Final seconds with the gripper closed and the arm still, and how many images fall in them: what build_sim_dataset.py will mark as ``done``."""
    x = np.array([s for s in samples if s[0] > t_close + 0.3], float)
    if not len(x):
        return 0.0, 0
    t, g = x[:, 0], -0.01 * x[:, 6] / bridge.closed
    xyz = np.array([B.forward(list(q))[:3] for q in x[:, 1:6]])
    ok = (np.abs(g - g[-1]) < 2e-4) & (np.linalg.norm(xyz - xyz[-1], axis=1) < 5e-4)
    since = t[0 if ok.all() else len(t) - int(np.argmin(ok[::-1]))]
    return round(float(t[-1] - since), 2), sum(bool(since <= p[0] <= t[-1]) for p in pictures)


# ----------------------------------------------------------------------------------------------- writing, in another process (demo_writer.py)
out = Path(tempfile.mkdtemp(prefix="rehearsal_") if a.rehearsal else a.out)   # in a rehearsal, an empty folder that is removed at the end
out.mkdir(parents=True, exist_ok=True)
os.chmod(out, 0o777)
if not a.rehearsal and not a.compare:                                      # the plan, next to the data. Several simulators write the same one: whoever is first
    tmp = out / f"batch.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(PLAN, indent=1))
    try:
        os.link(tmp, out / "batch.json")
    except FileExistsError:
        pass
    tmp.unlink()
    if json.loads((out / "batch.json").read_text()) != json.loads(json.dumps(PLAN)):
        sys.exit(f"{out} holds another batch (another plan or another catalogue): use another name")
WORLD_SHA, WORLD_FULL = hashlib.sha256(Path(a.world).read_bytes()).hexdigest(), world_fingerprint(a.world)
spool = Path(tempfile.mkdtemp(prefix="demos_"))
writer = subprocess.Popen(["bash", str(HERE / "usd_python.sh"), str(HERE / "demo_writer.py"), str(out)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
answers, pending = [], 0
threading.Thread(target=lambda: [answers.append(x.strip()) for x in writer.stdout], daemon=True).start()


def wait_writer(most):
    """Waits until at most ``most`` demonstrations are left to save. It stops if one failed: recording without saving is useless."""
    while pending - len(answers) > most:
        assert writer.poll() is None, "the process that saves has closed"
        time.sleep(0.05)
    bad = [x for x in answers if not x.startswith("ok")]
    assert not bad, bad[:3]


assert CAM.t > 0, "the camera delivers no images: does the container see the GPU? (nvidia-smi)"


def raw_arrays(data):
    return {"robot": data[0], "orders": data[1], "grasps": data[2], "t": np.array([x[0] for x in data[3]]), "color": np.stack([x[1] for x in data[3]]), "depth": np.stack([x[2] for x in data[3]])}


def describe(stem, r):
    im = P["imagen"]
    return {"format": "xarm5_sim_episode", "format_version": 2, "episode": stem, **r, "gripper_closed_rad": bridge.closed, "catalog": PLAN["catalog"], "plan_sha256": PLAN["plan_sha256"], "recipe_sha256": PLAN["recipe_sha256"], "batch_size": len(PLAN["demonstrations"]),
            "camera": {"width": 640, "height": 480, "K": [E.FX, 0.0, E.CX, 0.0, E.FY, E.CY, 0.0, 0.0, 1.0], "image_size": int(im["lado"]), "image_resize": "cv2.INTER_AREA",
                       "depth_resize": "cv2.INTER_NEAREST", "depth_unit_m": 0.001, "jpeg_quality": int(im["jpeg_calidad"])},
            "robot": {"pose_units": "mm_rad", "dof": 5, "pose": "flange (link_eef) in link_base", "home3_joints_rad": bridge.home}, "recorder_params": P,
            "rates_hz": {"images": FPS, "bridge": bridge.hz, "physics": PHYS_HZ}, "world_sha256": WORLD_SHA, "world_full_sha256": WORLD_FULL, "git_commit": os.environ.get("VISUOMOTOR_GIT_COMMIT", ""),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def save(stem, r, data):
    global pending
    wait_writer(2)
    d = spool / stem
    d.mkdir()
    for k, v in raw_arrays(data).items():
        np.save(d / f"{k}.npy", v)
    (d / "meta.json").write_text(json.dumps(describe(stem, r), ensure_ascii=False))
    writer.stdin.write(f"{d}\n")
    writer.stdin.flush()
    pending += 1


if a.profile:
    import cProfile
    import pstats

    prof = cProfile.Profile()
    prof.enable()
wall, s0, good = time.monotonic(), sim_time(), 0
sizes = []
mine = [d for d in PLAN["demonstrations"][slice(*map(int, a.demos.split(":"))) if a.demos else slice(None)] if not a.only or d["tools_on_table"] == a.only]
for d in mine[int(a.share.split("/")[0])::int(a.share.split("/")[1])] if a.rehearsal else mine:
    stem = f"episode_{d['demo']:05d}"
    if (out / f"{stem}.json").exists():
        continue
    if a.take_turns and not a.rehearsal:                                   # creating the file is atomic: only one gets it
        try:
            os.close(os.open(out / f"{stem}.taken", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
    for attempt in range(1 if a.compare else 4):                           # if it was not held or an image is missing, again and somewhere else
        w, s = time.monotonic(), sim_time()
        r, data = demo(d, attempt)
        lost = int(np.rint(np.diff([x[0] for x in data[3]]) * FPS - 1).sum())
        r.update(images=len(data[3]), attempt=attempt, wall_s=round(time.monotonic() - w, 2), sim_s=round(sim_time() - s, 2))
        r["problem"] = r["problem"] or (f"{lost} images are missing" if lost else "")
        if not a.rehearsal and not r["problem"]:
            save(stem, r, data)
        if a.rehearsal and not a.compare and not r["problem"] and good % 6 == 0:      # how much one in six would weigh, without writing it
            from demo_writer import contents, packed
            sizes.append((len(packed(contents(describe(stem, r), raw_arrays(data)))) / 1e6, len(data[3])))
        good += not r["problem"]
        if not a.rehearsal:
            with open(out / "attempts.jsonl", "a") as f:                   # the failed ones too: they tell how often the expert fails, and where
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("DEMO", json.dumps({k: r.get(k) for k in ("demo", "attempt", "problem", "approach_s", "xy_error_mm", "gripper", "arm_while_closing_mm", "self_distance_mm", "made_room", "others_moved_mm", "lift_mm", "redraws", "images", "wall_s", "still_at_end_s", "done_images") if k in r}, ensure_ascii=False), flush=True)
        if not r["problem"]:
            break
wait_writer(0)
writer.stdin.close()
writer.wait(30)
spool.rmdir()
if a.rehearsal:
    out.rmdir()                                                            # fails if anything was saved
wall = time.monotonic() - wall
if a.profile:
    prof.disable()
    st, frames = pstats.Stats(prof).stats, max(1, (S["k"] * FPS) / PHYS_HZ)
    for (file, _, fn), (_, calls, own, cum, _) in sorted(st.items(), key=lambda x: -x[1][2])[:22]:
        print(f"PROFILE {1000 * own / frames:6.2f} ms/frame own | {1000 * cum / frames:6.2f} cumulative | {calls / frames:5.1f} calls | {Path(file).name}:{fn}"[:150], flush=True)
print(f"TOTAL {'rehearsed, nothing saved' if a.rehearsal else 'saved'} {good} | {wall:.0f} s of wall clock | {(sim_time() - s0) / wall:.2f} times real time | {3600 * good / wall:.0f} demonstrations per hour"
      + (f" | {np.mean([m for m, _ in sizes]):.0f} MB each, {1000 * sum(m for m, _ in sizes) / sum(n for _, n in sizes):.0f} KB per image" if sizes else ""), flush=True)
app.close()
