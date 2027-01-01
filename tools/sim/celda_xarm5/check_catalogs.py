#!/usr/bin/env python3
"""Checks recorded demonstrations one by one, measuring each thing again from its data instead of trusting what the recorder wrote, and then the catalogues as a whole. It only reads the demonstrations.

    python3 tools/sim/celda_xarm5/check_catalogs.py OUT datasets/raw_sim/catalogs_v1_* [--plan experiments/celda_xarm5/catalogs_v1/plan.json] [--jobs 3] [--sheets]

OUT/checked.csv has a row per demonstration; what is already there is not measured again, so it can run while the recorder works. --sheets draws every demonstration of a catalogue in two pictures: how it
starts and how it ends. Exit 1 if something is wrong. What it looks at, in each one:
  files     the sha256, the plan, the world and the recipe; the row of the plan it says it follows, word by word
  time      20 images per second exactly, and the arm's data cover them; no image repeated while the arm moves; the large picture is the same one as the small one
  geometry  the table, seen by the depth camera, is where the arm's pose says (image and pose belong to the same instant); the tool is in the middle of the last image, at its distance
  motion    speeds, height, distance of the arm to itself; the gripper starts open and ends closed, once; the arm is still while it closes, and for 40 images or more at the end
  light     neither black nor burnt, without jumps
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "visuomotor_bringup"), str(HERE)]
import experts as E  # noqa: E402
from visuomotor_bringup.xarm5_interface import arm_azimuth, arm_plane_params, quat_to_matrix, rpy_to_quat  # noqa: E402

TABLE_Z = yaml.safe_load((HERE / "cell_params.yaml").read_text())["celda"]["mesa"]["z_superior_m"]
S, C = math.sin(E.A), math.cos(E.A)
FLANGE_CAM = np.eye(4)
FLANGE_CAM[:3, :3], FLANGE_CAM[:3, 3] = np.array([[0, -C, -S], [1, 0, 0], [0, -S, C]]), E.CAM
UV = np.stack(np.meshgrid(np.arange(4, 256, 8), np.arange(4, 256, 8)), -1).reshape(-1, 2)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(job):
    js, row, world = job
    m, src = json.loads(js.read_text()), js.with_suffix(".npz")
    e, r, bad = m["environment"], {"catalog": js.parent.name, "demo": m["demo"], "npz_sha256": m["npz_sha256"]}, []
    say = lambda wrong, text: bad.append(text) if wrong else None
    data = src.read_bytes()
    say(hashlib.sha256(data).hexdigest() != m["npz_sha256"], "the file is not the one it says (sha256)")
    z = np.load(io.BytesIO(data))
    img, depth, t, rt = z["image"], z["depth"], z["image_stamp"], z["robot_stamp"]
    pose, grip, n = z["robot_pose"], z["gripper"], len(t)
    # --- the plan
    say(m["plan"] != {k: v for k, v in row.items()}, "its row of the plan is another one")
    say(m["request"] != row["request"], "the request is not the plan's")
    say(e["scene_sha"] != row["scene_sha"], f"scene {e['scene_sha']}, and the plan says {row['scene_sha']}")
    say(e["tool"] != row["tool"] or js.parent.name.split("_", 2)[-1] != row["tool"], "another tool")
    say(sorted(o["tool"] for o in e.get("others") or []) != sorted(o["tool"] for o in row["request"].get("others", [])), "the other tools are not the plan's")
    say(m["world_full_sha256"][:16] != world, f"world {m['world_full_sha256'][:16]}")
    say(bool(m["problem"]), f"kept with a problem: {m['problem']}")
    # --- time
    say(not (len(img) == len(depth) == n == len(z["depth_stamp"])), "images, depth and stamps do not match in number")
    say(np.abs(np.diff(t) - 0.05).max() > 1e-6 or np.abs(t - z["depth_stamp"]).max() > 1e-6, "the images are not 20 per second")
    say(rt[0] > t[0] + 0.1 or rt[-1] < t[-1] - 0.051 or np.diff(rt).max() > 0.0251, "the arm's data do not cover the images")
    small = img[:, ::4, ::4].astype(np.int16)
    step = np.abs(np.diff(small, axis=0)).mean((1, 2, 3))
    xyz = np.stack([np.interp(t, rt, pose[:, k]) for k in range(3)], 1) / 1000
    q = np.array([rpy_to_quat(*p[3:]) for p in pose])
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1.0, 1.0))[:, None]
    quat = np.stack([np.interp(t, rt, q[:, k]) for k in range(4)], 1)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    moved = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    r["repeated"] = int(((step == 0) & (moved > 0.001)).sum())
    say(r["repeated"], f"{r['repeated']} images repeated while the arm moves")
    if "color_jpeg" in z.files:
        at, k = z["color_jpeg_offset"], (n * 7) // 10
        big = cv2.cvtColor(cv2.imdecode(z["color_jpeg"][at[k]:at[k + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        r["jpeg_off"] = round(float(np.abs(cv2.resize(big, (256, 256), interpolation=cv2.INTER_AREA).astype(int) - img[k]).mean()), 2)
        say(len(at) != n + 1 or big.shape != (480, 640, 3) or r["jpeg_off"] > 3, f"the large picture is not the small one ({r['jpeg_off']} levels)")
    # --- geometry: the table as the camera measures it against where the arm's pose puts it
    K = np.array(m["camera"]["K"], float).reshape(3, 3)
    f, c = np.array([K[0, 0] * 256 / 640, K[1, 1] * 256 / 480]), np.array([(K[0, 2] + 0.5) * 256 / 640 - 0.5, (K[1, 2] + 0.5) * 256 / 480 - 0.5])
    top, off = TABLE_Z + e["raise_m"], []
    cams = []
    for v, p in zip(quat, xyz):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_to_matrix(v), p
        cams.append(T @ FLANGE_CAM)
    for k in range(0, n, max(n // 12, 1)):
        ray = cams[k][:3, :3] @ np.c_[(UV - c) / f, np.ones(len(UV))].T
        far = (top - cams[k][2, 3]) / np.where(ray[2] < -0.05, ray[2], np.nan)
        where = cams[k][:3, 3] + (ray * far).T
        d = depth[k][UV[:, 1], UV[:, 0]] / 1000.0 - far
        on = (np.abs(where[:, 0] - 0.75) < 0.30) & (np.abs(where[:, 1] + 0.02) < 0.30) & (np.abs(d) < 0.02)
        off.append(1000 * float(np.median(d[on])) if on.sum() > 25 else np.nan)
    r["table_off_mm"] = round(float(np.nanmedian(off)), 1)
    r["table_off_max_mm"] = round(float(np.nanmax(np.abs(off))), 1)
    say(r["table_off_max_mm"] > 6, f"the table is {r['table_off_max_mm']} mm from where the arm's pose puts it")
    # --- the gripper and the end
    order = z["command_gripper"]
    say(not (order[0] == 0 and order[-1] < -0.005 and (np.diff(order) <= 0).all()), "the gripper is not ordered to close just once")
    say(abs(grip[0]) > 3e-4, f"the gripper starts at {grip[0]:.4f}, not open")
    r["gripper_end"] = round(float(grip[-1]), 5)
    say(grip[-1] > -0.0012, "the gripper does not end closed")
    t0 = z["command_stamp"][np.argmax(order < -0.005)]
    stop = rt[np.argmax(np.abs(grip - grip[-1]) < 2e-4)]
    during = (rt >= t0) & (rt <= max(stop, t0 + 0.2))
    r["arm_while_closing_mm"] = round(float(np.linalg.norm(pose[during, :3] - pose[during][0, :3], axis=1).max()), 2)
    say(r["arm_while_closing_mm"] > 0.5, f"the arm moves {r['arm_while_closing_mm']} mm while the gripper closes")
    g = np.interp(t, rt, grip)
    still = (t > t0) & (np.abs(g - g[-1]) < 2e-4) & (np.linalg.norm(xyz - xyz[-1], axis=1) < 5e-4)
    r["done_images"] = int(np.argmin(still[::-1])) if not still.all() else n
    say(r["done_images"] < 40, f"{r['done_images']} still images at the end")
    kc = int(np.searchsorted(t, t0)) - 1                                        # the last image before the gripper closes
    gp = z["grasp_pose_xyzquat"][min(np.searchsorted(z["grasp_stamp"], t[kc]), len(z["grasp_stamp"]) - 1), :3]
    p = np.linalg.inv(cams[kc]) @ [*gp, 1.0]
    u, v = f * p[:2] / p[2] + c
    r["grasp_u"], r["grasp_v"], r["grasp_z_mm"] = round(float(u), 1), round(float(v), 1), round(1000 * float(p[2]), 1)
    say(not (8 < u < 248 and 8 < v < 248), f"the grasp point is not in the last image ({u:.0f}, {v:.0f})")
    if 8 < u < 248 and 8 < v < 248:
        near = depth[kc][int(v) - 6:int(v) + 7, int(u) - 6:int(u) + 7]
        r["tool_seen_mm"] = round(float(np.percentile(near[near > 0], 25)) - 1000 * float(p[2]), 1) if (near > 0).sum() > 20 else ""
    # --- motion
    w = 12                                                                       # 0.1 s
    dt = rt[w:] - rt[:-w]
    r["speed_m_s"] = round(float((np.linalg.norm(pose[w:, :3] - pose[:-w, :3], axis=1) / 1000 / dt).max()), 3)
    r["turn_rad_s"] = round(float((2 * np.arccos(np.clip(np.abs((q[w:] * q[:-w]).sum(1)), 0, 1)) / dt).max()), 3)
    lim, o, ot = m["recorder_params"]["limites"], z["command_pose_xyzquat"], np.diff(z["command_stamp"])
    way = np.array([arm_plane_params(x[3:], arm_azimuth(x[:3])) for x in o])       # the bridge limits the tilt and the turn one by one, as the real one does: both at once add up to a bit more
    r["order_m_s"] = round(float((np.linalg.norm(np.diff(o[:, :3], axis=0), axis=1) / ot).max()), 3)
    r["order_tilt_rad_s"], r["order_turn_rad_s"] = (round(float((np.abs((np.diff(x) + np.pi) % (2 * np.pi) - np.pi) / ot).max()), 3) for x in way.T)
    say(r["order_m_s"] > 1.02 * lim["lineal_m_s"] or max(r["order_tilt_rad_s"], r["order_turn_rad_s"]) > 1.02 * lim["angular_rad_s"], f"ordered {r['order_m_s']} m/s, {r['order_tilt_rad_s']} and {r['order_turn_rad_s']} rad/s")
    say(r["speed_m_s"] > 1.15 * lim["lineal_m_s"] or r["turn_rad_s"] > 1.45 * lim["angular_rad_s"], f"the arm goes at {r['speed_m_s']} m/s, {r['turn_rad_s']} rad/s")
    r["lowest_flange_mm"] = round(float(pose[:, 2].min()), 1)
    say(r["lowest_flange_mm"] < 1000 * (lim["brida_z_min_m"] + e["raise_m"]) - 1.5, f"the flange goes down to {r['lowest_flange_mm']} mm")
    r["self_distance_mm"] = m["self_distance_mm"]
    say(m["self_distance_mm"] < 14.9, f"{m['self_distance_mm']} mm from itself")
    r["others_moved_mm"] = m["others_moved_mm"]
    say(m["others_moved_mm"] > 1, f"it moves another tool {m['others_moved_mm']} mm")
    say((z["robot_err"] != 0).any() or (z["robot_mode"] != 1).any(), "the arm reports an error")
    # --- light
    level = small.mean((1, 2, 3))
    r["light_first"], r["light_last"], r["light_min"], r["light_max"] = (round(float(x), 1) for x in (level[0], level[-1], level.min(), level.max()))
    r["light_jump"] = round(float(np.abs(np.diff(level)).max()), 1)
    r["burnt"], r["black"] = round(float((small >= 250).all(-1).mean((1, 2)).max()), 3), round(float((small <= 4).all(-1).mean((1, 2)).max()), 3)
    say(level.min() < 15 or level.max() > 245, f"light from {level.min():.0f} to {level.max():.0f} of 255")
    r["no_depth"] = round(float((depth[:, ::4, ::4] == 0).mean()), 3)
    r.update(images=n, lift_mm=m["lift_mm"], xy_error_mm=m["xy_error_mm"], attempt=m["attempt"], scene=e["scene"], table="raised" if e["raise_m"] > 0.05 else "low", lighting=e["conditions"]["lighting"],
             tools_on_table="all" if e.get("others") else "one", git_commit=m["git_commit"], created_utc=m["created_utc"], bad="; ".join(bad))
    side = 96
    ends = [cv2.resize(img[k], (side, side), interpolation=cv2.INTER_AREA) for k in (0, kc, n - 1)]
    return r, np.stack(ends)


def safe(job):
    """A demonstration that cannot be measured is a wrong one, not the end of the check."""
    try:
        return check(job)
    except Exception as x:  # noqa: BLE001
        m = json.loads(job[0].read_text())
        return {"catalog": job[0].parent.name, "demo": m["demo"], "npz_sha256": m["npz_sha256"], "bad": f"cannot be measured: {type(x).__name__}: {x}"}, np.zeros((3, 96, 96, 3), np.uint8)


SAME = ("scene", "scene_sha", "table_dx_dy_m", "table_yaw_deg", "raise_m", "sky", "sun", "clouds_s", "passerby_s", "wind", "haze", "tablecloth", "conditions", "leaves")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("raw", nargs="+", type=Path)
    ap.add_argument("--plan", type=Path, default=REPO / "experiments/celda_xarm5/catalogs_v1/plan.json")
    ap.add_argument("--world", default="6932f1be2e719dc4", help="full fingerprint of the world they have to come from")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--sheets", action="store_true", help="pictures with every demonstration: start and end")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plan, plan_sha = json.loads(a.plan.read_text())["catalogs"], sha(a.plan)
    table, thumbs = a.out / "checked.csv", a.out / "thumbs"
    thumbs.mkdir(exist_ok=True)
    known = {(x["catalog"], x["npz_sha256"]): x for x in csv.DictReader(open(table))} if table.exists() else {}
    jobs, rows, whole = [], [], []
    for raw in a.raw:
        tool = raw.name.split("_", 2)[-1]
        seen = {}
        for js in sorted(raw.glob("episode_*.json")):
            if not js.stat().st_size:
                continue
            m = json.loads(js.read_text())
            if m["plan_sha256"] != plan_sha or js.stem != f"episode_{m['demo']:05d}" or m["demo"] in seen:
                whole.append(f"{raw.name}/{js.stem}: another plan, or a number that is not its own")
            seen[m["demo"]] = m
            old = known.get((raw.name, m["npz_sha256"]))
            if old and (thumbs / f"{raw.name}_{m['demo']:05d}.jpg").exists():
                rows.append(old)
            else:
                jobs.append((js, plan[tool][m["demo"]], a.world))
        extra = [f.name for f in raw.iterdir() if f.suffix in (".part", ".taken") or (f.suffix == ".npz" and not f.with_suffix(".json").exists())]
        if extra:
            whole.append(f"{raw.name}: files left over: {extra[:4]}")
        print(f"{raw.name}: {len(seen)} of {len(plan[tool])}", flush=True)
        globals().setdefault("_metas", {})[tool] = seen
    with ProcessPoolExecutor(a.jobs) as pool:
        for (js, *_), (r, ends) in zip(jobs, pool.map(safe, jobs, chunksize=2)):
            rows.append(r)
            cv2.imwrite(str(thumbs / f"{r['catalog']}_{r['demo']:05d}.jpg"), cv2.cvtColor(np.concatenate(ends, 1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
            if r["bad"]:
                print(f"  WRONG {js.parent.name}/{js.stem}: {r['bad']}", flush=True)
    rows.sort(key=lambda x: (x["catalog"], int(x["demo"])))
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        tmp = table.with_suffix(".part")
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, keys)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, table)
    # --- the same scene recorded for two tools has to be the same scene, whoever recorded it
    metas, pairs = globals()["_metas"], 0
    shared = {}
    for tool, seen in metas.items():
        for d, m in seen.items():
            if m["plan"].get("twin"):
                shared.setdefault(m["environment"]["seed"], []).append((tool, d, m["environment"]))
    for seed, two in shared.items():
        if len(two) == 2:
            pairs += 1
            diff = [k for k in SAME if two[0][2].get(k) != two[1][2].get(k)]
            on = [sorted([x[2]["tool"]] + [o["tool"] for o in x[2]["others"]]) for x in two]
            if diff or on[0] != on[1] or two[0][0] == two[1][0]:
                whole.append(f"scene {seed}: {two[0][:2]} and {two[1][:2]} differ in {diff or 'the tools'}")
    wrong = [r for r in rows if r["bad"]]
    num = lambda k, R: np.array([float(r[k]) for r in R if r.get(k) not in ("", None)])
    for name in sorted({r["catalog"] for r in rows}):
        R = [r for r in rows if r["catalog"] == name]
        show = lambda k, d=1: "/".join(f"{x:.{d}f}" for x in np.percentile(num(k, R), [0, 50, 100]))
        print(f"{name}: {len(R)} checked, {sum(bool(r['bad']) for r in R)} wrong | min/median/max: images {show('images', 0)} | still at the end {show('done_images', 0)} | arm while closing {show('arm_while_closing_mm', 2)} mm | "
              f"table off {show('table_off_max_mm')} mm | grasp in the image u {show('grasp_u', 0)} v {show('grasp_v', 0)} | ordered {show('order_m_s', 3)} m/s, {show('order_turn_rad_s', 2)} rad/s; the arm {show('speed_m_s', 3)}, {show('turn_rad_s', 2)} | "
              f"from itself {show('self_distance_mm')} mm | light {show('light_last', 0)}, jump {show('light_jump', 1)} | lift {show('lift_mm', 0)} mm", flush=True)
    print(f"{pairs} scenes recorded for two tools, compared number by number")
    for x in whole:
        print("  WRONG", x)
    if a.sheets:
        for name in sorted({r["catalog"] for r in rows}):
            R = [r for r in rows if r["catalog"] == name]
            for k, what in ((0, "start"), (1, "before_closing"), (2, "end")):
                cols, side = 25, 96
                sheet = np.full((math.ceil(len(R) / cols) * side, cols * side, 3), 255, np.uint8)
                for i, r in enumerate(R):
                    im = cv2.imread(str(thumbs / f"{name}_{int(r['demo']):05d}.jpg"))[:, k * side:(k + 1) * side]
                    y, x = i // cols * side, i % cols * side
                    sheet[y:y + side, x:x + side] = im
                cv2.imwrite(str(a.out / f"{name}_{what}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{len(rows)} demonstrations, {len(wrong)} wrong, {len(whole)} problems of the whole")
    sys.exit(1 if wrong or whole else 0)


if __name__ == "__main__":
    main()
