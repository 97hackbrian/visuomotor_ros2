#!/usr/bin/env python3
"""Does a policy correct itself when the arm is a few millimetres off the way of the demonstration? It only reads; it trains nothing.

    python3 tools/sim/celda_xarm5/offset_probe.py DATASET.zarr CHECKPOINT OUT.json [--episodes-file …_val_episodes.json] [--offset-mm 10] [--every 2]

Every demonstration is perfect, so a policy that learns from them never sees what to do when it is off. Here pictures of demonstrations it has not been trained with are seen again as if the camera (and the arm
with it) were some millimetres to one side, higher or lower: each pixel moves as its depth says, and the gripper, which travels with the camera, stays in place. The policy is asked where it would go from there.
  gain 1: it still ends where the demonstration did, so it corrects the whole offset;   gain 0: it makes the same movement as if nothing had happened, and ends up just as far off.
It is measured at several distances before the gripper closes, along the three axes of the camera (to the side, along the tool, and towards it) and for a gripper that is too tilted.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import zarr

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "visuomotor_core"))
from visuomotor_core.geometry.view_shift import (Recovery, _around, across_the_arm, off_the_way, rigid, shift_view,  # noqa: E402
                                                 shift_view_careful, travels_with_camera)
from visuomotor_core.models.diffusion_policy import DiffusionPolicy  # noqa: E402
from visuomotor_core.utils.rotations import quat_multiply, quat_rotate  # noqa: E402

AXES = {"side": (1, 0, 0), "along": (0, 1, 0), "depth": (0, 0, 1)}              # of the camera: right, down, ahead
LEAN = "tilt"                                                                  # the gripper tilted in the vertical plane of the arm, with the point between the fingers in place
STAGES = (60, 30, 15, 5, 0)                                                    # mm left to the place where the gripper closes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("checkpoint")
    ap.add_argument("out", type=Path)
    ap.add_argument("--episodes-file", default="")
    ap.add_argument("--offset-mm", type=float, default=10.0)
    ap.add_argument("--tilt-deg", type=float, default=8.0)
    ap.add_argument("--every", type=int, default=2, help="one of every so many episodes")
    ap.add_argument("--steps", type=int, default=5, help="denoising steps, as on the robot")
    ap.add_argument("--pictures", type=Path, help="write here some of the moved pictures, to look at them")
    a = ap.parse_args()
    root = zarr.open_group(a.dataset, mode="r")
    names = json.loads(Path(a.episodes_file).read_text())["val_episodes"] if a.episodes_file else sorted(root.group_keys())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = DiffusionPolicy.from_pretrained(Path(a.checkpoint)).eval().to(dev)
    policy.diffusion.num_inference_steps = a.steps
    tools = policy.config.selector_tools
    conv = dict(root.attrs).get("xarm5_conversion", {})
    home = np.array(conv["home_xyz_m"]) if conv.get("relative_coordinates", True) else np.zeros(3)
    jobs, pics = [], []
    for name in names[::a.every]:
        g = root[name]
        at, st = dict(g.attrs), g["state"][:]
        close = int(np.argmax(g["action"][:, 7] < -0.005))                     # the gripper is ordered to close here
        left = 1000 * np.linalg.norm(st[:, :3] - st[close, :3], axis=1)
        K = np.array(at["camera_K_256"]).reshape(3, 3)
        K = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        gripper = travels_with_camera(np.stack([g["depth"][int(f)] for f in np.linspace(0, max(close - 20, 1), 6)]))
        for mm in STAGES:
            k = max(close - 5, 1) if mm == 0 else int(np.argmax(left <= mm))   # 0: at rest over the tool, a quarter of a second before closing
            img, dep = g["image"][k - 1:k + 1], g["depth"][k - 1:k + 1] / 1000.0
            R = g["cam_pose_base"][k][:3, :3]
            q = st[k, 3:7].astype(float)
            flange = np.eye(4)
            flange[:3, :3], flange[:3, 3] = np.stack([quat_rotate(q, e) for e in np.eye(3)], 1), st[k, :3] + home
            hold, across, reach = np.linalg.inv(flange) @ g["cam_pose_base"][k], across_the_arm(st[k, :3] + home), Recovery().fingers_m
            for axis, e in {"none": (0, 0, 0), **AXES}.items():
                for sign in ((1,) if axis == "none" else (1, -1)):
                    d = sign * a.offset_mm / 1000 * np.array(e, float)
                    im = np.stack([shift_view(i, z, K, rigid(d), gripper)[0] for i, z in zip(img, dep)]) if axis != "none" else img
                    s = st[k - 1:k + 1].copy()
                    s[:, :3] += (R @ d).astype(np.float32)
                    jobs.append(dict(name=name, tool=at.get("tool"), many=at.get("tools_on_table") == "all", raised=bool(at.get("support_raised")), mm=mm, axis=axis, sign=sign, d=R @ d, image=im, state=s,
                                     sel=[float(t == at.get("tool")) for t in tools]))
                    if a.pictures and len(pics) < 28 and mm in (30, 0):
                        pics.append(im[1])
            for sign in (1, -1):
                lean = sign * np.radians(a.tilt_deg)
                move = off_the_way(q, np.zeros(3), 0.0, lean, across, reach)
                cam = np.linalg.inv(hold) @ move @ hold
                s = st[k - 1:k + 1].copy()
                for o in s:
                    was = o[3:7].astype(float)
                    now = quat_multiply(_around(across, lean), was)
                    o[:3] += quat_rotate(was, [0, 0, reach]) - quat_rotate(now, [0, 0, reach])
                    o[3:7] = now
                jobs.append(dict(name=name, tool=at.get("tool"), many=at.get("tools_on_table") == "all", raised=bool(at.get("support_raised")), mm=mm, axis=LEAN, sign=sign, d=lean, across=across,
                                 image=np.stack([shift_view_careful(i, z.astype(np.float32), K, cam, gripper)[0] for i, z in zip(img, dep)]), state=s, sel=[float(t == at.get("tool")) for t in tools]))
    ends = []
    with torch.no_grad():
        for i in range(0, len(jobs), 128):
            part = jobs[i:i + 128]
            obs = {"observation.image": torch.from_numpy(np.stack([j["image"] for j in part])).to(dev).permute(0, 1, 4, 2, 3).float() / 255, "observation.state": torch.from_numpy(np.stack([j["state"] for j in part])).to(dev).float()}
            if tools:
                obs["observation.selector"] = torch.tensor([j["sel"] for j in part], device=dev)
            out = 0
            for seed in range(4):                                              # the mean of four draws: what is measured is the offset and not the noise
                torch.manual_seed(seed)
                out = out + policy.predict_chunk(obs).float()[:, -1, :7] / 4     # the four quaternions are close to each other and on the same side
            ends.append(out.cpu().numpy())
    ends = np.concatenate(ends)
    base = {(j["name"], j["mm"]): e for j, e in zip(jobs, ends) if j["axis"] == "none"}

    def gain(j, e):
        b = base[j["name"], j["mm"]]
        if j["axis"] != LEAN:
            return 1 - (e[:3] - b[:3]) @ j["d"] / (j["d"] @ j["d"])
        e, b = e[3:7] / np.linalg.norm(e[3:7]), b[3:7] / np.linalg.norm(b[3:7])
        left = quat_multiply(e, b * [-1, -1, -1, 1])                           # the turn from where it would have ended to where it ends, in link_base
        return 1 - 2 * np.arctan2(left[:3] @ j["across"] * np.sign(left[3]), abs(left[3])) / j["d"]

    rows = [dict(episode=j["name"], tool=j["tool"], many=j["many"], raised=j["raised"], left_mm=j["mm"], axis=j["axis"], sign=j["sign"], gain=float(gain(j, e))) for j, e in zip(jobs, ends) if j["axis"] != "none"]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"checkpoint": a.checkpoint, "offset_mm": a.offset_mm, "tilt_deg": a.tilt_deg, "rows": rows}))
    med = lambda f: np.median([r["gain"] for r in rows if f(r)]) if any(f(r) for r in rows) else float("nan")  # noqa: E731
    print(f"{len(base) // len(STAGES)} demonstrations, {a.offset_mm:g} mm off. Part of the offset that it corrects in the next 0.75 s (1 = all, 0 = nothing), median")
    print("left to the tool, mm  " + "".join(f"{m:>8d}" for m in STAGES))
    for axis in AXES:
        print(f"{axis:20s}  " + "".join(f"{med(lambda r: r['axis'] == axis and r['left_mm'] == m):8.2f}" for m in STAGES))
    for n, f in (("  too low", 1), ("  too high", -1)):                         # the same as depth, apart: ahead of the camera is lower
        print(f"{n:20s}  " + "".join(f"{med(lambda r: r['axis'] == 'depth' and r['sign'] == f and r['left_mm'] == m):8.2f}" for m in STAGES))
    for t in sorted({r["tool"] for r in rows if r["tool"]}):
        print(f"{t:20s}  " + "".join(f"{med(lambda r: r['tool'] == t and r['axis'] != LEAN and r['left_mm'] == m):8.2f}" for m in STAGES))
    for t in (None, *sorted({r["tool"] for r in rows if r["tool"]})):
        print(f"{LEAN + ' ' + (t or 'all'):20s}  " + "".join(f"{med(lambda r: (t is None or r['tool'] == t) and r['axis'] == LEAN and r['left_mm'] == m):8.2f}" for m in STAGES))
    for n, f in (("low table", False), ("raised table", True)):
        print(f"{n:20s}  " + "".join(f"{med(lambda r: r['raised'] == f and r['axis'] != LEAN and r['left_mm'] == m):8.2f}" for m in STAGES))
    if a.pictures:
        a.pictures.parent.mkdir(parents=True, exist_ok=True)
        side = 7
        pics += [np.full_like(pics[0], 255)] * (-len(pics) % side)
        cv2.imwrite(str(a.pictures), cv2.cvtColor(np.vstack([np.hstack(pics[i:i + side]) for i in range(0, len(pics), side)]), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
